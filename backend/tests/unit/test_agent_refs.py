"""Evidence references (plan v6 §3): task-local E{n}, job-wide T{t}-E{n}, per-call Literal enums
enforced through the real LLMService, ownership checks."""

from __future__ import annotations

import uuid

import pytest
from pydantic import create_model

from proofloom.agents.errors import ForeignRefError, RefError
from proofloom.agents.refs import JobRefMap, TaskRefMap, check_ownership, job_ref, ref_literal
from proofloom.llm.errors import LLMOutputValidationError
from proofloom.llm.types import ChatMessage
from tests.unit.agents_fakes import llm_service

E = [uuid.UUID(int=i) for i in range(1, 10)]
T1, T2 = uuid.UUID(int=101), uuid.UUID(int=102)
JOB, OTHER_JOB = uuid.UUID(int=900), uuid.UUID(int=901)


def test_task_map_issue_resolve_and_strict_json() -> None:
    m = TaskRefMap.issue([E[0], E[1], E[2]])
    assert m.names == ("E1", "E2", "E3") and m.resolve("E2") == E[1]
    assert TaskRefMap.from_json(m.to_json()) == m
    with pytest.raises(RefError):
        m.resolve("E4")
    with pytest.raises(RefError):
        TaskRefMap.issue([E[0], E[0]])
    for bad in ({}, {"E1": str(E[0]), "E3": str(E[1])}, {"X1": str(E[0])},
                {"E1": "not-a-uuid"}, {"E0": str(E[0])}, {"E1": str(E[0]), "E2": str(E[0])},
                ["E1"]):
        with pytest.raises(RefError):
            TaskRefMap.from_json(bad)  # type: ignore[arg-type]


def test_job_refs_never_collide_across_tasks() -> None:
    task1 = TaskRefMap.issue([E[0], E[1]])
    task2 = TaskRefMap.issue([E[2], E[3]])
    jm = JobRefMap.build([(2, T2, task2, None), (1, T1, task1, None)])
    assert jm.names == ("T1-E1", "T1-E2", "T2-E1", "T2-E2")
    assert jm.resolve("T1-E1").evidence_id == E[0]
    assert jm.resolve("T2-E1").evidence_id == E[2]          # same local ref, other evidence
    assert jm.resolve("T2-E1").task_id == T2
    assert jm.names_for_task(2) == ("T2-E1", "T2-E2")
    for bad in ("E1", "T3-E1", "T1-E9", "T1E1", "t1-e1", "T01-E1", "", None):
        with pytest.raises(RefError):
            jm.resolve(bad)  # type: ignore[arg-type]


def test_job_map_exposes_only_cited_refs_and_rejects_ambiguity() -> None:
    task1 = TaskRefMap.issue([E[0], E[1], E[2]])
    jm = JobRefMap.build([(1, T1, task1, ["E3", "E1"])])
    assert jm.names == ("T1-E1", "T1-E3")
    with pytest.raises(RefError):
        JobRefMap.build([(1, T1, task1, ["E7"])])
    with pytest.raises(RefError):                            # duplicate plan position
        JobRefMap.build([(1, T1, task1, None), (1, T2, TaskRefMap.issue([E[4]]), None)])
    with pytest.raises(RefError):                            # same task twice
        JobRefMap.build([(1, T1, task1, None), (2, T1, TaskRefMap.issue([E[4]]), None)])
    with pytest.raises(RefError):                            # one evidence under two refs
        JobRefMap.build([(1, T1, task1, None), (2, T2, TaskRefMap.issue([E[0]]), None)])


def test_ref_literal_builds_an_enum_schema() -> None:
    model = create_model("Claim", refs=(list[ref_literal(["T1-E1", "T2-E1"])], ...))
    schema = model.model_json_schema()
    assert schema["properties"]["refs"]["items"]["enum"] == ["T1-E1", "T2-E1"]
    for bad in ([], ["T1-E1", "T1-E1"], ["X"], ["T1-E1", "http://x"]):
        with pytest.raises(RefError):
            ref_literal(bad)
    assert job_ref(3, "E2") == "T3-E2"


async def test_unknown_refs_are_rejected_by_the_real_service_then_corrected() -> None:
    model = create_model("Claim", text=(str, ...),
                         refs=(list[ref_literal(["T1-E1", "T2-E1"])], ...))
    service, provider = llm_service([
        '{"text": "a", "refs": ["T9-E9"]}',                  # out of enum
        '{"text": "a", "refs": ["T2-E1"]}',
    ])
    result = await service.generate_structured([ChatMessage("user", "q")], model)
    assert result.value.refs == ["T2-E1"] and result.attempts == 2
    assert provider.calls[0]["json_schema"]["properties"]["refs"]["items"]["enum"] == [
        "T1-E1", "T2-E1"]                                    # the grammar sees the enum


async def test_persistent_foreign_refs_fail_validation() -> None:
    model = create_model("Claim", refs=(list[ref_literal(["E1"])], ...))
    service, _ = llm_service(['{"refs": ["E99"]}'])
    with pytest.raises(LLMOutputValidationError):
        await service.generate_structured([ChatMessage("user", "q")], model)


def test_ownership_check() -> None:
    rows = {E[0]: (JOB, T1), E[1]: (JOB, T2), E[2]: (OTHER_JOB, T1)}
    check_ownership({E[0]: T1, E[1]: T2}, rows, job_id=JOB)
    with pytest.raises(ForeignRefError):
        check_ownership({E[1]: T1}, rows, job_id=JOB)        # other task
    with pytest.raises(ForeignRefError):
        check_ownership({E[2]: T1}, rows, job_id=JOB)        # other job
    with pytest.raises(RefError):
        check_ownership({E[5]: T1}, rows, job_id=JOB)        # missing row
