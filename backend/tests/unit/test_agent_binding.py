"""Approval binding, pure (``agents.binding``): fingerprints, latest-task selection, the I1
validity truth table and the Critic's binding issues. No database, model or network."""

from __future__ import annotations

import copy
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from proofloom.agents import binding
from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
from proofloom.agents.prompts.synthesizer import PROMPT_VERSION
from proofloom.agents.synthesizer import Synthesis
from proofloom.database.repositories.binding import JobInputs, TaskInput
from proofloom.database.repositories.critic import EvidenceRow
from proofloom.tools.evidence import passage_hash

JOB = uuid.UUID(int=0xB0B)
T1, T2 = uuid.UUID(int=0xC1), uuid.UUID(int=0xC2)
EV1, SRC1 = uuid.UUID(int=0xE1), uuid.UUID(int=0x51)
PASSAGE = "In 2025, Varnholt installed 1,240 heat pumps."


def plan(*questions: str, attempt: int = 1, queries: tuple[str, ...] = ()) -> dict[str, Any]:
    limits = PlanLimits(2, 5, 300, 2, 400)
    raw = json.dumps({"questions": [{"question": q, "queries": list(queries)}
                                    for q in questions]})
    return build_plan(draft_schema(limits).model_validate_json(raw), attempt=attempt,
                      limits=limits)[0].to_json()


PLAN = plan("How many heat pumps?", "How much funding?")


def synth(gaps: tuple[str, ...] = (), *, attempt: int = 1,
          prompt: str = PROMPT_VERSION) -> dict[str, Any]:
    return Synthesis(prompt_version=prompt, for_execution=1, attempt=attempt, refs={},
                     no_evidence=True, evidence_available=0, evidence_packed=0,
                     gaps=gaps).to_json()


def task(tid: uuid.UUID, key: str, question: str, *, iteration: int = 0,
         status: str = "completed", **summary: Any) -> TaskInput:
    rs = {"execution": 1, "state": "finished", "synthesis": synth(), **summary}
    return TaskInput(tid, key, question, iteration, status, rs)


def tasks() -> list[TaskInput]:
    return [task(T1, "RQ-001", "How many heat pumps?"),
            task(T2, "RQ-002", "How much funding?")]


def inputs(**over: Any) -> JobInputs:
    base = {"id": JOB, "owner_id": None, "topic": "Heat pumps", "description": None,
            "plan": PLAN}
    base.update(over)
    return JobInputs(**base)


CONTENT_CITES_T1 = {"citations": {"T1-E1": {
    "evidence_id": str(EV1), "task_id": str(T1), "source_id": str(SRC1),
    "passage_hash": passage_hash(PASSAGE)}}}


def content(components: dict[str, Any]) -> dict[str, Any]:
    return {**CONTENT_CITES_T1,
            "binding": binding.revision_binding(components, {"prompt_version": "writer.vX"})}


# ====================================================================== fingerprints


def test_fingerprints_are_canonical_and_cover_every_planned_question() -> None:
    a = binding.current(inputs(), tasks())
    b = binding.current(inputs(), list(reversed(tasks())))
    assert a == b and set(a["planned"]) == {"RQ-001", "RQ-002"}
    assert not binding.unavailable(a)
    assert set(a["planned"]["RQ-001"]) == {
        "task_id", "question_key", "iteration", "question_sha256", "status", "state",
        "execution", "synthesis"}
    assert set(a["planned"]["RQ-001"]["synthesis"]) == {
        "for_execution", "attempt", "prompt_version", "sha256"}


@pytest.mark.parametrize(("change", "component"), [
    (lambda i, t: (inputs(topic="Solar"), t), "scope"),
    (lambda i, t: (inputs(description="More detail"), t), "scope"),
    (lambda i, t: (inputs(plan=plan("How many heat pumps?", "How much funding?",
                                     attempt=2)), t), "plan"),
    (lambda i, t: (inputs(plan=plan("How many heat pumps?", "What did it cost?")), t), "plan"),
    (lambda i, t: (inputs(plan=plan("How much funding?", "How many heat pumps?")), t), "plan"),
    (lambda i, t: (inputs(plan=plan("How many heat pumps?", "How much funding?",
                                     queries=("heat pumps",))), t), "plan"),
])
def test_scope_and_plan_changes_change_their_component(change: Any, component: str) -> None:
    before = binding.current(inputs(), tasks())
    after = binding.current(*change(inputs(), tasks()))
    assert before[component] != after[component]


def test_job_config_is_not_part_of_the_binding() -> None:
    # JobInputs carries no config at all: a config-only change cannot alter the binding
    assert "config" not in JobInputs.__dataclass_fields__
    assert binding.current(inputs(), tasks()) == binding.current(inputs(), tasks())


@pytest.mark.parametrize("mutate", [
    lambda t: TaskInput(t.id, t.question_key, "Another question?", t.iteration, t.status,
                        t.result_summary),                              # question text
    lambda t: TaskInput(t.id, t.question_key, t.question, t.iteration, "failed",
                        t.result_summary),                              # status
    lambda t: TaskInput(t.id, t.question_key, t.question, t.iteration, t.status,
                        {**t.result_summary, "state": "running"}),      # state
    lambda t: TaskInput(t.id, t.question_key, t.question, t.iteration, t.status,
                        {**t.result_summary, "execution": 2}),          # execution
    lambda t: TaskInput(t.id, t.question_key, t.question, t.iteration, t.status,
                        {**t.result_summary, "synthesis": synth(("A new gap.",))}),
    lambda t: TaskInput(t.id, t.question_key, t.question, t.iteration, t.status,
                        {**t.result_summary, "synthesis": synth(attempt=2)}),
])
def test_every_writer_consumed_task_field_is_bound(mutate: Any) -> None:
    before = binding.current(inputs(), tasks())
    ts = tasks()
    after = binding.current(inputs(), [mutate(ts[1]), ts[0]])          # T2 is UNCITED
    assert before["planned"] != after["planned"]
    assert binding.compare(binding.revision_binding(before, None), after) in (
        binding.PLANNED_CHANGED, binding.SYNTHESIS_CHANGED)


def test_unconsumed_result_summary_keys_are_not_bound() -> None:
    before = binding.current(inputs(), tasks())
    ts = tasks()
    noisy = TaskInput(ts[1].id, ts[1].question_key, ts[1].question, ts[1].iteration,
                      ts[1].status, {**ts[1].result_summary, "metrics": {"x": 1},
                                     "synthesis_superseded": [synth()]})
    assert binding.current(inputs(), [ts[0], noisy]) == before


def test_latest_task_selection_missing_and_replacement_tasks() -> None:
    newer = task(uuid.UUID(int=0xC3), "RQ-002", "How much funding?", iteration=1)
    p = binding.current(inputs(), [*tasks(), newer])["planned"]
    assert p["RQ-002"]["task_id"] == str(newer.id)                     # max iteration wins
    missing = binding.current(inputs(), tasks()[:1])["planned"]
    assert missing["RQ-002"] == {binding.UNAVAILABLE: "task_missing"}   # never omitted
    assert binding.unavailable(binding.current(inputs(), tasks()[:1]))
    tie_a = task(uuid.UUID(int=0xA), "RQ-002", "How much funding?", iteration=3)
    tie_b = task(uuid.UUID(int=0xB), "RQ-002", "How much funding?", iteration=3)
    for order in ([tie_a, tie_b], [tie_b, tie_a]):                       # deterministic ties
        assert binding.latest_by_key(order)["RQ-002"].id == tie_b.id


@pytest.mark.parametrize(("summary", "code"), [
    ({"execution": 1, "state": "finished"}, "synthesis_missing"),
    ({"execution": 1, "state": "running", "synthesis": synth()}, "task_not_finished"),
    ({"execution": 2, "state": "finished", "synthesis": synth()}, "stale_synthesis"),
    ({"execution": 1, "state": "finished", "synthesis": synth(prompt="synthesizer.v1")},
     "synthesis_outdated"),
    ({"execution": 1, "state": "finished", "synthesis": {"format": "x"}}, "invalid_synthesis"),
])
def test_unavailable_tasks_get_deterministic_gate_codes(summary: dict[str, Any],
                                                        code: str) -> None:
    t = TaskInput(T1, "RQ-001", "How many heat pumps?", 0, "completed", summary)
    assert binding.task_fp(t, "How many heat pumps?")[binding.UNAVAILABLE] == code
    assert binding.task_fp(t, "Other?")[binding.UNAVAILABLE] == "task_not_in_plan"


# ====================================================================== I1 truth table


def evidence(**over: Any) -> dict[uuid.UUID, EvidenceRow]:
    row = {"id": EV1, "job_id": JOB, "task_id": T1, "passage": PASSAGE,
           "passage_hash": passage_hash(PASSAGE), "source_id": SRC1}
    row.update(over)
    return {EV1: EvidenceRow(**row)}


def approved_case() -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    comps = binding.current(inputs(), tasks())
    c = content(comps)
    review = {"decision": "approve", "final": True, "version": 1,
              "evaluated": binding.evaluated(comps, c)}
    report = SimpleNamespace(current_version=1, approved_version=1)
    return report, c, review, comps


def valid(report: Any, c: Any, review: Any, comps: Any, ev: Any = None) -> binding.Validity:
    return binding.approval_valid(report=report, content=c, review=review, components=comps,
                                  evidence=evidence() if ev is None else ev, job_id=JOB)


def test_a_bound_final_approval_is_valid() -> None:
    assert valid(*approved_case()) == binding.Validity(True, None, 1)


def test_i1_failures_each_have_a_reason() -> None:
    report, c, review, comps = approved_case()
    assert valid(None, c, review, comps).reason == binding.REPORT_MISSING
    assert valid(SimpleNamespace(current_version=2, approved_version=1), c, review,
                 comps).reason == binding.NOT_APPROVED
    assert valid(SimpleNamespace(current_version=1, approved_version=None), c, review,
                 comps).reason == binding.NOT_APPROVED
    for bad in ({**review, "decision": "revise"}, {**review, "final": False},
                {**review, "version": 2}, None):
        assert valid(report, c, bad, comps).reason == binding.NOT_APPROVED
    no_binding = {k: v for k, v in c.items() if k != "binding"}
    assert valid(report, no_binding, review, comps).reason == binding.BINDING_MISSING
    assert valid(report, c, {**review, "evaluated": None}, comps).reason == binding.STALE_REVIEW
    changed = binding.current(inputs(topic="Other"), tasks())
    assert valid(report, c, review, changed).reason == binding.SCOPE_CHANGED
    changed = binding.current(inputs(plan=plan("A?", "B?")), tasks())
    assert valid(report, c, review, changed).reason == binding.PLAN_CHANGED
    ts = tasks()
    uncited = TaskInput(T2, "RQ-002", ts[1].question, 0, "completed",
                        {**ts[1].result_summary, "synthesis": synth(("New gap.",))})
    changed = binding.current(inputs(), [ts[0], uncited])
    assert valid(report, c, review, changed).reason == binding.SYNTHESIS_CHANGED
    replaced = binding.current(inputs(), [ts[0], task(uuid.UUID(int=9), "RQ-002",
                                                      "How much funding?", iteration=1)])
    assert valid(report, c, review, replaced).reason == binding.PLANNED_CHANGED


@pytest.mark.parametrize("ev", [
    {},                                                     # deleted
    "job", "task", "source", "hash", "passage",
])
def test_evidence_binding(ev: Any) -> None:
    report, c, review, comps = approved_case()
    rows: Any
    if ev == {}:
        rows = {}
    else:
        over = {"job": {"job_id": uuid.uuid4()}, "task": {"task_id": T2},
                "source": {"source_id": uuid.uuid4()}, "hash": {"passage_hash": "0" * 64},
                "passage": {"passage": "Tampered."}}[ev]
        rows = evidence(**over)
    assert valid(report, c, review, comps, rows).reason == binding.EVIDENCE_CHANGED


def test_writer_provenance_is_recorded_but_not_a_validity_component() -> None:
    report, c, review, comps = approved_case()
    other = copy.deepcopy(c)
    other["binding"]["writer"] = {"prompt_version": "writer.v99", "model": "other"}
    assert valid(report, other, review, comps).valid


def test_review_evaluated_must_match_the_revision_and_now() -> None:
    report, c, review, comps = approved_case()
    stale = copy.deepcopy(review)
    stale["evaluated"]["syntheses"][str(T1)]["synthesis"]["sha256"] = "0" * 64
    assert valid(report, c, stale, comps).reason == binding.BINDING_MISMATCH
    old = copy.deepcopy(review)
    old["evaluated"]["scope"] = {"sha256": "0" * 64}
    assert valid(report, c, old, comps).reason == binding.STALE_REVIEW


# ====================================================================== Critic issues


def test_binding_issues() -> None:
    comps = binding.current(inputs(), tasks())
    c = content(comps)
    assert binding.binding_issues(c, comps) == []
    assert binding.binding_issues({"citations": c["citations"]}, comps) == [
        ("revision_binding_unknown", "binding")]
    changed = binding.current(inputs(topic="x"), tasks())
    assert ("revision_binding_mismatch", "binding:scope") in binding.binding_issues(c, changed)
    foreign = {**c, "citations": {"T1-E1": {**c["citations"]["T1-E1"],
                                            "task_id": str(uuid.uuid4())}}}
    assert ("revision_binding_mismatch", "binding:cited") in binding.binding_issues(foreign,
                                                                                   comps)
    gone = binding.current(inputs(), tasks()[:1])
    issues = binding.binding_issues(content(gone), gone)
    assert ("revision_binding_mismatch", "binding:unavailable") in issues
