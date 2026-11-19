"""P1: structured Critic feedback → the next Writer revision (offline, over the in-memory
database): generation and persistence in the review, deterministic disclosure rendering, the
cited-only rule, one-sided / unknown limits, cross-job isolation and re-evaluation."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from proofloom.agents import critic, writer
from proofloom.agents.conflicts import ACKNOWLEDGED, UNDISCLOSED, discloses
from proofloom.agents.decide import Decision
from proofloom.agents.render import Draft, cited_refs
from proofloom.agents.sql_store import (
    WRITER_RESULT_KEY,
    CitedEvidence,
    SqlAgentStore,
    WriterCommit,
    WriterDomain,
)
from proofloom.agents.store import Execution, RunOutcome
from proofloom.database.models.enums import TaskStatus
from proofloom.database.repositories.writer import WriterInputRepository
from tests.unit import test_agent_critic_conflicts as base
from tests.unit.agents_sql_fakes import FakeDB, FakeSessionFactory
from tests.unit.test_agent_critic_conflicts import (
    INP,
    JOB,
    LEASE,
    PASSAGES,
    S_980,
    S_1240,
    T1,
    TASK,
    E,
    codes,
    deps,
    draft,
    h,
    supported,
    t1_summary,
)

db = base.db                    # the shared in-memory database fixture


async def v1_undisclosed(db: FakeDB) -> Any:
    """The live failure: the Synthesizer lists NO conflict, the report states both figures."""
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, t1_summary([]))
    await commit(db, draft((S_1240, S_980), limitations=()))
    d, _ = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [UNDISCLOSED] and result.decision is Decision.REVISE
    return result


async def commit(db: FakeDB, d: Draft, feedback: Any = None) -> int:
    current = next((r["current_version"] for r in db.reports.values()), 0)
    version = current + 1
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    ex = await store.start(job_id=JOB, agent="writer", scope=f"writer:v{version}",
                           lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    assert isinstance(ex, Execution)
    cited = {r: CitedEvidence(E[r], TASK[r], h(PASSAGES[r])) for r in set(cited_refs(d))}
    await store.complete(ex, RunOutcome(duration_ms=1),
                         {WRITER_RESULT_KEY: WriterCommit(version, d, cited,
                                                          feedback=feedback)})
    return version


def cited_for(d: Draft) -> dict[str, CitedEvidence]:
    return {r: CitedEvidence(E[r], TASK[r], h(PASSAGES[r])) for r in set(cited_refs(d))}


async def test_feedback_is_generated_grounded_and_persisted(db: FakeDB) -> None:
    result = await v1_undisclosed(db)
    (item,) = result.review.feedback
    assert item["code"] == UNDISCLOSED and item["action"] == "disclose_in_limitations"
    assert sorted(s["value"] for s in item["sides"]) == ["1,240", "980"]
    assert {s["evidence_id"] for s in item["sides"]} == {str(E["T1-E1"]), str(E["T1-E2"])}
    assert {s["ref"] for s in item["sides"]} == {"T1-E1", "T1-E2"}
    (rev,) = db.revisions.values()
    assert rev["critic_review"]["feedback"] == result.review.feedback        # persisted
    assert result.review.conflict_coverage["conflicts_unrepresented"] == 1


async def test_the_next_revision_discloses_deterministically_and_is_acknowledged(
        db: FakeDB) -> None:
    result = await v1_undisclosed(db)
    v2 = draft((S_1240, S_980), limitations=())
    notes, checks, skipped = writer.feedback_notes(result.review.feedback, cited_for(v2))
    (text,) = notes
    assert text.startswith(writer.FEEDBACK_PREFIX) and skipped == 0
    assert "1,240 (t1-e1.example)" in text and "980 (t1-e2.example)" in text
    assert "in 2025" in text and "does not establish which figure is correct" in text
    assert writer.feedback_notes(result.review.feedback, cited_for(v2))[0] == notes  # stable
    v2 = Draft(v2.title, v2.summary, v2.sections, tuple(notes), v2.open_questions)
    assert await commit(db, v2, feedback=checks) == 2
    d, _ = deps(db, [supported(3)])
    review2 = await critic.run(INP, deps=d)                  # re-evaluated normally
    assert codes(review2.review) == [ACKNOWLEDGED] and review2.decision is Decision.APPROVE
    assert review2.review.feedback == []


async def test_only_both_sides_cited_is_rendered_and_nothing_is_invented(db: FakeDB) -> None:
    result = await v1_undisclosed(db)
    only_one = draft((S_1240,), limitations=())
    notes, checks, skipped = writer.feedback_notes(result.review.feedback, cited_for(only_one))
    assert notes == [] and checks == {} and skipped == 1


def test_one_sided_unknown_and_malformed_feedback_is_never_rendered() -> None:
    cited = {"T1-E1": CitedEvidence(E["T1-E1"], T1, "x"),
             "T1-E2": CitedEvidence(E["T1-E2"], T1, "y")}
    side = {"evidence_id": str(E["T1-E1"]), "value": "1,240", "unit": None,
            "domain": "a.example", "period": ["y2025"]}
    other = {**side, "evidence_id": str(E["T1-E2"]), "value": "980"}
    items = [{"code": "one_sided_conflict", "action": "state_both_sides_or_human_review",
              "target": "conflict:1", "sides": [side, other]},
             {"code": "undisclosed_conflict", "action": "human_review", "target": "conflict:2",
              "sides": [side, other]},
             {"code": "undisclosed_conflict", "action": "disclose_in_limitations",
              "target": "conflict:3", "sides": [side]}]
    notes, _, skipped = writer.feedback_notes(items, cited)
    assert notes == [] and skipped == 3


def test_rendered_disclosures_are_capped_and_count_as_disclosure() -> None:
    cited = {f"T1-E{i}": CitedEvidence(uuid.UUID(int=i), T1, "x") for i in range(1, 21)}
    items = [{"code": "undisclosed_conflict", "action": "disclose_in_limitations",
              "target": f"conflict:{i:02d}",
              "sides": [{"evidence_id": str(uuid.UUID(int=2 * i + 1)), "value": f"{100 + i}",
                         "unit": "%", "domain": "a.example", "period": None},
                        {"evidence_id": str(uuid.UUID(int=2 * i + 2)), "value": "7",
                         "unit": "%", "domain": "b.example", "period": None}]}
             for i in range(9)]
    notes, _, skipped = writer.feedback_notes(items, cited)
    assert len(notes) == writer.MAX_FEEDBACK_NOTES and skipped == 3
    from decimal import Decimal
    assert discloses(notes[:1], [{Decimal(100)}, {Decimal(7)}],
                     [frozenset({"%"}), frozenset({"%"})])


async def test_feedback_of_another_job_or_task_is_dropped(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from proofloom.agents import binding as binding_mod
    result = await v1_undisclosed(db)
    review = result.review.model_dump(mode="json")
    foreign = {**review["feedback"][0], "sides": [
        {**s, "task_id": str(uuid.uuid4())} for s in review["feedback"][0]["sides"]]}
    review["feedback"] = [review["feedback"][0], foreign]
    (rev,) = db.revisions.values()

    class Revisions:
        def __init__(self, s: Any) -> None:
            pass

        async def revision(self, job_id: uuid.UUID, version: int) -> Any:
            return SimpleNamespace(critic_review=review, content=rev["content"])

    class Inputs(WriterInputRepository):
        async def evidence_hashes(self, job_id: uuid.UUID, ids: Any) -> Any:
            return {i: (TASK[k], "h") for k, i in E.items() if i in set(ids)
                    and job_id == JOB}

    monkeypatch.setattr(writer, "CriticRepository", Revisions)
    components = binding_mod.current(*await _inputs(db))
    kept = await writer._load_feedback(None, Inputs(None), JOB,  # type: ignore[arg-type]
                                       SimpleNamespace(current_version=1), components)
    assert [i["target"] for i in kept] == [review["feedback"][0]["target"]]
    other = await writer._load_feedback(None, Inputs(None), uuid.uuid4(),  # type: ignore[arg-type]
                                        SimpleNamespace(current_version=1), components)
    assert other == ()                                        # another job: nothing resolves


async def _inputs(db: FakeDB) -> tuple[Any, Any]:
    from tests.unit.agents_sql_fakes import FakeBindingRepository, FakeSession
    session = FakeSession(db)
    await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    repo = FakeBindingRepository(session)
    return await repo.job_inputs(JOB), await repo.tasks(JOB, lock=False)


async def test_feedback_from_a_review_of_changed_inputs_is_ignored(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from proofloom.agents import binding as binding_mod
    result = await v1_undisclosed(db)
    review = result.review.model_dump(mode="json")
    review["evaluated"]["scope"] = {"sha256": "0" * 64}       # reviewed other inputs
    (rev,) = db.revisions.values()

    class Revisions:
        def __init__(self, s: Any) -> None:
            pass

        async def revision(self, job_id: uuid.UUID, version: int) -> Any:
            return SimpleNamespace(critic_review=review, content=rev["content"])

    monkeypatch.setattr(writer, "CriticRepository", Revisions)
    components = binding_mod.current(*await _inputs(db))
    assert await writer._load_feedback(None, None, JOB,  # type: ignore[arg-type]
                                       SimpleNamespace(current_version=1), components) == ()


async def test_privacy_figures_only_in_the_review_feedback_never_in_summaries_or_events(
        db: FakeDB) -> None:
    """Run summaries and events stay free of figures and passage words. The review may hold
    grounded figures ONLY inside ``feedback`` (P1, stored with the report it describes)."""
    import json
    result = await v1_undisclosed(db)
    review = result.review.model_dump(mode="json")
    assert review["feedback"]                                       # figures live here only
    outside = {k: v for k, v in review.items() if k != "feedback"}
    logs = json.dumps([[r.get("outcome", {}).get("output_summary") for r in db.runs.values()],
                       [r.get("input_summary") for r in db.runs.values()],
                       [e["payload"] for e in db.events]]).lower()
    for text in ("1,240", "980", "households", "regional energy"):
        assert text not in logs
        assert text not in json.dumps(outside).lower()
