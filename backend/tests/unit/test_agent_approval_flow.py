"""Approval binding through the real Critic, Writer domain and approval store over the
in-memory database (offline control flow; the PostgreSQL semantics are covered by the
integration tests): withdrawal and reconciliation, gate refusal durability, re-review rules,
the stale-view start guard, finish-time validation, ``approval_state`` and Writer in-flight
protection."""

from __future__ import annotations

import copy
import uuid
from typing import Any

import pytest

from proofloom.agents import critic
from proofloom.agents.approval import APPROVAL_WITHDRAWN, SqlApprovalStore
from proofloom.agents.decide import Decision
from proofloom.agents.errors import AgentError
from proofloom.agents.render import cited_refs
from proofloom.agents.sql_store import (
    WRITER_RESULT_KEY,
    CitedEvidence,
    SqlAgentStore,
    WriterCommit,
    WriterDomain,
)
from proofloom.agents.store import Execution, RunOutcome
from proofloom.database.models.enums import ReportStatus, TaskStatus
from proofloom.database.repositories.binding import JobInputs, TaskInput
from tests.unit import test_agent_critic_conflicts as base
from tests.unit.agents_sql_fakes import FakeDB, FakeSessionFactory
from tests.unit.test_agent_critic_conflicts import (
    INP,
    JOB,
    LEASE,
    OWNER,
    PASSAGES,
    S_980,
    S_1240,
    T1,
    T2,
    TASK,
    E,
    codes,
    deps,
    draft,
    h,
    report,
    summary_for,
    supported,
    t1_summary,
    write_revision,
)

db = base.db                    # the shared in-memory database fixture

APPROVED = (S_1240, S_980)


async def approve(db: FakeDB) -> Any:
    await write_revision(db, draft(APPROVED))
    d, _ = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert result.decision is Decision.APPROVE
    assert report(db)["approved_version"] == 1 and report(db)["status"] is ReportStatus.APPROVED
    return result


def withdrawals(db: FakeDB) -> list[dict[str, Any]]:
    return [e for e in db.events if e["type"] == APPROVAL_WITHDRAWN]


def critic_runs(db: FakeDB) -> list[dict[str, Any]]:
    return [r for r in db.runs.values() if r["agent"] == "critic"]


def change_uncited_t2(db: FakeDB, gap: str = "The paid-out amount is unclear.") -> None:
    summary = summary_for([E["T2-E1"]], [])
    summary["synthesis"]["gaps"] = [gap]
    db.task_states[T2] = (JOB, TaskStatus.COMPLETED, summary)


# ====================================================================== withdrawal / reconcile


async def test_an_uncited_task_change_withdraws_the_approval_and_requires_a_new_revision(
        db: FakeDB) -> None:
    first = await approve(db)
    change_uncited_t2(db)                                     # T2 is planned but NOT cited
    d, provider = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE and provider.calls == []   # critical: no LLM
    assert report(db)["approved_version"] is None and report(db)["status"] is ReportStatus.DRAFT
    (event,) = withdrawals(db)
    assert event["payload"]["reason"] == "synthesis_changed"
    assert event["payload"]["critic_attempt"] == first.attempt
    # a new epoch with the full budget; the earlier approval is kept in history
    assert result.review.epoch_start == result.attempt == 2
    assert [s["decision"] for s in result.review.superseded] == ["approve"]
    (rev,) = db.revisions.values()
    assert rev["content"]["binding"]["planned"]["RQ-002"]["task_id"] == str(T2)


async def test_reconcile_is_idempotent_and_writes_exactly_one_event(db: FakeDB) -> None:
    await approve(db)
    change_uncited_t2(db)
    store = SqlApprovalStore(FakeSessionFactory(db))  # type: ignore[arg-type]
    first = await store.reconcile(OWNER, JOB)
    second = await store.reconcile(OWNER, JOB)
    assert first.withdrawn and not first.valid and first.reason == "synthesis_changed"
    assert not second.withdrawn and second.approved_version is None
    assert len(withdrawals(db)) == 1
    assert ("isolation", "READ COMMITTED") in db.log


async def test_a_valid_approval_is_never_withdrawn_and_is_reused(db: FakeDB) -> None:
    await approve(db)
    state = await SqlApprovalStore(FakeSessionFactory(db)).reconcile(OWNER, JOB)  # type: ignore[arg-type]
    assert state.valid and not state.withdrawn and withdrawals(db) == []
    d, provider = deps(db, [])
    again = await critic.run(INP, deps=d)
    assert again.reused and again.decision is Decision.APPROVE and provider.calls == []


@pytest.mark.parametrize("change", ["plan", "topic", "description", "replacement", "missing"])
async def test_plan_scope_and_task_set_changes_invalidate(db: FakeDB, change: str) -> None:
    await approve(db)
    if change == "plan":
        plan = copy.deepcopy(db.plans[JOB])
        plan["attempt"] = 2
        db.plans[JOB] = plan
    elif change == "topic":
        db.job_topic[JOB] = "Another topic"
    elif change == "description":
        db.job_description[JOB] = "Narrower scope"
    elif change == "replacement":                             # a newer iteration of RQ-002
        newer = uuid.uuid4()
        db.task_states[newer] = copy.deepcopy(db.task_states[T2])
        db.task_meta[newer] = {**db.task_meta[T2], "iteration": 1}
    else:
        del db.task_states[T2]
    state = await SqlApprovalStore(FakeSessionFactory(db)).reconcile(OWNER, JOB)  # type: ignore[arg-type]
    assert state.withdrawn and not state.valid
    assert state.reason == {"plan": "plan_changed", "topic": "scope_changed",
                            "description": "scope_changed", "replacement": "planned_changed",
                            "missing": "planned_changed"}[change]


async def test_a_config_only_change_does_not_invalidate(db: FakeDB) -> None:
    await approve(db)
    db.job_error[JOB] = {"unrelated": True}                   # not a binding input
    state = await SqlApprovalStore(FakeSessionFactory(db)).state(OWNER, JOB)  # type: ignore[arg-type]
    assert state.valid


# ====================================================================== gate refusal durability


async def test_gate_refusal_commits_the_withdrawal_before_the_error(db: FakeDB) -> None:
    await approve(db)
    summary = t1_summary()
    del summary["synthesis"]                                  # the cited synthesis is gone
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, summary)
    for _ in range(2):                                        # process-level retry
        d, provider = deps(db, [])
        with pytest.raises(AgentError) as err:
            await critic.run(INP, deps=d)
        assert err.value.code == "synthesis_missing" and provider.calls == []
        assert report(db)["approved_version"] is None
        assert report(db)["status"] is ReportStatus.DRAFT
    assert len(withdrawals(db)) == 1
    assert len(critic_runs(db)) == 1                          # only the original approval run


async def test_a_change_between_reconcile_and_load_is_withdrawn_before_the_gate_error(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    await approve(db)
    store = critic.SqlCriticStore(FakeSessionFactory(db))  # type: ignore[arg-type]
    original = store.reconcile
    calls = 0

    async def reconcile_then_wipe(owner: uuid.UUID, job: uuid.UUID) -> Any:
        nonlocal calls
        calls += 1
        state = await original(owner, job)
        if calls == 1:                                        # committed AFTER the reconcile
            summary = t1_summary()
            del summary["synthesis"]
            db.task_states[T1] = (JOB, TaskStatus.COMPLETED, summary)
        return state

    monkeypatch.setattr(store, "reconcile", reconcile_then_wipe)
    d, _ = deps(db, [])
    d = critic.CriticDeps(d.llm, d.recorder, store, d.settings)
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "synthesis_missing" and calls == 2
    assert report(db)["approved_version"] is None and len(withdrawals(db)) == 1


# ====================================================================== re-review rules


async def test_a_to_b_to_a_re_reviews_after_withdrawal_and_can_approve_again(
        db: FakeDB) -> None:
    await approve(db)
    original = copy.deepcopy(db.task_states[T2])
    change_uncited_t2(db)
    await SqlApprovalStore(FakeSessionFactory(db)).reconcile(OWNER, JOB)  # type: ignore[arg-type]
    db.task_states[T2] = original                             # byte-identical restore
    d, provider = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert not result.reused and result.attempt == 2 and len(provider.calls) == 0  # carried
    assert result.decision is Decision.APPROVE and result.review.epoch_start == 2
    assert report(db)["approved_version"] == 1


async def test_the_epoch_budget_restarts_after_an_input_change(db: FakeDB) -> None:
    from proofloom.llm.errors import LLMUnavailableError
    await write_revision(db, draft(APPROVED))
    d, _ = deps(db, [LLMUnavailableError("x")], critic_max_attempts=2)
    first = await critic.run(INP, deps=d)
    assert first.review.final is False and first.review.epoch_start == 1
    change_uncited_t2(db)
    d, _ = deps(db, [], critic_max_attempts=2)
    second = await critic.run(INP, deps=d)                    # new epoch (critical binding)
    assert second.attempt == 2 and second.review.epoch_start == 2


# ====================================================================== the stale-view guard


async def test_a_stale_view_creates_no_run_and_no_llm_call_then_reloads(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    await write_revision(db, draft(APPROVED))
    store = critic.SqlCriticStore(FakeSessionFactory(db))  # type: ignore[arg-type]
    real_load = store.load
    passes = 0

    async def load_then_change(owner: uuid.UUID, job: uuid.UUID) -> Any:
        nonlocal passes
        passes += 1
        view = await real_load(owner, job)
        if passes == 1:                                       # a commit after the snapshot
            change_uncited_t2(db, "A gap committed concurrently.")
        return view

    monkeypatch.setattr(store, "load", load_then_change)
    d, provider = deps(db, [])
    d = critic.CriticDeps(d.llm, d.recorder, store, d.settings)
    result = await critic.run(INP, deps=d)
    assert passes == 2 and len(critic_runs(db)) == 1 and result.attempt == 1
    assert provider.calls == []                               # binding critical: no verdicts
    assert not [e for e in db.events if e["key"].endswith(":a0:started")]


async def test_three_continuously_stale_passes_fail_with_stale_view(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    await approve(db)
    store = critic.SqlCriticStore(FakeSessionFactory(db))  # type: ignore[arg-type]
    real_load = store.load
    n = 0

    async def always_stale(owner: uuid.UUID, job: uuid.UUID) -> Any:
        nonlocal n
        n += 1
        view = await real_load(owner, job)
        change_uncited_t2(db, f"Gap {n}.")
        return view

    monkeypatch.setattr(store, "load", always_stale)
    runs_before = len(critic_runs(db))
    d, provider = deps(db, [])
    d = critic.CriticDeps(d.llm, d.recorder, store, d.settings)
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "stale_view" and n == 3
    assert len(critic_runs(db)) == runs_before and provider.calls == []
    assert report(db)["approved_version"] is None and len(withdrawals(db)) == 1


async def test_a_change_during_evaluation_is_rejected_at_finish(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    await approve(db)
    change_uncited_t2(db, "First change.")
    await SqlApprovalStore(FakeSessionFactory(db)).reconcile(OWNER, JOB)  # type: ignore[arg-type]
    real_structural = critic.structural_issues

    def change_during_body(view: Any) -> Any:
        change_uncited_t2(db, "Second change, during the evaluation.")
        return real_structural(view)

    monkeypatch.setattr(critic, "structural_issues", change_during_body)
    d, _ = deps(db, [])
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "stale_review"
    assert critic_runs(db)[-1]["status"].value == "failed"
    assert report(db)["approved_version"] is None


# ====================================================================== approval_state


async def test_approval_state_reads_one_read_only_snapshot(db: FakeDB) -> None:
    await approve(db)
    db.log.clear()
    store = SqlApprovalStore(FakeSessionFactory(db))  # type: ignore[arg-type]
    state = await store.state(OWNER, JOB)
    assert state.valid and state.version == 1 and state.approved_version == 1
    assert db.log[1] == ("isolation", "REPEATABLE READ") and db.log[2] == ("set_read_only",)
    assert not any(e[0] in ("withdraw_approval", "event") for e in db.log)
    change_uncited_t2(db)
    after = await store.state(OWNER, JOB)
    assert not after.valid and after.reason == "synthesis_changed"
    assert after.approved_version == 1                        # state never withdraws
    with pytest.raises(AgentError):
        await store.state(uuid.uuid4(), JOB)                  # another owner


# ====================================================================== Writer in-flight


async def commit_with_binding(db: FakeDB, mutate: Any) -> WriterCommit:
    from proofloom.agents import binding
    from tests.unit.agents_sql_fakes import FakeBindingRepository, FakeSession
    session = FakeSession(db)
    await session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    repo = FakeBindingRepository(session)
    captured = binding.current(await repo.job_inputs(JOB),
                               await repo.tasks(JOB, lock=False))   # "load" snapshot
    mutate(db)                                                # committed during generation
    d = draft(APPROVED)
    cited = {r: CitedEvidence(E[r], TASK[r], h(PASSAGES[r])) for r in set(cited_refs(d))}
    return WriterCommit(1, d, cited, binding=captured)


@pytest.mark.parametrize(("mutate", "code"), [
    (lambda db: change_uncited_t2(db), "stale_synthesis"),
    (lambda db: db.job_topic.__setitem__(JOB, "Other"), "stale_scope"),
    (lambda db: db.plans.__setitem__(JOB, {**db.plans[JOB], "attempt": 3}), "stale_plan"),
    (lambda db: db.task_states.pop(T2), "stale_planned"),
])
async def test_the_writer_never_saves_a_revision_from_stale_inputs(
        db: FakeDB, mutate: Any, code: str) -> None:
    commit = await commit_with_binding(db, mutate)
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    ex = await store.start(job_id=JOB, agent="writer", scope="writer:v1",
                           lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    assert isinstance(ex, Execution)
    with pytest.raises(AgentError) as err:
        await store.complete(ex, RunOutcome(duration_ms=1), {WRITER_RESULT_KEY: commit})
    assert err.value.code == code
    assert db.revisions == {} and db.reports == {} and db.claims == {}


async def test_writer_feedback_must_match_the_snapshot_and_the_passage(db: FakeDB) -> None:
    commit = await commit_with_binding(db, lambda _: None)
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    bad = WriterCommit(1, commit.draft, commit.cited, binding=commit.binding,
                       feedback={E["T1-E1"]: (("t1-e1.example", "9,999"),)})
    ex = await store.start(job_id=JOB, agent="writer", scope="writer:v1",
                           lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    assert isinstance(ex, Execution)
    with pytest.raises(AgentError) as err:
        await store.complete(ex, RunOutcome(duration_ms=1), {WRITER_RESULT_KEY: bad})
    assert err.value.code == "feedback_inconsistent" and db.revisions == {}


async def test_the_binding_and_provenance_are_stored_immutably_with_the_revision(
        db: FakeDB) -> None:
    await write_revision(db, draft(APPROVED))
    (rev,) = db.revisions.values()
    b = rev["content"]["binding"]
    assert b["format"] == "proofloom.binding.v2" and set(b["planned"]) == {"RQ-001", "RQ-002"}
    assert all("unavailable" not in v for v in b["planned"].values())


def test_job_inputs_have_no_config_field() -> None:
    assert set(JobInputs.__dataclass_fields__) == {"id", "owner_id", "topic", "description",
                                                   "plan"}
    assert "result_summary" in TaskInput.__dataclass_fields__
