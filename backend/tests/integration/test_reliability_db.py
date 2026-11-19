"""Critic reliability remediation against the real PostgreSQL ``_test`` database.

Approval binding (plan, scope, every planned task, cited syntheses, evidence), durable and
idempotent withdrawal, ``approval_state`` snapshot isolation, the Critic start guard and its
locks, finish-time validation, Writer in-flight protection, D1 / D6 / P8 / P1 on real rows.
Scripted LLM, search and fetch: no Ollama, no network. Real SQL, transactions and locks.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import psycopg
import pytest
from sqlalchemy.exc import DBAPIError

from proofloom.agents import approval, critic, writer
from proofloom.agents.approval import APPROVAL_WITHDRAWN, SqlApprovalStore
from proofloom.agents.conflicts import ACKNOWLEDGED, UNDISCLOSED
from proofloom.agents.critic import CriticDeps, SqlCriticStore
from proofloom.agents.decide import Decision
from proofloom.agents.errors import AgentError
from proofloom.agents.planner import PlanLimits, PlannerDomain, PlannerInput
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore, WriterDomain
from proofloom.agents.writer import SqlWriterStore, WriterDeps, WriterInput
from proofloom.core.config import get_settings
from proofloom.database.repositories.binding import BindingRepository
from proofloom.database.session import Database
from tests.integration.test_critic_conflicts_db import codes
from tests.integration.test_critic_independent_conflicts_db import (
    C980,
    C1240,
    LEASE,
    PAGES,
    tamper,
    vworld,
)
from tests.integration.test_researcher_db import fetch, settings
from tests.unit.agents_fakes import llm_service

pytestmark = pytest.mark.integration

# D1: two rows that each state an installation AND an application figure
PAGES[41] = ("In 2026, Varnholt installed 1,240 solar panels. In 2026, the Varnholt council "
             "approved 1,500 solar applications.")
PAGES[42] = ("In 2026, Varnholt installed 980 solar panels. In 2026, the Varnholt council "
             "approved 1,100 solar applications.")
D1_A = "In 2026, Varnholt installed 1,240 solar panels."
D1_B = "In 2026, Varnholt installed 980 solar panels."


# ====================================================================== helpers


async def approved(pg: Any, db: Database, tag: str) -> Any:
    """An APPROVED report whose revision cites only T1 (T2 is planned but uncited)."""
    w = await vworld(pg, db, tag)
    await w.write([(C1240, ["1,240"])], cite_t2=False)
    result = await w.review(pg)
    assert result.decision is Decision.APPROVE, codes(result.review)
    s = await w.persisted(pg)
    assert (s["status"], s["approved"]) == ("approved", 1)
    return w


async def report(pg: Any, w: Any) -> tuple[Any, ...]:
    (row,) = await fetch(pg, "SELECT current_version, approved_version, status::text "
                             "FROM reports WHERE job_id = %s", w.job)
    return row


async def withdrawals(pg: Any, w: Any) -> list[dict[str, Any]]:
    rows = await fetch(pg, "SELECT payload FROM research_events WHERE job_id = %s AND "
                           "event_type = %s ORDER BY seq", w.job, APPROVAL_WITHDRAWN)
    return [r[0] for r in rows]


async def critic_runs(pg: Any, w: Any) -> list[tuple[Any, ...]]:
    return await fetch(pg, "SELECT execution_key, status::text, error FROM agent_runs WHERE "
                           "job_id = %s AND agent_name = 'critic' ORDER BY execution_key", w.job)


async def sql(pg: Any, statement: str, *args: Any) -> None:
    await pg.execute(statement, args)
    await pg.commit()


async def set_synthesis(pg: Any, task: uuid.UUID, path: str, value: Any) -> None:
    await sql(pg, "UPDATE research_tasks SET result_summary = jsonb_set(result_summary, %s, "
                  "%s::jsonb) WHERE id = %s", "{synthesis," + path + "}", json.dumps(value), task)


def store(db: Database) -> SqlApprovalStore:
    return SqlApprovalStore(db.session_factory)


# ====================================================================== binding: uncited tasks


@pytest.mark.parametrize("change", ["finding", "conflict", "gap"])
async def test_uncited_changes_after_the_revision_invalidate_the_approval(
        pg: Any, database: Database, change: str) -> None:
    w = await approved(pg, database, f"u{change[:3]}")
    (content_before,) = await fetch(pg, "SELECT content, markdown FROM report_revisions rv "
                                        "JOIN reports r ON r.id = rv.report_id "
                                        "WHERE r.job_id = %s", w.job)
    if change == "finding":
        await set_synthesis(pg, w.t2, "findings", [{"statement": "A new finding.",
                                                    "refs": ["E1"]}])
    elif change == "conflict":
        await set_synthesis(pg, w.t2, "conflicts", [{
            "description": "The budget and the payout differ (3.1 million vs 2,900,000).",
            "refs": ["E1", "E2"]}])
    else:
        await set_synthesis(pg, w.t2, "gaps", ["The payout schedule is not covered."])
    state = await store(database).state(w.owner, w.job)
    assert not state.valid and state.reason == "synthesis_changed"
    result = await w.review(pg)                         # reconcile → re-review (critical)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE
    assert await report(pg, w) == (1, None, "draft")
    (event,) = await withdrawals(pg, w)
    assert event["reason"] == "synthesis_changed" and event["version"] == 1
    (content_after,) = await fetch(pg, "SELECT content, markdown FROM report_revisions rv "
                                       "JOIN reports r ON r.id = rv.report_id "
                                       "WHERE r.job_id = %s", w.job)
    assert content_after == content_before                         # immutable revision
    review = (await w.persisted(pg))["review"]
    assert [s["decision"] for s in review["superseded"]] == ["approve"]   # history kept


@pytest.mark.parametrize(("change", "reason"), [
    ("topic", "scope_changed"), ("description", "scope_changed"), ("plan", "plan_changed"),
    ("question", "planned_changed"), ("replacement", "planned_changed"),
    ("deleted_synthesis", "synthesis_changed")])
async def test_plan_scope_and_planned_task_changes_invalidate(
        pg: Any, database: Database, change: str, reason: str) -> None:
    w = await approved(pg, database, f"p{change[:4]}")
    if change == "topic":
        await sql(pg, "UPDATE research_jobs SET topic = 'Other topic' WHERE id = %s", w.job)
    elif change == "description":
        await sql(pg, "UPDATE research_jobs SET description = 'Narrower' WHERE id = %s", w.job)
    elif change == "plan":
        await sql(pg, "UPDATE research_jobs SET plan = jsonb_set(plan, '{attempt}', '2') "
                      "WHERE id = %s", w.job)
    elif change == "question":
        await sql(pg, "UPDATE research_tasks SET question = question || ' Revised?' "
                      "WHERE id = %s", w.t2)
    elif change == "replacement":
        await sql(pg, "INSERT INTO research_tasks (job_id, question_key, question, iteration, "
                      "status) SELECT job_id, question_key, question, 1, 'pending' "
                      "FROM research_tasks WHERE id = %s", w.t2)
    else:
        await sql(pg, "UPDATE research_tasks SET result_summary = result_summary - 'synthesis' "
                      "WHERE id = %s", w.t2)
    state = await store(database).reconcile(w.owner, w.job)
    assert state.withdrawn and not state.valid and state.reason == reason
    assert await report(pg, w) == (1, None, "draft")
    assert [e["reason"] for e in await withdrawals(pg, w)] == [reason]


async def test_a_config_only_change_does_not_invalidate(pg: Any, database: Database) -> None:
    w = await approved(pg, database, "cfg")
    await sql(pg, "UPDATE research_jobs SET config = '{\"anything\": 1}' WHERE id = %s", w.job)
    assert (await store(database).reconcile(w.owner, w.job)).valid
    assert await report(pg, w) == (1, 1, "approved") and await withdrawals(pg, w) == []


async def test_a_replan_after_approval_is_refused_and_the_approval_stands(
        pg: Any, database: Database) -> None:
    from proofloom.agents import planner
    from proofloom.agents.errors import PlanLockedError
    from tests.integration.test_researcher_db import PLAN
    w = await approved(pg, database, "rp")
    service, _ = llm_service([PLAN])
    agent_store = SqlAgentStore(database.session_factory,
                                {"planner": PlannerDomain(PlanLimits.from_settings(settings()))})
    with pytest.raises(PlanLockedError):
        await planner.run(PlannerInput(job_id=w.job, topic="Solar panels"),
                          deps=planner.PlannerDeps(service, AgentRunRecorder(
                              agent_store, lease_seconds=LEASE), settings()), force=True)
    assert (await store(database).state(w.owner, w.job)).valid
    assert await report(pg, w) == (1, 1, "approved")


async def test_evidence_binding_detects_a_tampered_cited_passage(
        pg: Any, database: Database) -> None:
    w = await approved(pg, database, "evt")
    await tamper(pg, "UPDATE evidence SET passage = 'Altered.' WHERE id = %s",
                 w.eid(w.t1, "1,240"))
    state = await store(database).reconcile(w.owner, w.job)
    assert state.withdrawn and state.reason == "evidence_changed"


# ====================================================================== durability


async def test_gate_refusal_withdrawal_survives_a_process_level_retry(
        pg: Any, database: Database, clean_db: str) -> None:
    w = await approved(pg, database, "gate")
    await sql(pg, "UPDATE research_tasks SET result_summary = result_summary - 'synthesis' "
                  "WHERE id = %s", w.t1)                      # the CITED synthesis is gone
    for _ in range(2):                                        # two separate "processes"
        fresh = Database(get_settings().db, url=clean_db)
        try:
            w.db = fresh
            with pytest.raises(AgentError) as err:
                await w.review(pg, replies=[])
            assert err.value.code == "synthesis_missing"
        finally:
            await fresh.dispose()
        assert await report(pg, w) == (1, None, "draft")      # committed before the error
    assert len(await withdrawals(pg, w)) == 1
    assert len(await critic_runs(pg, w)) == 1                 # only the approving run
    w.db = database


async def test_concurrent_reconciliations_withdraw_once(pg: Any, database: Database) -> None:
    w = await approved(pg, database, "conc")
    await set_synthesis(pg, w.t2, "gaps", ["Concurrent change."])
    a, b = await asyncio.gather(store(database).reconcile(w.owner, w.job),
                                store(database).reconcile(w.owner, w.job))
    assert sorted([a.withdrawn, b.withdrawn]) == [False, True]
    assert len(await withdrawals(pg, w)) == 1 and await report(pg, w) == (1, None, "draft")


# ====================================================================== approval_state snapshot


async def test_approval_state_never_reports_a_mixed_state_as_valid(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    """Approved v1 (bound to synthesis A), then T2 rewritten to B (stored approval lags).
    The reader reads the report and review, PAUSES, meanwhile reconcile withdraws and B is
    restored to A; the reader then reads the tasks. In its one snapshot the truth was
    'invalid' (tasks B): it must say so. A READ COMMITTED reader would combine the early
    'approved' report with the late 'A' tasks into a valid approval that never existed."""
    w = await approved(pg, database, "mix")
    ((original,),) = await fetch(pg, "SELECT result_summary FROM research_tasks "
                                     "WHERE id = %s", w.t2)
    await set_synthesis(pg, w.t2, "gaps", ["Changed."])
    paused, release = asyncio.Event(), asyncio.Event()
    real = BindingRepository.job_inputs
    reader: dict[str, int] = {"calls": 0}

    async def pausing(self: Any, job_id: uuid.UUID, owner_id: Any = None, *,
                      lock: bool = False) -> Any:
        result = await real(self, job_id, owner_id, lock=lock)
        if getattr(self.session, "pause_reader", False):
            reader["calls"] += 1
            if reader["calls"] == 2:                  # inside evaluate: report + review read
                paused.set()
                await release.wait()
        return result

    monkeypatch.setattr(BindingRepository, "job_inputs", pausing)

    async def read(isolation: str) -> Any:
        async with database.session_factory() as session, session.begin():
            session.pause_reader = True  # type: ignore[attr-defined]
            if isolation == "REPEATABLE READ":
                await approval.read_only_snapshot(session)
            else:
                await session.connection(execution_options={"isolation_level": isolation})
            await BindingRepository(session).job_inputs(w.job, w.owner)
            validity, _, _ = await approval.evaluate(session, w.job, lock=False)
            return validity

    async def interleave(isolation: str) -> Any:
        reader["calls"] = 0
        paused.clear()
        release.clear()
        task = asyncio.create_task(read(isolation))
        await asyncio.wait_for(paused.wait(), 10)
        await store(database).reconcile(w.owner, w.job)          # withdraws (committed)
        await sql(pg, "UPDATE research_tasks SET result_summary = %s::jsonb WHERE id = %s",
                  json.dumps(original), w.t2)                   # A restored (committed)
        release.set()
        return await asyncio.wait_for(task, 10)

    snapshot = await interleave("REPEATABLE READ")
    assert not snapshot.valid and snapshot.reason == "synthesis_changed"
    # sensitivity control: the same interleaving under READ COMMITTED is fooled
    await sql(pg, "UPDATE reports SET approved_version = 1, status = 'approved' "
                  "WHERE job_id = %s", w.job)
    await set_synthesis(pg, w.t2, "gaps", ["Changed."])
    mixed = await interleave("READ COMMITTED")
    assert mixed.valid                                           # a state that never existed


async def test_approval_state_is_read_only_and_sees_later_commits_next_time(
        pg: Any, database: Database) -> None:
    w = await approved(pg, database, "ro")
    async with database.session_factory() as session, session.begin():
        await approval.read_only_snapshot(session)
        assert (await BindingRepository(session).job_inputs(w.job)) is not None
        with pytest.raises(DBAPIError) as err:
            await session.execute(
                __import__("sqlalchemy").text("UPDATE reports SET title = 'x' WHERE job_id = "
                                              ":j"), {"j": w.job})
        assert getattr(err.value.orig, "sqlstate", None) == "25006"
    async with database.session_factory() as session, session.begin():
        await approval.read_only_snapshot(session)
        await BindingRepository(session).job_inputs(w.job)       # the snapshot is taken here
        await set_synthesis(pg, w.t2, "gaps", ["After the snapshot."])
        validity, _, _ = await approval.evaluate(session, w.job, lock=False)
        assert validity.valid                                    # the snapshot's truth
    state = await store(database).state(w.owner, w.job)
    assert not state.valid and state.reason == "synthesis_changed"   # the next call


# ====================================================================== the Critic start guard


async def test_a_change_after_the_view_creates_no_run_and_the_critic_reloads(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    w = await approved(pg, database, "guard")
    await set_synthesis(pg, w.t2, "gaps", ["First change."])
    real_load = SqlCriticStore.load
    passes = {"n": 0}

    async def load_then_commit(self: Any, owner: uuid.UUID, job: uuid.UUID) -> Any:
        view = await real_load(self, owner, job)
        passes["n"] += 1
        if passes["n"] == 1:                                   # committed after the snapshot
            await set_synthesis(pg, w.t2, "gaps", ["Second change."])
        return view

    monkeypatch.setattr(SqlCriticStore, "load", load_then_commit)
    runs_before = await critic_runs(pg, w)
    result = await w.review(pg, replies=[])
    assert passes["n"] == 2 and "revision_binding_mismatch" in codes(result.review)
    runs = await critic_runs(pg, w)
    assert len(runs) == len(runs_before) + 1                    # the stale pass wrote nothing
    started = await fetch(pg, "SELECT count(*) FROM research_events WHERE job_id = %s AND "
                              "event_type = 'agent.started' AND agent_name = 'critic'", w.job)
    assert started[0][0] == len(runs)


async def test_the_guard_holds_the_task_locks_until_the_start_commits(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch, psycopg_url: str) -> None:
    w = await approved(pg, database, "glock")
    await set_synthesis(pg, w.t2, "gaps", ["A change."])
    real_tasks = BindingRepository.tasks
    blocked: dict[str, Any] = {}

    async def tasks_then_probe(self: Any, job_id: uuid.UUID, *, lock: bool) -> Any:
        rows = await real_tasks(self, job_id, lock=lock)
        if lock and "sqlstate" not in blocked:
            async with await psycopg.AsyncConnection.connect(psycopg_url) as other:
                await other.execute("SET lock_timeout = '300ms'")
                try:
                    await other.execute("UPDATE research_tasks SET result_summary = "
                                        "result_summary WHERE id = %s", (w.t2,))
                    blocked["sqlstate"] = None
                except psycopg.errors.LockNotAvailable as exc:
                    blocked["sqlstate"] = exc.sqlstate
        return rows

    monkeypatch.setattr(BindingRepository, "tasks", tasks_then_probe)
    await store(database).reconcile(w.owner, w.job)             # FOR SHARE held to commit
    assert blocked["sqlstate"] == "55P03"


async def test_a_change_during_the_evaluation_is_rejected_at_finish(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    w = await approved(pg, database, "fin")
    await set_synthesis(pg, w.t2, "gaps", ["First change."])
    async def commit_change() -> None:
        await set_synthesis(pg, w.t2, "gaps", ["Changed during the evaluation."])

    original_body_hook = critic._review

    async def review_with_change(inp: Any, view: Any, deps: Any) -> Any:
        real_store = deps.recorder.store
        real_complete = real_store.complete

        async def complete(execution: Any, outcome: Any, result: Any) -> None:
            await commit_change()                               # after start, before finish
            await real_complete(execution, outcome, result)

        monkeypatch.setattr(real_store, "complete", complete)
        return await original_body_hook(inp, view, deps)

    monkeypatch.setattr(critic, "_review", review_with_change)
    with pytest.raises(AgentError) as err:
        await w.review(pg, replies=[])
    assert err.value.code == "stale_review"
    runs = await critic_runs(pg, w)
    assert runs[-1][1] == "failed" and runs[-1][2]["code"] == "stale_review"
    assert (await report(pg, w))[1] is None                     # never re-approved


# ====================================================================== Writer in-flight


@pytest.mark.parametrize(("change", "code"), [
    ("synthesis", "stale_synthesis"), ("topic", "stale_scope"), ("plan", "stale_plan"),
    ("question", "stale_planned")])
async def test_the_writer_rejects_inputs_changed_between_load_and_finish(
        pg: Any, database: Database, change: str, code: str) -> None:
    w = await vworld(pg, database, f"wf{change[:3]}")

    class ChangingStore(SqlWriterStore):
        async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> Any:
            view = await super().load(owner_id, job_id)
            if change == "synthesis":
                await set_synthesis(pg, w.t2, "gaps", ["Committed during generation."])
            elif change == "topic":
                await sql(pg, "UPDATE research_jobs SET topic = 'x' WHERE id = %s", w.job)
            elif change == "plan":
                await sql(pg, "UPDATE research_jobs SET plan = jsonb_set(plan, '{attempt}', "
                              "'5') WHERE id = %s", w.job)
            else:
                await sql(pg, "UPDATE research_tasks SET question = question || ' Again?' "
                              "WHERE id = %s", w.t2)
            return view

    sections = json.dumps({"sections": [{"paragraphs": [[{"text": C1240, "refs": [
        w.jref(w.t1, "1,240")]}]]}, {"paragraphs": []}]})
    summary = json.dumps({"title": "Solar 2026", "summary": [[{
        "text": "The report covers installations.", "refs": [w.jref(w.t1, "1,240")]}]]})
    service, _ = llm_service([sections, summary])
    agent_store = SqlAgentStore(database.session_factory, {"writer": WriterDomain()})
    with pytest.raises(AgentError) as err:
        await writer.run(WriterInput(owner_id=w.owner, job_id=w.job),
                         deps=WriterDeps(service, AgentRunRecorder(agent_store,
                                                                   lease_seconds=LEASE),
                                         ChangingStore(database.session_factory), settings()))
    assert err.value.code == code
    assert await fetch(pg, "SELECT count(*) FROM reports WHERE job_id = %s", w.job) == [(0,)]
    assert await fetch(pg, "SELECT count(*) FROM research_claims WHERE job_id = %s",
                       w.job) == [(0,)]
    (run,) = await fetch(pg, "SELECT status::text, error FROM agent_runs WHERE job_id = %s "
                             "AND agent_name = 'writer'", w.job)
    assert run[0] == "failed" and run[1]["code"] == code


async def test_the_writer_finish_holds_the_task_locks(
        pg: Any, database: Database, psycopg_url: str) -> None:
    w = await vworld(pg, database, "wlock")
    outcome: dict[str, Any] = {}

    async def probe(session: Any) -> None:                      # between evidence and sources
        async with await psycopg.AsyncConnection.connect(psycopg_url) as other:
            await other.execute("SET lock_timeout = '300ms'")
            try:
                await other.execute("UPDATE research_tasks SET result_summary = result_summary "
                                    "WHERE id = %s", (w.t2,))
                outcome["sqlstate"] = None
            except psycopg.errors.LockNotAvailable as exc:
                outcome["sqlstate"] = exc.sqlstate

    sections = json.dumps({"sections": [{"paragraphs": [[{"text": C1240, "refs": [
        w.jref(w.t1, "1,240")]}]]}, {"paragraphs": []}]})
    summary = json.dumps({"title": "Solar 2026", "summary": [[{
        "text": "The report covers installations.", "refs": [w.jref(w.t1, "1,240")]}]]})
    service, _ = llm_service([sections, summary])
    agent_store = SqlAgentStore(database.session_factory,
                                {"writer": WriterDomain(before_source_lock=probe)})
    await writer.run(WriterInput(owner_id=w.owner, job_id=w.job),
                     deps=WriterDeps(service, AgentRunRecorder(agent_store, lease_seconds=LEASE),
                                     SqlWriterStore(database.session_factory), settings()))
    assert outcome["sqlstate"] == "55P03"                       # uncited T2 is FOR SHARE too
    (content,) = await fetch(pg, "SELECT rv.content FROM report_revisions rv JOIN reports r "
                                 "ON r.id = rv.report_id WHERE r.job_id = %s", w.job)
    b = content[0]["binding"]
    assert b["format"] == "proofloom.binding.v2" and set(b["planned"]) == {"RQ-001", "RQ-002"}
    assert b["writer"]["prompt_version"] and "model" in b["writer"]
    with pytest.raises(psycopg.errors.RestrictViolation):        # still immutable (0003)
        await pg.execute("UPDATE report_revisions SET content = content || '{\"x\": 1}' "
                         "WHERE report_id = (SELECT id FROM reports WHERE job_id = %s)",
                         (w.job,))
    await pg.rollback()


# ====================================================================== D1 / D6 / P8 / P1


async def test_d1_a_flagged_application_pair_does_not_hide_the_installation_conflict(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "d1", (41, 42),
                     t1=[("The application figures differ (1,500 vs 1,100).",
                          ["1,500", "1,100"])])
    await w.write([(D1_A, ["1,240"]), (D1_B, ["980"])])
    result = await w.review(pg)
    assert UNDISCLOSED in codes(result.review) and result.decision is Decision.REVISE
    cov = result.review.conflict_coverage
    assert cov["pairs_compared"] >= 1 and cov["conflicts_unrepresented"] >= 1
    assert result.review.coverage_status in ("complete", "partial")


async def test_d6_a_tampered_uncited_conflict_side_is_critical(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "d6",
                     t1=[("There is a conflict between 1,240 and 980 installations.",
                          ["1,240", "980"])])
    await w.write([(C1240, ["1,240"])])                        # the 980 side is NOT cited
    side = w.eid(w.t1, "980")
    await tamper(pg, "UPDATE evidence SET passage = 'Altered.' WHERE id = %s", side)
    result = await w.review(pg, replies=[])
    found = {(i["code"], i["target"]) for i in result.review.issues}
    assert ("evidence_hash_mismatch", f"evidence:{side}") in found
    assert result.decision is not Decision.APPROVE


async def test_p1_feedback_reaches_the_next_revision_and_converges(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "p1")                     # the Synthesizer missed it
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    first = await w.review(pg)
    assert codes(first.review) == [UNDISCLOSED]
    (item,) = (await w.persisted(pg))["review"]["feedback"]   # persisted, grounded
    assert item["action"] == "disclose_in_limitations"
    assert sorted(s["value"] for s in item["sides"]) == ["1,240", "980"]
    owned = {r[0] for r in await fetch(pg, "SELECT id::text FROM evidence WHERE job_id = %s",
                                       w.job)}
    assert {s["evidence_id"] for s in item["sides"]} <= owned
    assert await w.write([(C1240, ["1,240"]), (C980, ["980"])]) == 2
    limitations = (await w.persisted(pg))["content"]["draft"]["limitations"]
    (note,) = [x for x in limitations if x.startswith(writer.FEEDBACK_PREFIX)]
    assert "1,240" in note and "980" in note
    second = await w.review(pg)
    assert codes(second.review) == [ACKNOWLEDGED] and second.decision is Decision.APPROVE
    s = await w.persisted(pg)
    assert (s["status"], s["approved"]) == ("approved", 2)
    assert (await store(database).state(w.owner, w.job)).valid


async def test_p1_feedback_of_another_job_is_never_used(pg: Any, database: Database) -> None:
    a = await vworld(pg, database, "p1a")
    await a.write([(C1240, ["1,240"]), (C980, ["980"])])
    await a.review(pg)
    b = await vworld(pg, database, "p1b")
    await b.write([(C1240, ["1,240"]), (C980, ["980"])])
    limitations = (await b.persisted(pg))["content"]["draft"]["limitations"]
    assert not [x for x in limitations if x.startswith(writer.FEEDBACK_PREFIX)]


def test_critic_deps_type_is_unchanged() -> None:
    assert CriticDeps.__dataclass_fields__.keys() >= {"llm", "recorder", "store", "settings"}
