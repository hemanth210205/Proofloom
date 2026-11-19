"""Synthesizer against the real PostgreSQL ``_test`` database (plan v6 §3, §4, §8).

Real SQL end to end: Planner → ``materialize_plan`` → Researcher (Stage 5 over the real
``SqlAcquisitionStore``) → Synthesizer (``SqlSynthesizerStore`` + ``SqlAgentStore`` +
``SynthesizerDomain``). Locks are PostgreSQL's: the synthesizer's finish holds the task row
``FOR NO KEY UPDATE``; Stage 5's ``begin_execution`` takes it ``FOR UPDATE``. Network stays
offline: scripted LLM, search provider and fetcher. No Ollama, no live search.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import psycopg
import pytest

from proofloom.agents import researcher, synthesizer
from proofloom.agents.errors import AgentError, RefError
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.agents.synthesizer import (
    SqlSynthesizerStore,
    SynthesizerDeps,
    SynthesizerDomain,
    SynthesizerInput,
)
from proofloom.database.repositories.synthesis import SynthesisRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMOutputValidationError
from proofloom.search.errors import SearchUnavailableError
from tests.integration.test_researcher_db import Harness, fetch, settings
from tests.unit.agents_fakes import llm_service
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

LEASE = 60.0
STAGE5_KEYS = {"execution", "state", "status", "reason", "partial", "counts",
               "evidence_inserted", "shared_passages"}


def reply(findings: list[tuple[str, list[str]]] = (), conflicts: list[Any] = (),
          gaps: list[str] = ()) -> str:
    return json.dumps({"findings": [{"statement": s, "refs": r} for s, r in findings],
                       "conflicts": [{"description": d, "refs": r} for d, r in conflicts],
                       "gaps": list(gaps)})


GOOD = reply([("Modules reached record efficiency.", ["E1"]), ("Another survey agrees.", ["E2"])],
             [("Surveys disagree on the exact value.", ["E1", "E2"])],
             ["Costs are not covered."])
PRIVATE = ("solar", "module", "percent", "survey", "costs", "efficiency")


def synth_deps(db: Database, replies: list[Any]) -> tuple[SynthesizerDeps, Any]:
    service, provider = llm_service(replies)
    store = SqlAgentStore(db.session_factory, {"synthesizer": SynthesizerDomain()})
    return SynthesizerDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                           SqlSynthesizerStore(db.session_factory), settings()), provider


async def researched(pg: Any, db: Database, *, provider: ScriptedProvider | None = None,
                     tag: str = "s") -> Harness:
    h = Harness(db, provider)
    await h.plan_job(pg, tag)
    await researcher.run(h.inp(), deps=h.deps)
    return h


def sinp(h: Harness, **kw: Any) -> SynthesizerInput:
    fields = {"owner_id": h.owner, "job_id": h.job, "task_id": h.tasks["RQ-001"]} | kw
    return SynthesizerInput(**fields)


async def summary(pg: Any, task: uuid.UUID) -> tuple[str, dict[str, Any]]:
    (row,) = await fetch(pg, "SELECT status::text, result_summary FROM research_tasks "
                             "WHERE id = %s", task)
    return row[0], row[1]


async def synth_runs(pg: Any, job: uuid.UUID) -> list[tuple[Any, ...]]:
    return await fetch(pg, "SELECT execution_key, status::text, task_id, error, "
                           "input_summary, output_summary FROM agent_runs WHERE job_id = %s "
                           "AND agent_name = 'synthesizer' ORDER BY execution_key", job)


async def waiting_on_locks(pg: Any) -> int:
    (n,) = (await fetch(pg, "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = "
                            "'Lock' AND datname = current_database()"))[0]
    return int(n)


async def until_waiting(pg: Any, task: asyncio.Task[Any]) -> None:
    for _ in range(200):
        if await waiting_on_locks(pg):
            return
        assert not task.done(), "finished without waiting on the lock"
        await asyncio.sleep(0.025)
    raise AssertionError("never waited on the lock")


# ---------------------------------------------------------------- loading and refs


async def test_evidence_is_this_tasks_own_in_the_deterministic_order(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    other = await researched(pg, database, tag="o")                # another job's evidence
    task = h.tasks["RQ-001"]
    expected = [r[0] for r in await fetch(
        pg, "SELECT id FROM evidence WHERE job_id = %s AND task_id = %s ORDER BY "
            "relevance_score DESC NULLS LAST, ranking_score DESC NULLS LAST, id", h.job, task)]
    assert len(expected) >= 2
    view = await SqlSynthesizerStore(database.session_factory).load(h.owner, h.job, task)
    assert [e.id for e in view.evidence] == expected
    others = {r[0] for r in await fetch(pg, "SELECT id FROM evidence WHERE job_id = %s",
                                        other.job)}
    assert others and not others & set(expected)
    d, provider = synth_deps(database, [GOOD])
    result = await synthesizer.run(sinp(h), deps=d)
    n = min(len(expected), d.settings.agents.synth_max_evidence)
    assert result.synthesis.refs == {f"E{i}": str(e)
                                     for i, e in enumerate(expected[:n], start=1)}
    user = provider.calls[0]["messages"][-1].content
    assert user.index('ref="E1"') < user.index('ref="E2"')


async def test_owner_and_job_scoping_refuse_before_any_run_or_call(
        pg: Any, database: Database) -> None:
    a = await researched(pg, database, tag="a")
    b = await researched(pg, database, tag="b")
    d, provider = synth_deps(database, [GOOD])
    for inp, code in [(sinp(a, owner_id=b.owner), "task_not_found"),
                      (sinp(a, job_id=b.job), "foreign_task"),
                      (sinp(a, task_id=uuid.uuid4()), "task_not_found")]:
        with pytest.raises(AgentError) as err:
            await synthesizer.run(inp, deps=d)
        assert err.value.code == code
    assert provider.calls == [] and await synth_runs(pg, a.job) == []
    assert "synthesis" not in (await summary(pg, a.tasks["RQ-001"]))[1]


# ---------------------------------------------------------------- persistence and reuse


async def test_synthesis_is_merged_into_result_summary_keeping_stage5_fields(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    status_before, before = await summary(pg, task)
    d, provider = synth_deps(database, [GOOD])
    result = await synthesizer.run(sinp(h), deps=d)
    status_after, after = await summary(pg, task)
    assert status_after == status_before == "completed"
    assert {k: v for k, v in after.items() if k != "synthesis"} == before
    assert STAGE5_KEYS <= set(after)
    stored = after["synthesis"]
    assert stored == result.synthesis.to_json()
    assert (stored["for_execution"], stored["attempt"], stored["no_evidence"]) == (1, 1, False)
    assert [f["refs"] for f in stored["findings"]] == [["E1"], ["E2"]]
    assert stored["conflicts"][0]["refs"] == ["E1", "E2"]
    assert stored["gaps"] == ["Costs are not covered."]
    (run,) = await synth_runs(pg, h.job)
    assert run[:4] == (f"synth:{task}:x1:a1", "succeeded", task, None)
    keys = [r[0] for r in await fetch(pg, "SELECT idempotency_key FROM research_events "
                                          "WHERE job_id = %s AND agent_name = 'synthesizer' "
                                          "ORDER BY seq", h.job)]
    assert keys == [f"{h.job}:synth:{task}:x1:a1:started",
                    f"{h.job}:synth:{task}:x1:a1:finished"]
    assert len(provider.calls) == 1


async def test_stored_synthesis_is_reused_and_force_recomputes(pg: Any,
                                                              database: Database) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, reply([("Only one finding.", ["E2"])])])
    first = await synthesizer.run(sinp(h), deps=d)
    again = await synthesizer.run(sinp(h), deps=d)
    assert again.reused and again.synthesis == first.synthesis and len(provider.calls) == 1
    forced = await synthesizer.run(sinp(h), deps=d, force=True)
    stored = (await summary(pg, task))[1]["synthesis"]
    assert (forced.attempt, stored["attempt"]) == (2, 2) and len(provider.calls) == 2
    assert [f["statement"] for f in stored["findings"]] == ["Only one finding."]
    assert [r[:2] for r in await synth_runs(pg, h.job)] == [
        (f"synth:{task}:x1:a1", "succeeded"), (f"synth:{task}:x1:a2", "succeeded")]


async def test_failed_stage5_task_gets_a_no_evidence_synthesis_with_zero_calls(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database,
                         provider=ScriptedProvider([SearchUnavailableError("connection_refused")]))
    task = h.tasks["RQ-001"]
    status, before = await summary(pg, task)
    assert status == "failed"
    d, provider = synth_deps(database, [GOOD])
    result = await synthesizer.run(sinp(h), deps=d)
    assert provider.calls == [] and result.synthesis.no_evidence
    after = (await summary(pg, task))[1]
    assert {k: v for k, v in after.items() if k != "synthesis"} == before
    assert after["synthesis"]["refs"] == {} and after["synthesis"]["findings"] == []


async def test_unfinished_task_is_refused(pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)                                         # materialized, not researched
    d, provider = synth_deps(database, [GOOD])
    with pytest.raises(AgentError) as err:
        await synthesizer.run(sinp(h), deps=d)
    assert err.value.code == "task_not_finished"
    assert provider.calls == [] and await synth_runs(pg, h.job) == []


# ---------------------------------------------------------------- refs


async def test_fabricated_refs_never_reach_the_database(pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    d, provider = synth_deps(database, [reply([("Made up.", ["E99"])])])
    with pytest.raises(LLMOutputValidationError):
        await synthesizer.run(sinp(h), deps=d)
    assert len(provider.calls) == 3                               # 1 + max_retries corrections
    assert "synthesis" not in (await summary(pg, h.tasks["RQ-001"]))[1]
    (run,) = await synth_runs(pg, h.job)
    assert run[1] == "failed" and run[3]["code"].startswith("llm_")


async def test_unresolvable_ref_at_finish_fails_the_run_and_persists_nothing(
        pg: Any, database: Database) -> None:
    """Evidence vanishes between load and finish (a Stage 5 delete): the domain's ownership
    check on the database rejects the ref map."""
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD])
    real = d.llm.generate_structured

    async def delete_cited_candidate(*a: Any, **kw: Any) -> Any:
        await pg.execute("DELETE FROM evidence WHERE id = (SELECT id FROM evidence WHERE "
                         "task_id = %s ORDER BY relevance_score DESC NULLS LAST, "
                         "ranking_score DESC NULLS LAST, id LIMIT 1)", (task,))
        await pg.commit()
        return await real(*a, **kw)

    d.llm.generate_structured = delete_cited_candidate  # type: ignore[method-assign]
    with pytest.raises(RefError):
        await synthesizer.run(sinp(h), deps=d)
    assert "synthesis" not in (await summary(pg, task))[1]
    (run,) = await synth_runs(pg, h.job)
    assert run[1] == "failed" and run[3] == {"code": "unresolvable_ref", "reason": None,
                                             "retryable": False}


async def test_a_stored_synthesis_with_a_corrupt_ref_map_is_not_reused(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD])
    await synthesizer.run(sinp(h), deps=d)
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "'{synthesis,refs,E1}', to_jsonb(%s::text)) WHERE id = %s",
                     (str(uuid.uuid4()) + "x", task))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await synthesizer.run(sinp(h), deps=d)
    assert err.value.code == "stored_synthesis_invalid"         # present but corrupt: refused
    assert len(await synth_runs(pg, h.job)) == 1                 # never silently reopened


async def test_a_deleted_synthesis_on_an_uncited_task_is_regenerated(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, reply([("Recovered.", ["E1"])])])
    first = await synthesizer.run(sinp(h), deps=d)
    evidence = await fetch(pg, "SELECT id, passage_hash FROM evidence WHERE task_id = %s "
                               "ORDER BY id", task)
    stage5 = {k: v for k, v in (await summary(pg, task))[1].items() if k != "synthesis"}
    await pg.execute("UPDATE research_tasks SET result_summary = result_summary - 'synthesis' "
                     "WHERE id = %s", (task,))
    await pg.commit()
    recovered = await synthesizer.run(sinp(h), deps=d)             # no force
    assert (recovered.reused, recovered.attempt, len(provider.calls)) == (False, 2, 2)
    assert recovered.synthesis.refs == first.synthesis.refs        # the same evidence
    status, stored = await summary(pg, task)
    assert stored["synthesis"] == recovered.synthesis.to_json()
    assert stored["synthesis"]["prompt_version"] == "synthesizer.v3"
    assert {k: v for k, v in stored.items() if k != "synthesis"} == stage5
    assert status == "completed"
    assert await fetch(pg, "SELECT id, passage_hash FROM evidence WHERE task_id = %s "
                           "ORDER BY id", task) == evidence      # no refetch, unmodified
    runs = await synth_runs(pg, h.job)
    assert [(r[0], r[1]) for r in runs] == [(f"synth:{task}:x1:a1", "succeeded"),
                                            (f"synth:{task}:x1:a2", "succeeded")]
    again = await synthesizer.run(sinp(h), deps=d)
    assert again.reused and len(provider.calls) == 2
    # uncited: Stage 5 may still rerun this task (evidence_cited does not apply)
    await researcher.run(h.inp(rerun=True), deps=h.deps)


async def test_the_writer_runs_only_after_a_deleted_synthesis_is_regenerated(
        pg: Any, database: Database) -> None:
    from tests.integration.test_writer_db import SECTIONS, SUMMARY, World
    w = await World(database).build(pg, "wr")
    await pg.execute("UPDATE research_tasks SET result_summary = result_summary - 'synthesis' "
                     "WHERE id = %s", (w.t1,))
    await pg.commit()
    wd, wprov = w.writer_deps([SECTIONS, SUMMARY])
    from proofloom.agents import writer
    with pytest.raises(AgentError) as err:
        await writer.run(w.winp(), deps=wd)
    assert err.value.code == "synthesis_missing" and wprov.calls == []
    assert await fetch(pg, "SELECT id FROM agent_runs WHERE job_id = %s AND "
                           "agent_name = 'writer'", w.job) == []
    d, _ = synth_deps(database, [reply([("Modules reached record efficiency.", ["E1"])])])
    regenerated = await synthesizer.run(SynthesizerInput(owner_id=w.owner, job_id=w.job,
                                                         task_id=w.t1), deps=d)
    assert regenerated.attempt == 2
    result = await writer.run(w.winp(), deps=wd)
    assert result.version == 1 and len(wprov.calls) == 2


async def test_concurrent_recovery_of_a_deleted_synthesis_starts_one_attempt(
        pg: Any, database: Database) -> None:
    from proofloom.agents.errors import ExecutionBusyError
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, reply([("Recovered.", ["E1"])])])
    await synthesizer.run(sinp(h), deps=d)
    await pg.execute("UPDATE research_tasks SET result_summary = result_summary - 'synthesis' "
                     "WHERE id = %s", (task,))
    await pg.commit()
    gate = asyncio.Event()
    real = d.llm.generate_structured

    async def slow(*a: Any, **kw: Any) -> Any:
        await gate.wait()
        return await real(*a, **kw)

    d.llm.generate_structured = slow  # type: ignore[method-assign]
    first = asyncio.create_task(synthesizer.run(sinp(h), deps=d))
    for _ in range(200):
        if len(await synth_runs(pg, h.job)) == 2:
            break
        await asyncio.sleep(0.02)
    with pytest.raises(ExecutionBusyError):
        await synthesizer.run(sinp(h), deps=d)                     # no duplicate a3
    gate.set()
    recovered = await first
    assert recovered.attempt == 2 and len(provider.calls) == 2
    assert [r[0] for r in await synth_runs(pg, h.job)] == [f"synth:{task}:x1:a1",
                                                           f"synth:{task}:x1:a2"]
    after = await synthesizer.run(sinp(h), deps=d)                  # newer result not replaced
    assert after.reused and after.synthesis == recovered.synthesis


# ---------------------------------------------------------------- staleness and concurrency


async def test_stage5_rerun_removes_the_synthesis_and_the_next_one_is_for_x2(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD, GOOD])
    await synthesizer.run(sinp(h), deps=d)
    await researcher.run(h.inp(rerun=True), deps=h.deps)        # evidence not cited: allowed
    after_rerun = (await summary(pg, task))[1]
    assert after_rerun["execution"] == 2 and "synthesis" not in after_rerun
    second = await synthesizer.run(sinp(h), deps=d)
    assert second.synthesis.for_execution == 2 and second.attempt == 1
    stored = (await summary(pg, task))[1]["synthesis"]
    assert stored["for_execution"] == 2
    x2 = {r[0] for r in await fetch(pg, "SELECT id FROM evidence WHERE task_id = %s", task)}
    assert {uuid.UUID(v) for v in stored["refs"].values()} <= x2
    assert [r[0] for r in await synth_runs(pg, h.job)] == [f"synth:{task}:x1:a1",
                                                           f"synth:{task}:x2:a1"]


async def test_finish_waits_for_a_concurrent_stage5_begin_then_rejects_as_stale(
        pg: Any, database: Database, psycopg_url: str) -> None:
    """Stage 5 locks the task FOR UPDATE and starts execution 2 while the synthesizer is in
    its LLM call: the finish waits on the row lock, then sees the new execution → stale."""
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD])
    real = d.llm.generate_structured
    stage5 = await psycopg.AsyncConnection.connect(psycopg_url)
    try:
        async def stage5_begins(*a: Any, **kw: Any) -> Any:
            await stage5.execute("SELECT id FROM research_tasks WHERE id = %s FOR UPDATE",
                                 (task,))
            return await real(*a, **kw)

        d.llm.generate_structured = stage5_begins  # type: ignore[method-assign]
        running = asyncio.create_task(synthesizer.run(sinp(h), deps=d))
        await until_waiting(pg, running)
        await stage5.execute("UPDATE research_tasks SET status = 'running', result_summary = "
                             "'{\"execution\": 2, \"state\": \"running\", "
                             "\"searched\": false}' WHERE id = %s", (task,))
        await stage5.commit()
        with pytest.raises(AgentError) as err:
            await running
        assert err.value.code == "stale_synthesis"
    finally:
        await stage5.close()
    status, after = await summary(pg, task)
    assert status == "running" and after == {"execution": 2, "state": "running",
                                             "searched": False}   # nothing stale attached
    (run,) = await synth_runs(pg, h.job)
    assert run[1] == "failed" and run[3]["code"] == "stale_synthesis"


async def test_stage5_begin_waits_for_the_synthesis_commit_then_replaces_it(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthesizer's finish holds the task row; the real Stage 5 begin_execution (rerun)
    must wait, and after the commit it replaces result_summary: no lost update in either
    direction, and the old synthesis never survives on execution 2."""
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    gate, written = asyncio.Event(), asyncio.Event()
    real_set = SynthesisRepository.set_synthesis

    async def set_then_hold(self: SynthesisRepository, *a: Any, **kw: Any) -> None:
        await real_set(self, *a, **kw)
        written.set()
        await gate.wait()                                       # still inside the finish tx

    monkeypatch.setattr(SynthesisRepository, "set_synthesis", set_then_hold)
    d, _ = synth_deps(database, [GOOD])
    synth = asyncio.create_task(synthesizer.run(sinp(h), deps=d))
    await asyncio.wait_for(written.wait(), 10)
    rerun = asyncio.create_task(researcher.run(h.inp(rerun=True), deps=h.deps))
    await until_waiting(pg, rerun)
    assert "synthesis" not in (await summary(pg, task))[1]       # not committed yet
    gate.set()
    await synth
    out = await rerun
    assert out.execution == 2
    after = (await summary(pg, task))[1]
    assert after["execution"] == 2 and after["state"] == "finished"
    assert "synthesis" not in after                              # replaced by Stage 5
    assert [r[1] for r in await synth_runs(pg, h.job)] == ["succeeded"]


async def test_concurrent_synthesizers_one_runs_one_is_busy(pg: Any,
                                                           database: Database) -> None:
    h = await researched(pg, database)
    gate = asyncio.Event()
    d, provider = synth_deps(database, [GOOD])
    real = d.llm.generate_structured

    async def slow(*a: Any, **kw: Any) -> Any:
        await gate.wait()
        return await real(*a, **kw)

    d.llm.generate_structured = slow  # type: ignore[method-assign]
    first = asyncio.create_task(synthesizer.run(sinp(h), deps=d))
    for _ in range(200):
        if await synth_runs(pg, h.job):
            break
        await asyncio.sleep(0.02)
    from proofloom.agents.errors import ExecutionBusyError
    with pytest.raises(ExecutionBusyError):
        await synthesizer.run(sinp(h), deps=d)
    gate.set()
    await first
    assert len(provider.calls) == 1 and len(await synth_runs(pg, h.job)) == 1


# ---------------------------------------------------------------- rollback


async def test_a_failure_after_the_write_rolls_the_whole_finish_back(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    h = await researched(pg, database)
    task = h.tasks["RQ-001"]
    before = await summary(pg, task)
    real_set = SynthesisRepository.set_synthesis

    async def set_then_crash(self: SynthesisRepository, *a: Any, **kw: Any) -> None:
        await real_set(self, *a, **kw)
        raise RuntimeError("crash after the UPDATE, before COMMIT")

    monkeypatch.setattr(SynthesisRepository, "set_synthesis", set_then_crash)
    d, _ = synth_deps(database, [GOOD])
    with pytest.raises(RuntimeError):
        await synthesizer.run(sinp(h), deps=d)
    assert await summary(pg, task) == before                     # UPDATE rolled back
    (run,) = await synth_runs(pg, h.job)
    assert run[1] == "running"                    # finish rolled back too; lease will expire
    finished = await fetch(pg, "SELECT count(*) FROM research_events WHERE job_id = %s AND "
                               "event_type = 'agent.finished' AND agent_name = "
                               "'synthesizer'", h.job)
    assert finished == [(0,)]


# ---------------------------------------------------------------- privacy, evidence_cited


async def test_run_summaries_and_events_carry_no_text(pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    d, _ = synth_deps(database, [GOOD])
    await synthesizer.run(sinp(h), deps=d)
    runs = await synth_runs(pg, h.job)
    events = await fetch(pg, "SELECT payload FROM research_events WHERE job_id = %s AND "
                             "agent_name = 'synthesizer'", h.job)
    assert runs and events
    blob = json.dumps([[r[3], r[4], r[5]] for r in runs] + [e[0] for e in events]).lower()
    for text in PRIVATE:
        assert text not in blob


async def test_synthesis_creates_no_citation_so_evidence_cited_is_unaffected(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database)
    d, _ = synth_deps(database, [GOOD])
    await synthesizer.run(sinp(h), deps=d)
    assert await fetch(pg, "SELECT count(*) FROM claim_evidence WHERE job_id = %s",
                       h.job) == [(0,)]
    out = await researcher.run(h.inp(rerun=True), deps=h.deps)   # not refused: nothing cited
    assert out.execution == 2
