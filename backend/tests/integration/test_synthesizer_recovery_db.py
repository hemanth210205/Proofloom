"""Deleted-synthesis recovery against the real PostgreSQL ``_test`` database.

Real SQL end to end: Planner → materialize → Researcher (Stage 5) → Synthesizer
(``SqlSynthesizerStore`` + ``SqlAgentStore`` + ``SynthesizerDomain``) → Writer. A succeeded
Synthesizer run whose stored result is ABSENT (key missing or null) is reopened over the same
persisted evidence; a PRESENT but corrupt / inconsistent one is ``stored_synthesis_invalid``
until an explicit ``force``. Scripted LLM, search and fetcher: no Ollama, no network.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from proofloom.agents import researcher, synthesizer, writer
from proofloom.agents.errors import AgentError, ExecutionSupersededError
from proofloom.agents.synthesizer import SUPERSEDED_KEY, SynthesizerInput
from proofloom.database.session import Database
from proofloom.research.store import TaskNotRunnableError
from proofloom.search.errors import SearchUnavailableError
from tests.integration.test_researcher_db import fetch
from tests.integration.test_synthesizer_db import (
    GOOD,
    reply,
    researched,
    sinp,
    summary,
    synth_deps,
    synth_runs,
)
from tests.integration.test_writer_db import SECTIONS, SUMMARY, World
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

RECOVERED = reply([("Recovered finding.", ["E1"])])


async def evidence_rows(pg: Any, task: uuid.UUID) -> list[Any]:
    """Every persisted evidence column, for exact before/after comparison."""
    return [r[0] for r in await fetch(pg, "SELECT row_to_json(e)::text FROM evidence e "
                                          "WHERE task_id = %s ORDER BY id", task)]


async def run_row(pg: Any, key: str) -> Any:
    ((row,),) = await fetch(pg, "SELECT row_to_json(r)::text FROM agent_runs r "
                                "WHERE execution_key = %s", key)
    return row


async def jsonb(pg: Any, task: uuid.UUID, sql: str, *args: Any) -> None:
    await pg.execute(f"UPDATE research_tasks SET result_summary = {sql} "  # noqa: S608
                     "WHERE id = %s", (*args, task))
    await pg.commit()


# ---------------------------------------------------------------- 1-2, 4-7: absent result


@pytest.mark.parametrize("absent", ["missing_key", "null"])
async def test_an_absent_synthesis_is_regenerated_keeping_evidence_archive_and_a1(
        pg: Any, database: Database, absent: str) -> None:
    h = await researched(pg, database, tag=absent[:4])
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, RECOVERED])
    first = await synthesizer.run(sinp(h), deps=d)
    old = dict(first.synthesis.to_json(), prompt_version="synthesizer.v1")
    await jsonb(pg, task, "jsonb_set(result_summary, %s, %s::jsonb)", [SUPERSEDED_KEY],
                json.dumps([old]))                                   # an existing archive
    stage5 = {k: v for k, v in (await summary(pg, task))[1].items()
              if k not in ("synthesis", SUPERSEDED_KEY)}
    evidence, a1 = await evidence_rows(pg, task), await run_row(pg, f"synth:{task}:x1:a1")
    if absent == "missing_key":
        await jsonb(pg, task, "result_summary - 'synthesis'")
    else:
        await jsonb(pg, task, "jsonb_set(result_summary, '{synthesis}', 'null'::jsonb)")

    recovered = await synthesizer.run(sinp(h), deps=d)              # no force
    assert (recovered.reused, recovered.attempt, len(provider.calls)) == (False, 2, 2)
    assert recovered.synthesis.refs == first.synthesis.refs         # the same evidence
    _, after = await summary(pg, task)
    s = after["synthesis"]
    assert s == recovered.synthesis.to_json()
    assert (s["prompt_version"], s["attempt"], s["for_execution"]) == ("synthesizer.v3", 2, 1)
    assert after[SUPERSEDED_KEY] == [old]                           # preserved, no duplicate
    assert {k: v for k, v in after.items() if k not in ("synthesis", SUPERSEDED_KEY)} == stage5
    assert await evidence_rows(pg, task) == evidence                # byte-identical rows
    assert await run_row(pg, f"synth:{task}:x1:a1") == a1           # a1 untouched
    keys = [(r[0], r[1]) for r in await synth_runs(pg, h.job)]
    assert keys == [(f"synth:{task}:x1:a1", "succeeded"), (f"synth:{task}:x1:a2", "succeeded")]
    again = await synthesizer.run(sinp(h), deps=d)                   # v2 reused, no call
    assert again.reused and again.synthesis == recovered.synthesis and len(provider.calls) == 2


# ---------------------------------------------------------------- 3: cited evidence


async def test_a_cited_tasks_deleted_synthesis_is_regenerated_without_stage5(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg, "ci")
    wd, wprov = w.writer_deps([SECTIONS, SUMMARY, SECTIONS, SUMMARY])
    assert (await writer.run(w.winp(), deps=wd)).version == 1       # cites T1 evidence
    rev = "SELECT rv.version, rv.content::text, rv.markdown FROM report_revisions rv JOIN " \
          "reports r ON r.id = rv.report_id WHERE r.job_id = %s ORDER BY rv.version"
    (rev1,) = await fetch(pg, rev, w.job)
    evidence = await evidence_rows(pg, w.t1)
    await jsonb(pg, w.t1, "result_summary - 'synthesis'")
    with pytest.raises(AgentError) as err:                          # Writer: not before regen
        await writer.run(w.winp(), deps=wd)
    assert err.value.code == "synthesis_missing" and len(wprov.calls) == 2
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await researcher.run(w.h.inp("RQ-001", rerun=True), deps=w.h.deps)
    d, provider = synth_deps(database, [reply([("Modules reached record efficiency.", ["E1"])])])
    inp = SynthesizerInput(owner_id=w.owner, job_id=w.job, task_id=w.t1)
    recovered = await synthesizer.run(inp, deps=d)
    assert recovered.attempt == 2 and len(provider.calls) == 1
    assert recovered.synthesis.prompt_version == "synthesizer.v3"
    assert await evidence_rows(pg, w.t1) == evidence
    assert (await writer.run(w.winp(), deps=wd)).version == 2       # Writer consumes it
    rev1_again, _ = await fetch(pg, rev, w.job)
    assert rev1_again == rev1                                       # immutable revision 1


# ---------------------------------------------------------------- 8: no evidence


async def test_a_no_evidence_synthesis_recovers_without_an_llm_call(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database, tag="ne", provider=ScriptedProvider(
        [SearchUnavailableError("connection_refused")]))
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD])
    await synthesizer.run(sinp(h), deps=d)
    await jsonb(pg, task, "result_summary - 'synthesis'")
    recovered = await synthesizer.run(sinp(h), deps=d)
    assert recovered.attempt == 2 and provider.calls == [] and recovered.synthesis.no_evidence
    assert (await summary(pg, task))[1]["synthesis"]["no_evidence"] is True


# ---------------------------------------------------------------- 9-10: corrupt / inconsistent


@pytest.mark.parametrize("sql", [
    "jsonb_set(result_summary, '{synthesis}', '\"garbage\"'::jsonb)",
    "jsonb_set(result_summary, '{synthesis}', '[1, 2]'::jsonb)",
    "jsonb_set(result_summary, '{synthesis,format}', '\"bogus\"'::jsonb)",
    "jsonb_set(result_summary, '{synthesis,refs,E1}', '\"not-a-uuid\"'::jsonb)",
    "jsonb_set(result_summary, '{synthesis,for_execution}', '5'::jsonb)",
    "jsonb_set(result_summary, '{synthesis,attempt}', '3'::jsonb)",
])
async def test_a_corrupt_synthesis_is_a_stable_refusal_and_force_repairs_it(
        pg: Any, database: Database, sql: str) -> None:
    h = await researched(pg, database, tag="cr")
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, RECOVERED])
    await synthesizer.run(sinp(h), deps=d)
    await jsonb(pg, task, sql)
    corrupt = (await summary(pg, task))[1]
    for _ in range(2):                                              # stable, never reopened
        with pytest.raises(AgentError) as err:
            await synthesizer.run(sinp(h), deps=d)
        assert err.value.code == "stored_synthesis_invalid"
    assert len(provider.calls) == 1 and len(await synth_runs(pg, h.job)) == 1
    assert (await summary(pg, task))[1] == corrupt                  # left for inspection
    forced = await synthesizer.run(sinp(h), deps=d, force=True)      # explicit repair
    assert forced.attempt == 2 and len(provider.calls) == 2
    assert (await summary(pg, task))[1]["synthesis"] == forced.synthesis.to_json()


# ---------------------------------------------------------------- 11: distinct errors


async def test_missing_task_and_execution_keep_their_distinct_codes(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database, tag="mt")
    other = await researched(pg, database, tag="mo")
    task = h.tasks["RQ-001"]
    d, provider = synth_deps(database, [GOOD, GOOD])
    await synthesizer.run(sinp(h), deps=d)
    await jsonb(pg, task, "result_summary - 'synthesis'")
    for inp, code in [(sinp(h, task_id=uuid.uuid4()), "task_not_found"),
                      (sinp(h, owner_id=other.owner), "task_not_found"),
                      (sinp(h, job_id=other.job), "foreign_task")]:
        with pytest.raises(AgentError) as err:
            await synthesizer.run(inp, deps=d)
        assert err.value.code == code
    await pg.execute("UPDATE research_tasks SET status = 'running', result_summary = "
                     "'{\"execution\": 2, \"state\": \"running\"}' WHERE id = %s", (task,))
    await pg.commit()
    with pytest.raises(AgentError) as err:                          # Stage 5 moved on
        await synthesizer.run(sinp(h), deps=d)
    assert err.value.code == "task_not_finished"
    assert len(provider.calls) == 1 and len(await synth_runs(pg, h.job)) == 1


async def test_after_a_stage5_rerun_the_next_synthesis_is_a_new_execution_not_a_recovery(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database, tag="nx")
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD, GOOD])
    await synthesizer.run(sinp(h), deps=d)
    await researcher.run(h.inp(rerun=True), deps=h.deps)            # uncited: allowed
    second = await synthesizer.run(sinp(h), deps=d)
    assert (second.attempt, second.synthesis.for_execution) == (1, 2)
    assert [r[0] for r in await synth_runs(pg, h.job)] == [f"synth:{task}:x1:a1",
                                                           f"synth:{task}:x2:a1"]


# ---------------------------------------------------------------- finish-time checks


async def test_a_stage5_begin_during_recovery_makes_the_finish_stale(
        pg: Any, database: Database) -> None:
    h = await researched(pg, database, tag="fs")
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD, RECOVERED])
    await synthesizer.run(sinp(h), deps=d)
    await jsonb(pg, task, "result_summary - 'synthesis'")
    real = d.llm.generate_structured

    async def stage5_moves_on(*a: Any, **kw: Any) -> Any:
        await pg.execute("UPDATE research_tasks SET status = 'running', result_summary = "
                         "'{\"execution\": 2, \"state\": \"running\"}' WHERE id = %s", (task,))
        await pg.commit()
        return await real(*a, **kw)

    d.llm.generate_structured = stage5_moves_on  # type: ignore[method-assign]
    with pytest.raises(AgentError) as err:
        await synthesizer.run(sinp(h), deps=d)
    assert err.value.code == "stale_synthesis"
    status, after = await summary(pg, task)
    assert (status, after) == ("running", {"execution": 2, "state": "running"})  # nothing written
    runs = await synth_runs(pg, h.job)
    assert [(r[0], r[1]) for r in runs] == [(f"synth:{task}:x1:a1", "succeeded"),
                                            (f"synth:{task}:x1:a2", "failed")]


async def test_a_lost_lease_during_recovery_writes_nothing(pg: Any, database: Database) -> None:
    h = await researched(pg, database, tag="fl")
    task = h.tasks["RQ-001"]
    d, _ = synth_deps(database, [GOOD, RECOVERED])
    await synthesizer.run(sinp(h), deps=d)
    await jsonb(pg, task, "result_summary - 'synthesis'")
    real = d.llm.generate_structured

    async def taken_over(*a: Any, **kw: Any) -> Any:
        await pg.execute("UPDATE agent_runs SET lease_token = gen_random_uuid() "
                         "WHERE execution_key = %s", (f"synth:{task}:x1:a2",))
        await pg.commit()
        return await real(*a, **kw)

    d.llm.generate_structured = taken_over  # type: ignore[method-assign]
    with pytest.raises(ExecutionSupersededError):
        await synthesizer.run(sinp(h), deps=d)
    assert "synthesis" not in (await summary(pg, task))[1]          # nothing attached
    ((status,),) = await fetch(pg, "SELECT status::text FROM agent_runs WHERE "
                                   "execution_key = %s", f"synth:{task}:x1:a2")
    assert status == "running"                                      # left to its new owner
