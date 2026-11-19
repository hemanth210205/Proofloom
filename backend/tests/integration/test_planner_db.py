"""Planner persistence and materialization against the real PostgreSQL ``_test`` database
(plan v6 §4, §8).

Runs the real ``SqlAgentStore`` + ``PlannerDomain`` + ``PlanRepository`` SQL and
``materialize_plan`` transactions. The LLM is the real ``LLMService`` over a SCRIPTED provider
(tests/unit/agents_fakes): no Ollama, no network. Seeding/inspection uses a separate psycopg
connection (``pg``).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import psycopg
import pytest

from proofloom.agents import planner
from proofloom.agents.errors import AgentError, ExecutionBusyError, PlanLockedError
from proofloom.agents.planner import (
    PlanLimits,
    PlannerDeps,
    PlannerDomain,
    PlannerInput,
    materialize_plan,
)
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.core.config import AgentSettings, Settings
from proofloom.database.repositories.plans import PlanRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMUnavailableError
from tests.integration.agent_seed import seed_job, sha
from tests.unit.agents_fakes import llm_service, llm_settings

pytestmark = pytest.mark.integration

LEASE = 60.0


def draft(*questions: tuple[str, list[str]]) -> str:
    return json.dumps({"questions": [{"question": q, "queries": qs} for q, qs in questions]})


PLAN_A = draft(("What are urban heat islands?", ["urban heat island definition"]),
               ("How do heat islands affect mortality?", ["heat island mortality"]),
               ("Which interventions reduce urban heat?", []))
PLAN_B = draft(("What is solar reflectance?", ["solar reflectance index"]),
               ("Do cool roofs lower indoor temperatures?", []))


def settings() -> Settings:
    return Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                    agents=AgentSettings())


def store_for(db: Database) -> SqlAgentStore:
    return SqlAgentStore(db.session_factory,
                         {"planner": PlannerDomain(PlanLimits.from_settings(settings()))})


def planner_deps(db: Database, replies: list[Any]) -> tuple[PlannerDeps, Any]:
    service, provider = llm_service(replies)
    return PlannerDeps(service, AgentRunRecorder(store_for(db), lease_seconds=LEASE),
                       settings()), provider


async def empty_job(pg: psycopg.AsyncConnection[Any], tag: str = "p") -> uuid.UUID:
    """A job with NO tasks (seed_job's default task is removed)."""
    world = await seed_job(pg, tag)
    await pg.execute("DELETE FROM research_tasks WHERE id = %s", (world.task,))
    await pg.commit()
    return world.job


async def fetch(pg: psycopg.AsyncConnection[Any], sql: str, *args: Any) -> list[tuple[Any, ...]]:
    await pg.commit()                                 # a fresh snapshot for every inspection
    rows = list(await (await pg.execute(sql, args)).fetchall())
    await pg.commit()
    return rows


async def job_plan(pg: psycopg.AsyncConnection[Any], job: uuid.UUID) -> tuple[Any, int]:
    (row,) = await fetch(pg, "SELECT plan, plan_attempts FROM research_jobs WHERE id = %s", job)
    return row[0], row[1]


async def tasks(pg: psycopg.AsyncConnection[Any], job: uuid.UUID) -> list[tuple[Any, ...]]:
    return await fetch(pg, "SELECT id, question_key, question, iteration, status::text "
                           "FROM research_tasks WHERE job_id = %s ORDER BY question_key", job)


async def runs(pg: psycopg.AsyncConnection[Any], job: uuid.UUID) -> list[tuple[Any, ...]]:
    return await fetch(pg, "SELECT execution_key, status::text, error FROM agent_runs "
                           "WHERE job_id = %s ORDER BY execution_key", job)


async def add_link(pg: psycopg.AsyncConnection[Any], job: uuid.UUID, task: uuid.UUID) -> None:
    await pg.execute("INSERT INTO task_sources (job_id, task_id, url, url_hash) "
                     "VALUES (%s, %s, 'https://example.test/a', %s)", (job, task, sha("a")))
    await pg.commit()


def inp(job: uuid.UUID) -> PlannerInput:
    return PlannerInput(job_id=job, topic="Urban heat islands and public health")


# ---------------------------------------------------------------- plan persistence and reuse


async def test_plan_and_attempt_are_persisted_in_the_finish_transaction(
        pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    d, provider = planner_deps(database, [PLAN_A])
    result = await planner.run(inp(job), deps=d)
    plan, attempts = await job_plan(pg, job)
    assert attempts == 1 and plan == result.plan.to_json() and plan["attempt"] == 1
    assert [q["key"] for q in plan["questions"]] == ["RQ-001", "RQ-002", "RQ-003"]
    assert await runs(pg, job) == [("planner:a1", "succeeded", None)]
    keys = [r[0] for r in await fetch(pg, "SELECT idempotency_key FROM research_events "
                                          "WHERE job_id = %s ORDER BY seq", job)]
    assert keys == [f"{job}:planner:a1:started", f"{job}:planner:a1:finished"]
    assert len(provider.calls) == 1


async def test_stored_plan_is_reused_without_an_llm_call_and_force_replans(
        pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    d, provider = planner_deps(database, [PLAN_A, PLAN_B])
    first = await planner.run(inp(job), deps=d)
    again = await planner.run(inp(job), deps=d)
    assert again.reused and again.attempt == 1 and again.plan == first.plan
    assert len(provider.calls) == 1 and len(await runs(pg, job)) == 1
    forced = await planner.run(inp(job), deps=d, force=True)
    plan, attempts = await job_plan(pg, job)
    assert (forced.attempt, attempts, plan["attempt"]) == (2, 2, 2)
    assert [q["question"] for q in plan["questions"]] == ["What is solar reflectance?",
                                                          "Do cool roofs lower indoor "
                                                          "temperatures?"]
    assert [r[:2] for r in await runs(pg, job)] == [("planner:a1", "succeeded"),
                                                    ("planner:a2", "succeeded")]


# ---------------------------------------------------------------- materialize_plan


async def test_materialize_creates_one_pending_task_per_question(pg: Any,
                                                                 database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A])
    plan = (await planner.run(inp(job), deps=d)).plan
    made = await materialize_plan(database.session_factory, job)
    rows = await tasks(pg, job)
    assert [(r[1], r[2], r[3], r[4]) for r in rows] == [
        (q.key, q.question, 0, "pending") for q in plan.questions]
    assert [(t.key, t.task_id, t.question) for t in made] == [(r[1], r[0], r[2]) for r in rows]


async def test_repeated_materialization_is_idempotent(pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A])
    await planner.run(inp(job), deps=d)
    first = await materialize_plan(database.session_factory, job)
    stamps = await fetch(pg, "SELECT id, created_at, updated_at FROM research_tasks "
                             "WHERE job_id = %s ORDER BY id", job)
    second = await materialize_plan(database.session_factory, job)
    assert first == second
    assert await fetch(pg, "SELECT id, created_at, updated_at FROM research_tasks "
                           "WHERE job_id = %s ORDER BY id", job) == stamps


async def test_untouched_tasks_of_an_older_plan_are_replaced(pg: Any,
                                                             database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A, PLAN_B])
    await planner.run(inp(job), deps=d)
    old = {t.task_id for t in await materialize_plan(database.session_factory, job)}
    await planner.run(inp(job), deps=d, force=True)
    new = await materialize_plan(database.session_factory, job)
    rows = await tasks(pg, job)
    assert [(r[1], r[2]) for r in rows] == [("RQ-001", "What is solar reflectance?"),
                                            ("RQ-002", "Do cool roofs lower indoor "
                                                       "temperatures?")]
    assert {r[0] for r in rows} == {t.task_id for t in new} and not old & {r[0] for r in rows}


@pytest.mark.parametrize("lock", ["status", "link"])
async def test_replanning_and_rematerializing_are_refused_once_research_started(
        pg: Any, database: Database, lock: str) -> None:
    job = await empty_job(pg)
    d, provider = planner_deps(database, [PLAN_A, PLAN_B])
    await planner.run(inp(job), deps=d)
    made = await materialize_plan(database.session_factory, job)
    if lock == "status":
        await pg.execute("UPDATE research_tasks SET status = 'running' WHERE id = %s",
                         (made[0].task_id,))
        await pg.commit()
    else:
        await add_link(pg, job, made[1].task_id)
    before = (await job_plan(pg, job), await tasks(pg, job), await runs(pg, job))
    with pytest.raises(PlanLockedError):
        await planner.run(inp(job), deps=d, force=True)
    # refused in the START transaction: no LLM call, no new run, plan/attempts/tasks unchanged
    assert len(provider.calls) == 1
    assert (await job_plan(pg, job), await tasks(pg, job), await runs(pg, job)) == before
    # a different stored plan cannot replace started tasks either
    await pg.execute("UPDATE research_jobs SET plan = jsonb_set(plan, "
                     "'{questions,0,question}', '\"A replaced question?\"') WHERE id = %s",
                     (job,))
    await pg.commit()
    with pytest.raises(PlanLockedError):
        await materialize_plan(database.session_factory, job)
    assert await tasks(pg, job) == before[1]


async def test_lock_rechecked_at_finish_fails_the_run_and_keeps_the_old_plan(
        pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A])
    await planner.run(inp(job), deps=d)
    made = await materialize_plan(database.session_factory, job)
    old_plan, _ = await job_plan(pg, job)
    d2, provider = planner_deps(database, [PLAN_B])
    real = d2.llm.generate_structured

    async def generate(*args: Any, **kw: Any) -> Any:      # research starts during the LLM call
        await pg.execute("UPDATE research_tasks SET status = 'running' WHERE id = %s",
                         (made[0].task_id,))
        await pg.commit()
        return await real(*args, **kw)

    d2.llm.generate_structured = generate  # type: ignore[method-assign]
    with pytest.raises(PlanLockedError):
        await planner.run(inp(job), deps=d2, force=True)
    plan, attempts = await job_plan(pg, job)
    assert plan == old_plan and attempts == 2 and len(provider.calls) == 1
    (a1, a2) = await runs(pg, job)
    assert a2[:2] == ("planner:a2", "failed")
    assert a2[2] == {"code": "plan_locked", "reason": None, "retryable": False}
    events = await fetch(pg, "SELECT idempotency_key, event_type FROM research_events "
                             "WHERE job_id = %s ORDER BY seq", job)
    assert events[-1] == (f"{job}:planner:a2:finished", "agent.failed")


# ---------------------------------------------------------------- concurrency


async def test_concurrent_materializations_create_the_tasks_once(pg: Any,
                                                                 database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A])
    await planner.run(inp(job), deps=d)
    results = await asyncio.gather(*[materialize_plan(database.session_factory, job)
                                     for _ in range(4)])
    assert all(r == results[0] for r in results)
    assert len(await tasks(pg, job)) == 3


async def test_materialize_waits_for_a_starting_research_execution_then_refuses(
        pg: Any, database: Database, psycopg_url: str) -> None:
    """Stage 5 holds a task FOR UPDATE and inserts a link; a concurrent re-materialization
    (different plan) must wait on the task row lock, then see the link → PlanLockedError."""
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A, PLAN_B])
    await planner.run(inp(job), deps=d)
    made = await materialize_plan(database.session_factory, job)
    await planner.run(inp(job), deps=d, force=True)           # tasks untouched: allowed
    async with await psycopg.AsyncConnection.connect(psycopg_url) as stage5:
        await stage5.execute("SELECT id FROM research_tasks WHERE id = %s FOR UPDATE",
                             (made[0].task_id,))
        pending = asyncio.create_task(materialize_plan(database.session_factory, job))
        for _ in range(100):                                   # until it waits on our lock
            await asyncio.sleep(0.05)
            (waiting,) = (await fetch(pg, "SELECT count(*) FROM pg_stat_activity WHERE "
                                          "wait_event_type = 'Lock' AND datname = "
                                          "current_database()"))[0]
            if waiting:
                break
        assert waiting == 1 and not pending.done()
        await stage5.execute("INSERT INTO task_sources (job_id, task_id, url, url_hash) "
                             "VALUES (%s, %s, 'https://example.test/a', %s)",
                             (job, made[0].task_id, sha("a")))
        await stage5.commit()
    with pytest.raises(PlanLockedError):
        await pending
    assert {r[0] for r in await tasks(pg, job)} == {t.task_id for t in made}


async def test_concurrent_replans_are_serialised_one_runs_one_is_busy(
        pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A])
    await planner.run(inp(job), deps=d)
    gate = asyncio.Event()
    d2, provider = planner_deps(database, [PLAN_B])
    real = d2.llm.generate_structured

    async def slow(*args: Any, **kw: Any) -> Any:
        await gate.wait()
        return await real(*args, **kw)

    d2.llm.generate_structured = slow  # type: ignore[method-assign]
    first = asyncio.create_task(planner.run(inp(job), deps=d2, force=True))
    for _ in range(250):                       # until the first run's attempt 2 is recorded
        if len(await runs(pg, job)) == 2:
            break
        await asyncio.sleep(0.02)
    assert len(await runs(pg, job)) == 2 and not first.done()
    with pytest.raises(ExecutionBusyError):
        await planner.run(inp(job), deps=d2, force=True)
    gate.set()
    result = await first
    assert result.attempt == 2 and len(provider.calls) == 1
    assert (await job_plan(pg, job))[1] == 2


# ---------------------------------------------------------------- ownership and rollback


async def test_tasks_belong_to_their_job_only(pg: Any, database: Database) -> None:
    job_a, job_b = await empty_job(pg, "a"), await empty_job(pg, "b")
    da, _ = planner_deps(database, [PLAN_A])
    db_, _ = planner_deps(database, [PLAN_B])
    await planner.run(inp(job_a), deps=da)
    await planner.run(inp(job_b), deps=db_)
    made_a = await materialize_plan(database.session_factory, job_a)
    made_b = await materialize_plan(database.session_factory, job_b)
    assert len(await tasks(pg, job_a)) == 3 and len(await tasks(pg, job_b)) == 2
    assert not {t.task_id for t in made_a} & {t.task_id for t in made_b}
    # job B's started research does not lock job A
    await pg.execute("UPDATE research_tasks SET status = 'running' WHERE job_id = %s", (job_b,))
    await pg.commit()
    da2, _ = planner_deps(database, [PLAN_B])
    await planner.run(inp(job_a), deps=da2, force=True)
    assert len(await materialize_plan(database.session_factory, job_a)) == 2
    assert len(await tasks(pg, job_b)) == 2
    with pytest.raises(AgentError) as err:
        await materialize_plan(database.session_factory, uuid.uuid4())
    assert err.value.code == "parent_not_found"
    with pytest.raises(AgentError) as err:
        await planner.run(inp(uuid.uuid4()), deps=da2)
    assert err.value.code == "parent_not_found"


async def test_materialize_failure_rolls_back_the_task_replacement(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    job = await empty_job(pg)
    d, _ = planner_deps(database, [PLAN_A, PLAN_B])
    await planner.run(inp(job), deps=d)
    await materialize_plan(database.session_factory, job)
    await planner.run(inp(job), deps=d, force=True)
    before = await tasks(pg, job)

    async def broken(self: PlanRepository, job_id: uuid.UUID, rows: Any) -> Any:
        raise RuntimeError("injected after delete_tasks")

    monkeypatch.setattr(PlanRepository, "insert_tasks", broken)
    with pytest.raises(RuntimeError):
        await materialize_plan(database.session_factory, job)
    assert await tasks(pg, job) == before                   # the DELETE was rolled back


async def test_materialize_without_a_plan(pg: Any, database: Database) -> None:
    job = await empty_job(pg)
    with pytest.raises(AgentError) as err:
        await materialize_plan(database.session_factory, job)
    assert err.value.code == "plan_missing"
    assert await tasks(pg, job) == []


# ---------------------------------------------------------------- recorder error recording


async def test_recorder_error_shapes_on_postgresql(pg: Any, database: Database) -> None:
    """LLM errors → error_summary; AgentError → its code; other exceptions → internal_error
    with the class name only. Each failed run is persisted with agent.failed."""
    job = await empty_job(pg)
    d, _ = planner_deps(database, [LLMUnavailableError("refused: secret-host")])
    with pytest.raises(LLMUnavailableError):
        await planner.run(inp(job), deps=d)
    dup = draft(("What is X?", []), ("WHAT IS X?", []))
    d2, _ = planner_deps(database, [dup])
    with pytest.raises(AgentError):
        await planner.run(inp(job), deps=d2)
    rec = AgentRunRecorder(store_for(database), lease_seconds=LEASE)

    async def boom(ctx: Any) -> dict[str, Any]:
        raise ValueError("secret detail")

    with pytest.raises(ValueError):
        await rec.run(job_id=job, agent="planner", scope="planner", body=boom)
    rows = await runs(pg, job)
    assert [r[:2] for r in rows] == [("planner:a1", "failed"), ("planner:a2", "failed"),
                                     ("planner:a3", "failed")]
    assert rows[0][2]["code"] == "llm_unavailable" and rows[0][2]["retryable"] is True
    assert rows[1][2] == {"code": "plan_too_small", "reason": None, "retryable": False}
    assert rows[2][2] == {"code": "internal_error", "reason": "ValueError", "retryable": False}
    assert "secret" not in json.dumps([r[2] for r in rows])
    failed = await fetch(pg, "SELECT count(*) FROM research_events WHERE job_id = %s "
                             "AND event_type = 'agent.failed'", job)
    assert failed == [(3,)]
    assert (await job_plan(pg, job)) == (None, 3)
