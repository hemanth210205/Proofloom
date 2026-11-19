"""SqlAgentStore leases against the real PostgreSQL ``_test`` database (plan v6 §4, §10).

Proves what only the database can: ``clock_timestamp()`` expiry (also inside long
transactions), the parent-row lock serialising concurrent starts, takeover, the guarded
renew/finish writing nothing after expiry, UNIQUE(job_id, execution_key), the lease-pair
CHECK, and that FOR NO KEY UPDATE on the job does not block FK checks (FOR KEY SHARE) of
concurrent inserts. No LLM, no network.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import psycopg
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from proofloom.agents.errors import ExecutionBusyError, ExecutionSupersededError
from proofloom.agents.sql_store import PARENT_JOB, READ_COMMITTED, SqlAgentStore
from proofloom.agents.sql_support import LEASE_RENEW_SQL
from proofloom.agents.store import Execution, RunOutcome, StoredOutcome
from proofloom.database.session import Database
from tests.integration.agent_seed import seed_job

pytestmark = pytest.mark.integration

OUT = RunOutcome(duration_ms=1, output_summary={"n": 1})


class PlainDomain:
    parent = PARENT_JOB
    isolation = READ_COMMITTED

    async def on_start(self, session: Any, execution: Any) -> None:
        return None

    async def load(self, session: Any, **kw: Any) -> dict[str, Any]:
        return {"stored": True}

    async def apply(self, session: Any, execution: Any, result: Any) -> None:
        return None


def store_for(db: Database) -> SqlAgentStore:
    return SqlAgentStore(db.session_factory, {"planner": PlainDomain()})


async def start(store: SqlAgentStore, job: uuid.UUID, lease: float = 30.0) -> Any:
    return await store.start(job_id=job, agent="planner", scope="planner",
                             lease_token=uuid.uuid4(), lease_seconds=lease, input_summary={})


async def run_row(pg: psycopg.AsyncConnection[Any], job: uuid.UUID) -> list[tuple[Any, ...]]:
    await pg.commit()
    cur = await pg.execute("SELECT execution_key, status, lease_token IS NULL, "
                           "input_summary FROM agent_runs WHERE job_id = %s "
                           "ORDER BY execution_key", (job,))
    return list(await cur.fetchall())


async def event_keys(pg: psycopg.AsyncConnection[Any], job: uuid.UUID) -> list[str]:
    await pg.commit()
    cur = await pg.execute("SELECT idempotency_key FROM research_events WHERE job_id = %s "
                           "ORDER BY seq", (job,))
    return [r[0] for r in await cur.fetchall()]


async def test_concurrent_starts_one_lease_one_busy(pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    results = await asyncio.gather(*(start(store, world.job) for _ in range(4)),
                                   return_exceptions=True)
    executions = [r for r in results if isinstance(r, Execution)]
    busy = [r for r in results if isinstance(r, ExecutionBusyError)]
    assert len(executions) == 1 and len(busy) == 3
    assert all(b.lease_expires_at is not None for b in busy)
    assert await event_keys(pg, world.job) == [f"{world.job}:planner:a1:started"]


async def test_renew_and_finish_after_expiry_are_superseded_and_write_nothing(
        pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    ex = await start(store, world.job, lease=0.3)
    await asyncio.sleep(0.6)
    with pytest.raises(ExecutionSupersededError):
        await store.renew(ex, lease_seconds=30)
    with pytest.raises(ExecutionSupersededError):
        await store.complete(ex, OUT, {})
    with pytest.raises(ExecutionSupersededError):
        await store.fail(ex, RunOutcome(duration_ms=1, error={"code": "x"}))
    (row,) = await run_row(pg, world.job)
    assert row[:3] == ("planner:a1", "running", False)
    assert await event_keys(pg, world.job) == [f"{world.job}:planner:a1:started"]


async def test_takeover_then_old_owner_is_superseded(pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    a = await start(store, world.job, lease=0.3)
    await asyncio.sleep(0.6)
    b = await start(store, world.job)
    assert isinstance(b, Execution) and b.resumed and b.run_id == a.run_id
    with pytest.raises(ExecutionSupersededError):
        await store.complete(a, OUT, {})
    await store.complete(b, OUT, {})
    stored = await start(store, world.job)
    assert isinstance(stored, StoredOutcome) and stored.attempt == 1
    (row,) = await run_row(pg, world.job)
    assert row[:3] == ("planner:a1", "succeeded", True) and row[3]["takeovers"] == 1
    assert await event_keys(pg, world.job) == [
        f"{world.job}:planner:a1:started", f"{world.job}:planner:a1:takeover:1",
        f"{world.job}:planner:a1:finished"]


async def test_finish_vs_start_race_is_serialised_by_the_parent_lock(
        pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    for _ in range(10):
        await pg.execute("DELETE FROM agent_runs WHERE job_id = %s", (world.job,))
        await pg.execute("DELETE FROM research_events WHERE job_id = %s", (world.job,))
        await pg.commit()
        a = await start(store, world.job, lease=30)
        done, other = await asyncio.gather(store.complete(a, OUT, {}), start(store, world.job),
                                           return_exceptions=True)
        assert done is None                                   # A's finish always lands
        # the start ran either before (lease live → busy) or after (stored result)
        assert isinstance(other, StoredOutcome | ExecutionBusyError)
        (row,) = await run_row(pg, world.job)
        assert row[:3] == ("planner:a1", "succeeded", True)


async def test_finish_vs_takeover_after_expiry(pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    a = await start(store, world.job, lease=0.3)
    await asyncio.sleep(0.6)
    done, b = await asyncio.gather(store.complete(a, OUT, {}), start(store, world.job),
                                   return_exceptions=True)
    # expired: A can never finish, whatever the order; B takes over the same attempt
    assert isinstance(done, ExecutionSupersededError)
    assert isinstance(b, Execution) and b.resumed and b.attempt == 1


async def test_clock_timestamp_expiry_inside_a_long_transaction(
        pg: Any, database: Database) -> None:
    """A transaction that began BEFORE expiry still cannot renew AFTER it: the guard uses
    clock_timestamp() (statement wall time), not now() (transaction start)."""
    world = await seed_job(pg)
    store = store_for(database)
    ex = await start(store, world.job, lease=0.5)
    async with database.session_factory() as s, s.begin():
        first = (await s.execute(sa.text("SELECT now(), clock_timestamp()"))).one()
        await s.execute(sa.text("SELECT pg_sleep(0.8)"))
        second = (await s.execute(sa.text("SELECT now(), clock_timestamp()"))).one()
        assert first[0] == second[0] and second[1] > first[1]
        renewed = (await s.execute(LEASE_RENEW_SQL, {"run_id": ex.run_id, "secs": 30.0,
                                                     "lease_token": ex.lease_token})).first()
        assert renewed is None


async def test_execution_key_unique_and_lease_pair_check(pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    store = store_for(database)
    ex = await start(store, world.job)
    async with database.session_factory() as s:
        with pytest.raises(IntegrityError):
            async with s.begin():
                await s.execute(sa.text(
                    "INSERT INTO agent_runs (job_id, agent_name, node_name, execution_key) "
                    "VALUES (:j, 'planner', 'planner', 'planner:a1')"), {"j": world.job})
        with pytest.raises(IntegrityError):
            async with s.begin():
                await s.execute(sa.text("UPDATE agent_runs SET lease_expires_at = NULL "
                                        "WHERE id = :i"), {"i": ex.run_id})


async def test_job_lock_does_not_block_fk_checks_of_concurrent_inserts(
        pg: Any, database: Database, psycopg_url: str) -> None:
    """FOR NO KEY UPDATE (agent parent lock) vs FOR KEY SHARE (FK check of an insert into
    research_events / evidence / task_sources): compatible, so no wait and no deadlock."""
    world = await seed_job(pg)
    async with database.session_factory() as s, s.begin():
        await s.execute(sa.text("SELECT id FROM research_jobs WHERE id = :j "
                                "FOR NO KEY UPDATE"), {"j": world.job})
        async with await psycopg.AsyncConnection.connect(psycopg_url) as other:
            await other.execute("SET lock_timeout = '2s'")
            await other.execute(
                "INSERT INTO research_events (job_id, event_type, idempotency_key) "
                "VALUES (%s, 'x', 'concurrent')", (world.job,))
            await other.commit()
