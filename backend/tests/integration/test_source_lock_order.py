"""Source lock order against the real PostgreSQL ``_test`` database (plan v6 §3.2, §10).

Two connections run concurrently in a loop with a barrier so each holds its first source lock
before requesting the next:

* A: Stage 5 style, one single-row upsert per source in ascending url_hash order (the order
  ``SqlAcquisitionStore.finish_execution`` uses), given the input order [z, x, y];
* B: the Writer's steps 3-4 (evidence FOR KEY SHARE, then sources FOR SHARE ORDER BY url_hash
  COLLATE "C"), over evidence citing {y, z, w}, given in input order [w, z, y];
* also A vs another upserter and the Writer vs ``purge_text``.

Expected: no 40P01 (deadlock); every transaction completes. A control case shows that the
UNORDERED upsert order does deadlock, so the test can detect a regression.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from sqlalchemy.exc import DBAPIError

from proofloom.agents.sql_support import sqlstate_of
from proofloom.database.models.enums import SourceType
from proofloom.database.repositories.reports import ReportRepository
from proofloom.database.repositories.sources import SourceRepository
from proofloom.database.session import Database
from proofloom.research.types import SourceRow
from tests.integration.agent_seed import (
    add_evidence,
    add_source,
    hexes,
    seed_job,
)

pytestmark = pytest.mark.integration

ITERATIONS = 20
HOLD = 0.15


def row(url_hash: str, title: str) -> SourceRow:
    return SourceRow(url=f"https://x.example/{url_hash[:8]}",
                     normalized_url=f"https://x.example/{url_hash[:8]}", url_hash=url_hash,
                     title=title, domain="x.example", publication_date=None,
                     retrieved_at=datetime.now(UTC), content_hash="0" * 64,
                     source_type=SourceType.OTHER, source_quality_metadata={},
                     content_text="body", fetch_metadata={})


async def upserter(db: Database, hashes: list[str], held: asyncio.Event, go: asyncio.Event,
                   *, ordered: bool = True) -> None:
    async with db.session_factory() as s, s.begin():
        repo = SourceRepository(s)
        todo = sorted(hashes) if ordered else list(hashes)
        await repo.upsert(row(todo[0], "A"))
        held.set()
        await go.wait()
        for h in todo[1:]:
            await repo.upsert(row(h, "A"))


async def writer_locks(db: Database, evidence: list[uuid.UUID], held: asyncio.Event,
                       go: asyncio.Event) -> None:
    async with db.session_factory() as s, s.begin():
        await s.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        repo = ReportRepository(s)
        locked = await repo.lock_cited_evidence(sorted(evidence))
        held.set()
        await go.wait()
        await repo.lock_sources(sorted({src for _, src in locked}))


async def release(held: list[asyncio.Event], go: asyncio.Event, *,
                  any_of: bool = False) -> None:
    """Barrier: once every runner (or, with ``any_of``, the first one) holds its first lock,
    let them all continue. ``any_of`` is for runners competing for the SAME first row: only
    the winner can signal, the other is blocked behind it."""
    waits = [asyncio.ensure_future(e.wait()) for e in held]
    try:
        _, pending = await asyncio.wait(
            waits, timeout=10,
            return_when=asyncio.FIRST_COMPLETED if any_of else asyncio.ALL_COMPLETED)
        assert len(pending) < len(waits) if any_of else not pending, "barrier timeout"
    finally:
        for w in waits:
            w.cancel()
    await asyncio.sleep(HOLD)
    go.set()


async def purge_after(db: Database, held: asyncio.Event, go: asyncio.Event) -> None:
    await held.wait()
    async with db.session_factory() as s, s.begin():
        go.set()
        await SourceRepository(s).purge_text(older_than=datetime.now(UTC) - timedelta(days=1),
                                             dry_run=False)


async def _setup(pg: Any) -> tuple[Any, dict[str, str], list[uuid.UUID]]:
    world = await seed_job(pg, "lock")
    w, x, y, z = hexes(4, seed="lock")
    names = {"w": w, "x": x, "y": y, "z": z}
    for h in names.values():
        await add_source(pg, world, h, content_hash="0" * 64)
    evidence = [await add_evidence(pg, world, n, world.sources[names[n]])
                for n in ("w", "z", "y")]
    return world, names, evidence


def _no_deadlock(results: list[BaseException | None]) -> None:
    for r in results:
        if isinstance(r, BaseException):
            state = sqlstate_of(r)
            assert state != "40P01", "deadlock"
            # the Writer may see 40001 under REPEATABLE READ: it retries the whole transaction
            assert isinstance(r, DBAPIError) and state == "40001", repr(r)


async def test_stage5_upserts_vs_writer_locks_never_deadlock(pg: Any, database: Database,
                                                             ) -> None:
    _, n, evidence = await _setup(pg)
    for _ in range(ITERATIONS):
        a_held, b_held, go = asyncio.Event(), asyncio.Event(), asyncio.Event()
        results = await asyncio.wait_for(asyncio.gather(
            upserter(database, [n["z"], n["x"], n["y"]], a_held, go),
            writer_locks(database, evidence, b_held, go), release([a_held, b_held], go),
            return_exceptions=True), timeout=30)
        _no_deadlock(results[:2])


async def test_two_upserters_in_different_input_orders_never_deadlock(
        pg: Any, database: Database) -> None:
    _, n, _ = await _setup(pg)
    for _ in range(ITERATIONS):
        a_held, b_held, go = asyncio.Event(), asyncio.Event(), asyncio.Event()
        # both start with the same smallest hash: whoever wins it signals, the other waits
        results = await asyncio.wait_for(asyncio.gather(
            upserter(database, [n["z"], n["y"], n["x"]], a_held, go),
            upserter(database, [n["x"], n["y"], n["z"]], b_held, go),
            release([a_held, b_held], go, any_of=True),
            return_exceptions=True), timeout=30)
        assert results[:2] == [None, None]


async def test_writer_locks_vs_purge_never_deadlock(pg: Any, database: Database,
                                                    psycopg_url: str) -> None:
    _, _, evidence = await _setup(pg)
    for _ in range(ITERATIONS):
        async with await psycopg.AsyncConnection.connect(psycopg_url, autocommit=True) as c:
            await c.execute("UPDATE sources SET content_text = 'body', "
                            "retrieved_at = now() - interval '30 days'")
        b_held, go = asyncio.Event(), asyncio.Event()
        results = await asyncio.wait_for(asyncio.gather(
            writer_locks(database, evidence, b_held, go), purge_after(database, b_held, go),
            return_exceptions=True), timeout=30)
        _no_deadlock(list(results))


async def test_control_unordered_upserts_can_deadlock(pg: Any, database: Database) -> None:
    """Sanity check of the harness: the prohibited (unordered) order DOES deadlock."""
    _, n, evidence = await _setup(pg)
    a_held, b_held, go = asyncio.Event(), asyncio.Event(), asyncio.Event()
    # A takes z first (largest), the Writer then locks y and waits for z; A wants y → cycle
    results = await asyncio.wait_for(asyncio.gather(
        upserter(database, [n["z"], n["x"], n["y"]], a_held, go, ordered=False),
        writer_locks(database, evidence, b_held, go), release([a_held, b_held], go),
        return_exceptions=True), timeout=30)
    states = {sqlstate_of(r) for r in results[:2] if isinstance(r, BaseException)}
    assert "40P01" in states                     # PostgreSQL broke the cycle
