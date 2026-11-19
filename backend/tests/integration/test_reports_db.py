"""The Writer finish transaction against the real PostgreSQL ``_test`` database (plan v6 §3,
§10): REPEATABLE READ, the exact provenance query, a concurrent refetch between snapshot and
source lock (40001 → whole-transaction retry), persistent contention, immutability triggers,
cited-evidence protection and Stage 5 ``evidence_cited``. No LLM, no network."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
import sqlalchemy as sa

from proofloom.agents.citations import Provenance, provenance
from proofloom.agents.errors import StoreContentionError
from proofloom.agents.render import Draft, Section, Sentence
from proofloom.agents.sql_store import (
    WRITER_RESULT_KEY,
    CitedEvidence,
    SqlAgentStore,
    WriterCommit,
    WriterDomain,
)
from proofloom.agents.store import Execution, RunOutcome
from proofloom.database.repositories.reports import ReportRepository
from proofloom.database.session import Database
from proofloom.research.sql_store import SqlAcquisitionStore
from proofloom.research.store import TaskNotRunnableError
from tests.integration.agent_seed import (
    World,
    add_evidence,
    add_source,
    bind_world,
    hexes,
    seed_job,
    sha,
)

pytestmark = pytest.mark.integration

OUT = RunOutcome(duration_ms=1)


async def two_cited(pg: Any) -> World:
    world = await seed_job(pg)
    h1, h2 = hexes(2, seed="cite")
    s1 = await add_source(pg, world, h1, content_hash=sha("t1"), title="One")
    s2 = await add_source(pg, world, h2, content_hash=sha("t2"), title="Two")
    await add_evidence(pg, world, "E1", s1, metadata={"source_content_hash": sha("t1")})
    await add_evidence(pg, world, "E2", s2, metadata={"source_content_hash": sha("t2")})
    await bind_world(pg, world)                       # the inputs the revision is bound to
    return world


def commit_for(world: World, version: int = 1) -> WriterCommit:
    cited = {f"T1-{n}": CitedEvidence(world.evidence[n], world.task, sha(world.passages[n]))
             for n in ("E1", "E2")}
    draft = Draft(title="Report", summary=((Sentence("Claim one.", ("T1-E1",)),),),
                  sections=(Section("Q", ((Sentence("Claim two.", ("T1-E2", "T1-E1")),),)),))
    return WriterCommit(version, draft, cited)


async def write(database: Database, world: World, domain: WriterDomain, version: int = 1,
                ) -> None:
    store = SqlAgentStore(database.session_factory, {"writer": domain})
    ex = await store.start(job_id=world.job, agent="writer", scope=f"writer:v{version}",
                           lease_token=uuid.uuid4(), lease_seconds=60, input_summary={})
    assert isinstance(ex, Execution)
    await store.complete(ex, OUT, {WRITER_RESULT_KEY: commit_for(world, version)})


async def revision(pg: Any, world: World) -> tuple[dict[str, Any], str]:
    await pg.commit()
    cur = await pg.execute("SELECT rv.content, rv.markdown FROM report_revisions rv "
                           "JOIN reports r ON r.id = rv.report_id WHERE r.job_id = %s "
                           "ORDER BY rv.version DESC LIMIT 1", (world.job,))
    row = await cur.fetchone()
    assert row is not None
    return row[0], row[1]


async def test_writer_commit_runs_at_repeatable_read_and_persists(
        pg: Any, database: Database) -> None:
    world = await two_cited(pg)
    seen: list[str] = []

    async def hook(session: Any) -> None:
        seen.append((await session.execute(sa.text("SHOW transaction_isolation"))).scalar())

    await write(database, world, WriterDomain(before_source_lock=hook))
    assert seen == ["repeatable read"]
    content, markdown = await revision(pg, world)
    assert {c["provenance"] for c in content["citations"].values()} == {"same_text"}
    assert "## References" in markdown
    cur = await pg.execute("SELECT count(*) FROM research_claims WHERE job_id = %s",
                           (world.job,))
    assert (await cur.fetchone())[0] == 2
    cur = await pg.execute("SELECT count(*) FROM claim_evidence WHERE job_id = %s",
                           (world.job,))
    assert (await cur.fetchone())[0] == 3


async def test_refetch_between_snapshot_and_source_lock_retries_whole_transaction(
        pg: Any, database: Database, psycopg_url: str) -> None:
    world = await two_cited(pg)
    target = world.sources[sorted(world.sources)[0]]
    calls = {"n": 0}

    async def hook(session: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:          # commits AFTER our snapshot, BEFORE our FOR SHARE
            async with await psycopg.AsyncConnection.connect(psycopg_url,
                                                             autocommit=True) as other:
                await other.execute("UPDATE sources SET content_hash = %s, title = 'Refetched'"
                                    " WHERE id = %s", (sha("t1-v2"), target))

    await write(database, world, WriterDomain(before_source_lock=hook))
    assert calls["n"] == 2                                   # 40001 → one whole retry
    content, markdown = await revision(pg, world)
    by_source = {c["source_id"]: c for c in content["citations"].values()}
    assert by_source[str(target)]["provenance"] == "source_changed"
    assert by_source[str(target)]["title"] == "Refetched"
    assert "source updated since this passage was collected" in markdown


async def test_persistent_contention_fails_the_run_and_persists_nothing(
        pg: Any, database: Database, psycopg_url: str) -> None:
    world = await two_cited(pg)
    target = world.sources[sorted(world.sources)[0]]
    calls = {"n": 0}

    async def hook(session: Any) -> None:
        calls["n"] += 1
        async with await psycopg.AsyncConnection.connect(psycopg_url, autocommit=True) as o:
            await o.execute("UPDATE sources SET title = %s WHERE id = %s",
                            (f"v{calls['n']}", target))

    with pytest.raises(StoreContentionError):
        await write(database, world, WriterDomain(before_source_lock=hook))
    assert calls["n"] == 3
    await pg.commit()
    cur = await pg.execute("SELECT count(*) FROM reports WHERE job_id = %s", (world.job,))
    assert (await cur.fetchone())[0] == 0
    cur = await pg.execute("SELECT status, error FROM agent_runs WHERE job_id = %s",
                           (world.job,))
    status, error = await cur.fetchone()
    assert status == "failed" and error == {"code": "store_contention",
                                            "reason": "serialization_failure",
                                            "retryable": True}


async def test_revision_is_immutable_and_byte_identical_after_source_updates(
        pg: Any, database: Database) -> None:
    world = await two_cited(pg)
    await write(database, world, WriterDomain())
    before = await revision(pg, world)
    await pg.execute("UPDATE sources SET title = 'Later', content_hash = %s",
                     (sha("later"),))
    await pg.execute("UPDATE sources SET content_text = NULL")              # purge
    await pg.commit()
    assert await revision(pg, world) == before
    with pytest.raises(psycopg.errors.RestrictViolation):
        await pg.execute("UPDATE report_revisions SET markdown = 'x'")
    await pg.rollback()
    await pg.execute("UPDATE report_revisions SET critic_score = 50")       # critic: allowed
    await pg.commit()
    with pytest.raises(psycopg.errors.RestrictViolation):
        await pg.execute("UPDATE evidence SET passage = 'changed'")
    await pg.rollback()


async def test_cited_evidence_cannot_be_deleted_and_stage5_rerun_is_refused(
        pg: Any, database: Database) -> None:
    world = await two_cited(pg)
    await write(database, world, WriterDomain())
    with pytest.raises(psycopg.errors.ForeignKeyViolation):   # deferred: fails at COMMIT
        await pg.execute("DELETE FROM evidence WHERE id = %s", (world.evidence["E1"],))
        await pg.commit()
    await pg.rollback()
    cur = await pg.execute("SELECT count(*) FROM evidence WHERE id = %s",
                           (world.evidence["E1"],))
    assert (await cur.fetchone())[0] == 1
    store = SqlAcquisitionStore(database.session_factory)
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await store.begin_execution(world.user, world.task, rerun=True,
                                    now=datetime.now(UTC), events_for=lambda ctx: [])
    await pg.execute("DELETE FROM research_jobs WHERE id = %s", (world.job,))  # cascade OK
    await pg.commit()


async def test_approved_version_fk_rejects_unknown_and_foreign_versions(
        pg: Any, database: Database) -> None:
    a = await two_cited(pg)
    b = await two_cited(pg)
    await write(database, a, WriterDomain())
    await write(database, b, WriterDomain())
    await write(database, b, WriterDomain(), version=2)
    await pg.execute("UPDATE reports SET approved_version = 1 WHERE job_id = %s", (a.job,))
    await pg.commit()
    with pytest.raises(psycopg.errors.CheckViolation):          # > current_version
        await pg.execute("UPDATE reports SET approved_version = 2 WHERE job_id = %s", (a.job,))
    await pg.rollback()
    await pg.execute("ALTER TABLE reports DROP CONSTRAINT ck_reports_approved_version_valid")
    try:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):  # no v2 for report A
            await pg.execute("UPDATE reports SET approved_version = 2 WHERE job_id = %s",
                             (a.job,))
    finally:
        await pg.rollback()                                       # restores the CHECK too


# ---------------------------------------------------------------- provenance CASE matrix

EVIDENCE_HASH_VARIANTS: dict[str, Any] = {
    "missing": None, "json_null": "NULL", "json_number": 42, "upper": sha("t").upper(),
    "len63": sha("t")[:63], "len65": sha("t") + "a", "valid": sha("t"),
}
SOURCE_HASH_VARIANTS = {"null": None, "equal": sha("t"), "different": sha("other")}


def _metadata(kind: str) -> dict[str, Any]:
    value = EVIDENCE_HASH_VARIANTS[kind]
    if kind == "missing":
        return {}
    if kind == "json_null":
        return {"source_content_hash": None}
    return {"source_content_hash": value}


def _expected(e_kind: str, s_kind: str) -> str:
    if e_kind != "valid" or s_kind == "null":
        return "unknown"
    return "same_text" if s_kind == "equal" else "source_changed"


async def test_provenance_case_on_the_exact_repository_query(
        pg: Any, database: Database) -> None:
    world = await seed_job(pg)
    expected: dict[uuid.UUID, str] = {}
    for i, (e_kind, s_kind) in enumerate((e, s) for e in EVIDENCE_HASH_VARIANTS
                                         for s in SOURCE_HASH_VARIANTS):
        sid = await add_source(pg, world, sha(f"prov-{i}"),
                               content_hash=SOURCE_HASH_VARIANTS[s_kind])
        eid = await add_evidence(pg, world, f"P{i}", sid, metadata=_metadata(e_kind))
        expected[eid] = _expected(e_kind, s_kind)
    async with database.session_factory() as s, s.begin():
        rows = await ReportRepository(s).citation_rows(list(expected))   # parses + runs
    assert [r["evidence_id"] for r in rows] == sorted(expected)
    for row in rows:
        assert row["provenance"] == expected[row["evidence_id"]]
        twin = provenance(row["evidence_source_hash"], row["source_content_hash_at_write"])
        assert twin is Provenance(row["provenance"])               # Python twin agrees
    assert json.dumps(sorted(set(expected.values()))) == json.dumps(
        ["same_text", "source_changed", "unknown"])
