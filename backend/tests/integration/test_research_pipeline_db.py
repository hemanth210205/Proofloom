"""Stage 5 against the real PostgreSQL ``_test`` database (SqlAcquisitionStore + repositories).

Network stays offline: scripted search provider and scripted fetcher (tests/unit fakes). Covers
what only the database can prove: ON CONFLICT behaviour, the composite FKs, the residual rule,
the execution guard under a row lock, event seq/idempotency, the D6 policy, purge, and two
pipelines upserting one source concurrently.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from proofloom.core.config import (
    EvidenceSettings,
    FetchSettings,
    LimitSettings,
    SearchSettings,
    get_settings,
)
from proofloom.database.models import (
    Evidence,
    ResearchEvent,
    ResearchTask,
    Source,
    TaskSource,
    User,
)
from proofloom.database.models.enums import TaskSourceStatus, TaskStatus
from proofloom.database.repositories.events import EventRepository
from proofloom.database.repositories.evidence import EvidenceRepository
from proofloom.database.repositories.research import ResearchRepository
from proofloom.database.repositories.sources import SourceRepository
from proofloom.database.session import Database
from proofloom.research import events as ev
from proofloom.research.pipeline import TaskAcquisition
from proofloom.research.sql_store import SqlAcquisitionStore
from proofloom.research.store import (
    EvidenceLinkError,
    ExecutionSupersededError,
    TaskNotFoundError,
)
from proofloom.research.types import EvidenceRow, OutcomeRow
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from tests.unit.research_fakes import Script, ScriptedFetcher
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

QUESTION = "How did solar panel efficiency change in 2026?"
S = TaskSourceStatus


def url(i: int) -> str:
    return f"https://site{i}.example/report"


def page(i: int) -> FetchResult:
    body = (f"Solar panel efficiency report {i}\n\nCommercial solar panel modules reached "
            f"{20 + i} percent efficiency in 2026, according to survey {i}.").encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


@pytest.fixture
async def db(clean_db: str, psycopg_url: str) -> AsyncIterator[Database]:
    database = Database(get_settings().db, url=clean_db)
    try:
        yield database
    finally:
        await database.dispose()
        # These tests COMMIT rows; clean_db only truncates before a test. Truncate afterwards
        # too, so suites that count global rows (test_research_schema.py) start from empty.
        async with await psycopg.AsyncConnection.connect(psycopg_url, autocommit=True) as conn:
            await conn.execute("TRUNCATE users, audit_logs, research_projects, research_jobs, "
                               "sources RESTART IDENTITY CASCADE")


async def new_user(db: Database, tag: str = "u") -> uuid.UUID:
    async with db.session_factory() as s, s.begin():
        user = User(email=f"{tag}-{uuid.uuid4().hex[:8]}@test.dev", password_hash="x")
        s.add(user)
        await s.flush()
        return user.id


async def new_task(db: Database, owner: uuid.UUID, *, job_id: uuid.UUID | None = None,
                   key: str = "RQ-001") -> tuple[uuid.UUID, uuid.UUID]:
    async with db.session_factory() as s, s.begin():
        if job_id is None:
            job, task = await ResearchRepository(s).create_dev_task(owner, question=QUESTION)
            return job.id, task.id
        task = ResearchTask(job_id=job_id, question_key=key, question=QUESTION)
        s.add(task)
        await s.flush()
        return job_id, task.id


def pipeline_for(store: Any, scripts: dict[str, Script], hits: list[str], *,
                 max_sources: int = 5) -> tuple[TaskAcquisition, ScriptedFetcher,
                                                ScriptedProvider]:
    provider = ScriptedProvider([[RawHit(u) for u in hits]])
    search = SearchService(provider, SearchSettings(min_interval_seconds=0.0, max_retries=0),
                           allowed_ports=[80, 443])
    fetcher = ScriptedFetcher(scripts)
    return TaskAcquisition(store, search, fetcher, fetch=FetchSettings(),
                           evidence=EvidenceSettings(),
                           limits=LimitSettings(max_sources_per_task=max_sources),
                           deadline_seconds=30.0), fetcher, provider


async def rows(db: Database, task_id: uuid.UUID) -> list[TaskSource]:
    async with db.session_factory() as s:
        stmt = (sa.select(TaskSource).where(TaskSource.task_id == task_id)
                .order_by(TaskSource.search_rank.asc().nulls_last(), TaskSource.url_hash))
        return list((await s.execute(stmt)).scalars())


async def events(db: Database, job_id: uuid.UUID) -> list[ResearchEvent]:
    async with db.session_factory() as s:
        return await EventRepository(s).list_after(job_id)


async def task_row(db: Database, task_id: uuid.UUID) -> ResearchTask:
    async with db.session_factory() as s:
        return (await s.execute(sa.select(ResearchTask).where(ResearchTask.id == task_id))
                ).scalar_one()


# ====================================================================== happy path


async def test_pipeline_persists_through_postgres(db: Database) -> None:
    owner = await new_user(db)
    job_id, task_id = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    scripts = {url(1): Script(page(1)), url(2): Script(page(2)),
               url(3): Script(FetchFailure(url(3), FetchFailureReason.HTTP_ERROR, 503))}
    pipeline, _, _ = pipeline_for(store, scripts, [url(1), url(2), url(3),
                                                   "http://127.0.0.1/x"])
    report = await pipeline.run(owner, task_id)
    assert report.status is TaskStatus.COMPLETED and report.evidence_inserted > 0
    got = [(r.search_rank, r.status, r.reason) for r in await rows(db, task_id)]
    assert got == [(1, S.FETCHED, None), (2, S.FETCHED, None), (3, S.FAILED, "http_503"),
                   (None, S.REJECTED, "blocked_address")]
    async with db.session_factory() as s:
        evidence = list((await s.execute(sa.select(Evidence)
                                         .where(Evidence.task_id == task_id))).scalars())
        for e in evidence:
            src = await s.get(Source, e.source_id)
            m = e.extraction_metadata
            assert src.content_text[m["char_start"]:m["char_end"]] == e.passage
            assert m["source_content_hash"] == src.content_hash
            assert src.fetch_metadata["block_layout"]["v"] == 1
    evs = await events(db, job_id)
    seqs = [e.seq for e in evs]
    assert seqs == sorted(seqs)
    assert [e.event_type for e in evs][0] == ev.TASK_STARTED
    assert evs[-1].event_type == ev.TASK_COMPLETED
    t = await task_row(db, task_id)
    assert t.status is TaskStatus.COMPLETED and t.result_summary["execution"] == 1


# ====================================================================== executions


class CrashBeforeFinish(SqlAcquisitionStore):
    crash = True

    async def finish_execution(self, ctx, **kw):  # type: ignore[no-untyped-def, override]
        if self.crash:
            raise RuntimeError("simulated crash")
        return await super().finish_execution(ctx, **kw)


async def test_retry_then_rerun_event_idempotency(db: Database) -> None:
    owner = await new_user(db)
    job_id, task_id = await new_task(db, owner)
    store = CrashBeforeFinish(db.session_factory)
    pipeline, _, provider = pipeline_for(store, {url(1): Script(page(1))}, [url(1)])
    with pytest.raises(RuntimeError):
        await pipeline.run(owner, task_id)
    assert (await task_row(db, task_id)).status is TaskStatus.RUNNING
    store.crash = False
    retried = await pipeline.run(owner, task_id)                 # same execution
    assert retried.execution == 1 and len(provider.calls) == 1
    keys = [e.idempotency_key for e in await events(db, job_id)]
    assert len(keys) == len(set(keys))
    again = await pipeline.run(owner, task_id)
    assert again.already_finished
    rerun = await pipeline.run(owner, task_id, rerun=True)       # new execution
    assert rerun.execution == 2
    keys = [e.idempotency_key for e in await events(db, job_id)]
    assert len(keys) == len(set(keys))
    assert sum(":x2:" in k for k in keys) == sum(":x1:" in k for k in keys)
    assert len(await rows(db, task_id)) == 1


async def test_stale_runner_is_rejected_under_the_row_lock(db: Database) -> None:
    owner = await new_user(db)
    _, task_id = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    ctx = await store.begin_execution(owner, task_id, rerun=False, now=datetime.now(UTC),
                                      events_for=lambda c: [])
    async with db.session_factory() as s, s.begin():
        await s.execute(sa.update(ResearchTask).where(ResearchTask.id == task_id)
                        .values(result_summary={"execution": 9, "state": "running"}))
    with pytest.raises(ExecutionSupersededError):
        await store.record_candidates(ctx, [], [])           # type: ignore[arg-type]


async def test_ownership_is_enforced(db: Database) -> None:
    owner, other = await new_user(db, "a"), await new_user(db, "b")
    _, task_id = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    pipeline, _, _ = pipeline_for(store, {}, [])
    with pytest.raises(TaskNotFoundError):
        await pipeline.run(other, task_id)


# ====================================================================== constraints and policies


async def test_same_passage_from_two_tasks_of_one_job(db: Database) -> None:
    owner = await new_user(db)
    job_id, first = await new_task(db, owner)
    _, second = await new_task(db, owner, job_id=job_id, key="RQ-002")
    store = SqlAcquisitionStore(db.session_factory)
    a = await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, first)
    b = await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, second)
    assert a.evidence_inserted > 0
    assert b.evidence_inserted == 0 and b.shared_passages == a.evidence_inserted
    (link,) = await rows(db, second)
    assert link.status is S.CACHED and link.evidence_count == 0
    async with db.session_factory() as s:
        n = (await s.execute(sa.select(sa.func.count()).select_from(Evidence)
                             .where(Evidence.job_id == job_id))).scalar_one()
    assert n == a.evidence_inserted


async def test_residual_rule_rolls_back_the_whole_finish(db: Database) -> None:
    owner = await new_user(db)
    job_id, task_id = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    pipeline, _, _ = pipeline_for(store, {}, [url(1)])
    ctx = await store.begin_execution(owner, task_id, rerun=False, now=datetime.now(UTC),
                                      events_for=lambda c: [])
    from proofloom.research.types import CandidateRow
    from proofloom.tools.urls import url_hash
    cand = CandidateRow(rank=1, url=url(1), url_hash=url_hash(url(1)), provider="fake",
                        search_query="q")
    await store.record_candidates(ctx, [cand], [])
    bad = EvidenceRow(task_source_url_hash=cand.url_hash, passage="p", passage_hash="0" * 64,
                      relevance_score=1.0, ranking_score=1.0, ranking_method="bm25-v1",
                      extraction_metadata={})
    with pytest.raises(EvidenceLinkError):
        await store.finish_execution(
            ctx, now=datetime.now(UTC), status=TaskStatus.COMPLETED, error=None, sources=[],
            outcomes=[OutcomeRow(cand.url_hash, S.FAILED, "timeout")], evidence=[bad],
            summary_after=lambda fr: {"execution": 1}, events_after=lambda fr: [])
    (link,) = await rows(db, task_id)
    assert link.status is S.CANDIDATE                           # outcome rolled back too
    assert (await task_row(db, task_id)).status is TaskStatus.RUNNING


async def test_database_rejects_evidence_for_another_jobs_source(db: Database) -> None:
    owner = await new_user(db)
    job_a, task_a = await new_task(db, owner)
    job_b, task_b = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, task_a)
    (link,) = await rows(db, task_a)
    row = EvidenceRow(task_source_url_hash=link.url_hash, passage="x", passage_hash="1" * 64,
                      relevance_score=1.0, ranking_score=1.0, ranking_method="bm25-v1",
                      extraction_metadata={})
    with pytest.raises(IntegrityError):
        async with db.session_factory() as s, s.begin():
            await EvidenceRepository(s).insert_ignoring_duplicates(
                job_id=job_b, task_id=task_b, rows=[(row, link.source_id)])


async def test_two_pipelines_upsert_one_source_concurrently(db: Database) -> None:
    owner = await new_user(db)
    (_, t1), (_, t2) = await new_task(db, owner), await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    runs = [pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, t)
            for t in (t1, t2)]
    reports = await asyncio.gather(*runs)
    assert all(r.status is TaskStatus.COMPLETED for r in reports)
    async with db.session_factory() as s:
        n = (await s.execute(sa.select(sa.func.count()).select_from(Source))).scalar_one()
    assert n == 1


async def test_cached_source_round_trips_jsonb_and_rechunks(db: Database) -> None:
    owner = await new_user(db)
    (_, t1), (_, t2) = await new_task(db, owner), await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, t1)
    pipeline, fetcher, _ = pipeline_for(store, {url(1): Script(page(1))}, [url(1)])
    await pipeline.run(owner, t2)
    assert fetcher.started == []
    assert [r.status for r in await rows(db, t2)] == [S.CACHED]
    async with db.session_factory() as s:
        def hashes(task: uuid.UUID) -> Any:
            return sa.select(Evidence.passage_hash).where(Evidence.task_id == task) \
                .order_by(Evidence.passage_hash)
        assert list((await s.execute(hashes(t1))).scalars()) == list(
            (await s.execute(hashes(t2))).scalars())


async def test_purge_nulls_text_keeps_evidence_and_disables_cache(db: Database) -> None:
    owner = await new_user(db)
    (_, t1), (_, t2) = await new_task(db, owner), await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    first = await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, t1)
    cutoff = datetime.now(UTC) + timedelta(minutes=1)
    async with db.session_factory() as s, s.begin():
        assert await SourceRepository(s).purge_text(older_than=cutoff, dry_run=True) == 1
    async with db.session_factory() as s, s.begin():
        assert await SourceRepository(s).purge_text(older_than=cutoff, dry_run=False) == 1
    async with db.session_factory() as s:
        (src,) = (await s.execute(sa.select(Source))).scalars()
        assert src.content_text is None and "block_layout" not in src.fetch_metadata
        n = (await s.execute(sa.select(sa.func.count()).select_from(Evidence))).scalar_one()
    assert n == first.evidence_inserted
    pipeline, fetcher, _ = pipeline_for(store, {url(1): Script(page(1))}, [url(1)])
    await pipeline.run(owner, t2)
    assert fetcher.started == [url(1)]                           # purged = not cache-eligible


async def test_event_seq_paging(db: Database) -> None:
    owner = await new_user(db)
    job_id, task_id = await new_task(db, owner)
    store = SqlAcquisitionStore(db.session_factory)
    await pipeline_for(store, {url(1): Script(page(1))}, [url(1)])[0].run(owner, task_id)
    evs = await events(db, job_id)
    async with db.session_factory() as s:
        tail = await EventRepository(s).list_after(job_id, evs[1].seq)
    assert [e.seq for e in tail] == [e.seq for e in evs[2:]]
