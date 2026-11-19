"""PostgreSQL ``AcquisitionStore``. Each method is one transaction (``session.begin()``); the
task row is locked (``SELECT ... FOR UPDATE``) wherever the execution guard is checked, so two
runners of one task serialise on it and a stale one fails with ExecutionSupersededError.
Semantics are those of store.py, mirrored by tests/unit/research_fakes.FakeStore.

Lock order with the Writer (plan v6 §3.2): sources are upserted one row per statement in
ascending ``url_hash`` order. A new execution of a task whose evidence is cited by a report is
refused with ``TaskNotRunnableError("evidence_cited")``."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.database.models import ResearchTask
from proofloom.database.models.enums import TaskSourceStatus, TaskStatus
from proofloom.database.repositories.events import EventRepository
from proofloom.database.repositories.evidence import EvidenceRepository
from proofloom.database.repositories.research import ResearchRepository
from proofloom.database.repositories.sources import SourceRepository
from proofloom.database.repositories.task_sources import TaskSourceRepository
from proofloom.research.store import (
    EventsAfter,
    EventsFor,
    EvidenceLinkError,
    ExecutionSupersededError,
    SummaryAfter,
    TaskNotFoundError,
    TaskNotRunnableError,
)
from proofloom.research.types import (
    CandidateRow,
    EventRow,
    EvidenceRow,
    FinishResult,
    OutcomeRow,
    SourceRow,
    StoredSource,
    TaskContext,
    TaskReport,
)

_LINKED = (TaskSourceStatus.FETCHED, TaskSourceStatus.CACHED)
CITED_EVIDENCE_FK = "fk_claim_evidence_evidence_job"


def source_lock_key(row: SourceRow) -> str:
    """Sources are always locked in ascending ``url_hash`` order (plan v6 §3.2)."""
    return row.url_hash


def _constraint_of(exc: IntegrityError) -> str | None:
    diag = getattr(getattr(exc, "orig", None), "diag", None)
    name = getattr(diag, "constraint_name", None)
    return name if isinstance(name, str) else None


def _execution_of(task: ResearchTask) -> int:
    summary = task.result_summary or {}
    try:
        return int(summary.get("execution", 0))
    except (TypeError, ValueError):
        return 0


class SqlAcquisitionStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def _locked_running(self, session: AsyncSession, ctx: TaskContext) -> ResearchTask:
        task = await ResearchRepository(session).lock_task(ctx.task_id)
        if (task is None or task.status is not TaskStatus.RUNNING
                or _execution_of(task) != ctx.execution):
            raise ExecutionSupersededError("superseded")
        return task

    # ------------------------------------------------------------ protocol

    async def begin_execution(self, owner_id: uuid.UUID, task_id: uuid.UUID, *, rerun: bool,
                              now: datetime, events_for: EventsFor) -> TaskContext | TaskReport:
        try:
            return await self._begin_execution(owner_id, task_id, rerun=rerun, now=now,
                                               events_for=events_for)
        except IntegrityError as exc:
            # A Writer committed a citation between our check and our delete. The citation FK
            # is DEFERRED (migration 0003), so this surfaces at statement end or at COMMIT;
            # either way the whole transaction rolled back and nothing was deleted.
            if _constraint_of(exc) == CITED_EVIDENCE_FK:
                raise TaskNotRunnableError("evidence_cited") from None
            raise

    async def _begin_execution(self, owner_id: uuid.UUID, task_id: uuid.UUID, *, rerun: bool,
                               now: datetime, events_for: EventsFor,
                               ) -> TaskContext | TaskReport:
        async with self.session_factory() as session, session.begin():
            task = await ResearchRepository(session).get_task_for_owner(owner_id, task_id,
                                                                        lock=True)
            if task is None:
                raise TaskNotFoundError("task_not_found")
            if task.status is TaskStatus.SKIPPED:
                raise TaskNotRunnableError("task_skipped")
            summary = dict(task.result_summary or {})
            last = _execution_of(task)
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED) and not rerun:
                return TaskReport.from_summary(task.id, task.status, summary)
            resume = task.status is TaskStatus.RUNNING and not rerun and last > 0
            links = TaskSourceRepository(session)
            if resume:
                rows = tuple(CandidateRow(
                    rank=r.search_rank, url=r.url, url_hash=r.url_hash, provider=r.provider,
                    search_query=r.search_query, status=r.status, reason=r.reason)
                    for r in await links.list_for_task(task.id))
                ctx = TaskContext(owner_id, task.job_id, task.id, task.question, task.iteration,
                                  last, True, bool(summary.get("searched")), rows)
            else:
                # Cited evidence can never be deleted (claim_evidence NO ACTION FK): refuse the
                # in-place re-execution cleanly instead of failing on the cascade below.
                if await EvidenceRepository(session).cited_for_task(task.id):
                    raise TaskNotRunnableError("evidence_cited")
                await links.delete_for_task(task.id)
                ctx = TaskContext(owner_id, task.job_id, task.id, task.question, task.iteration,
                                  last + 1, False, False)
                task.status = TaskStatus.RUNNING
                task.result_summary = {"execution": ctx.execution, "state": "running",
                                       "searched": False}
                task.error = None
                task.started_at, task.completed_at = now, None
            await EventRepository(session).append(task.job_id, events_for(ctx))
            return ctx

    async def record_candidates(self, ctx: TaskContext, rows: Sequence[CandidateRow],
                                events: Sequence[EventRow]) -> None:
        async with self.session_factory() as session, session.begin():
            task = await self._locked_running(session, ctx)
            await TaskSourceRepository(session).insert_candidates(job_id=ctx.job_id,
                                                                  task_id=ctx.task_id, rows=rows)
            await EventRepository(session).append(ctx.job_id, events)
            task.result_summary = {**(task.result_summary or {}), "searched": True}

    async def fresh_sources(self, url_hashes: Sequence[str], *,
                            not_before: datetime) -> dict[str, StoredSource]:
        async with self.session_factory() as session, session.begin():
            return await SourceRepository(session).fresh(url_hashes, not_before=not_before)

    async def finish_execution(self, ctx: TaskContext, *, now: datetime, status: TaskStatus,
                               error: dict[str, Any] | None, sources: Sequence[SourceRow],
                               outcomes: Sequence[OutcomeRow], evidence: Sequence[EvidenceRow],
                               summary_after: SummaryAfter,
                               events_after: EventsAfter) -> FinishResult:
        async with self.session_factory() as session, session.begin():
            task = await self._locked_running(session, ctx)
            source_repo = SourceRepository(session)
            ids: dict[str, uuid.UUID] = {}
            # Lock order (plan v6 §3.2): ONE single-row upsert per source, sequentially, in
            # ascending url_hash order (lower-case hex: Python str order == COLLATE "C"), the
            # order in which the Writer locks sources. Never a multi-row upsert.
            for row in sorted(sources, key=source_lock_key):
                ids[row.url_hash] = await source_repo.upsert(row)
            missing = sorted({o.source_url_hash for o in outcomes
                              if o.source_url_hash and o.source_url_hash not in ids})
            ids.update(await source_repo.ids_for(missing))
            links = TaskSourceRepository(session)
            for outcome in outcomes:
                source_id = ids.get(outcome.source_url_hash) if outcome.source_url_hash else None
                if outcome.source_url_hash and source_id is None:
                    raise LookupError("source_for_outcome_missing")
                await links.apply_outcome(ctx.task_id, outcome, source_id)
            # residual rule: evidence only for this task's FETCHED/CACHED links
            current = {r.url_hash: r for r in await links.list_for_task(ctx.task_id)}
            pairs: list[tuple[EvidenceRow, uuid.UUID]] = []
            for row in evidence:
                link = current.get(row.task_source_url_hash)
                if link is None or link.status not in _LINKED or link.source_id is None:
                    raise EvidenceLinkError("evidence_link_not_fetched")
                pairs.append((row, link.source_id))
            inserted_keys = await EvidenceRepository(session).insert_ignoring_duplicates(
                job_id=ctx.job_id, task_id=ctx.task_id, rows=pairs)
            inserted: dict[str, int] = {}
            shared: list[str] = []
            for row, source_id in pairs:
                if (source_id, row.passage_hash) in inserted_keys:
                    inserted[row.task_source_url_hash] = (
                        inserted.get(row.task_source_url_hash, 0) + 1)
                else:
                    shared.append(row.passage_hash)
            await links.set_evidence_counts(ctx.task_id, inserted)
            result = FinishResult(inserted, tuple(shared))
            await EventRepository(session).append(ctx.job_id, events_after(result))
            task.status, task.error, task.completed_at = status, error, now
            task.result_summary = summary_after(result)
            return result
