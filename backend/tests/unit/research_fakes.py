"""In-memory AcquisitionStore and a deterministic scripted fetcher for pipeline unit tests.

FakeStore enforces the rules the PostgreSQL schema enforces (and that the SQL store relies on):
* task_sources UNIQUE(task_id, url_hash) and UNIQUE(task_id, job_id, source_id);
  FETCHED/CACHED require a source;
* evidence UNIQUE(job_id, source_id, passage_hash) (insert = DO NOTHING) and the residual rule:
  evidence only for this task's FETCHED/CACHED rows;
* research_events UNIQUE(job_id, idempotency_key) (append = DO NOTHING), ``seq`` order;
* sources UNIQUE(url_hash) (upsert keeps the id);
* ownership: a task is only visible through its job's owner;
* claim_evidence NO ACTION: a new execution of a task with cited evidence (``cite()``) is refused
  with ``evidence_cited``; sources are upserted in ascending url_hash order.
Each method is atomic: it validates everything first and applies changes only at the end.
``in_tx`` is True while a method runs, so tests can prove no network I/O happens inside one.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from proofloom.database.models.enums import TaskSourceStatus, TaskStatus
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
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult

LINKED = (TaskSourceStatus.FETCHED, TaskSourceStatus.CACHED)


@dataclass
class FakeTask:
    id: uuid.UUID
    job_id: uuid.UUID
    question: str
    iteration: int = 0
    status: TaskStatus = TaskStatus.PENDING
    result_summary: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


@dataclass
class FakeStore:
    jobs: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)          # job -> owner
    tasks: dict[uuid.UUID, FakeTask] = field(default_factory=dict)
    task_sources: dict[tuple[uuid.UUID, str], dict[str, Any]] = field(default_factory=dict)
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)        # by url_hash
    evidence: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    in_tx: bool = False
    fail_on: str | None = None                                               # method to fail
    cited: set[tuple[uuid.UUID, uuid.UUID, str]] = field(default_factory=set)  # claim_evidence
    upsert_order: list[str] = field(default_factory=list)                    # url_hash order

    # ------------------------------------------------------------ setup helpers

    def add_task(self, owner_id: uuid.UUID, question: str, *, job_id: uuid.UUID | None = None,
                 iteration: int = 0) -> FakeTask:
        job = job_id or uuid.uuid4()
        self.jobs.setdefault(job, owner_id)
        task = FakeTask(uuid.uuid4(), job, question, iteration)
        self.tasks[task.id] = task
        return task

    def rows_for(self, task_id: uuid.UUID) -> list[dict[str, Any]]:
        rows = [r for (t, _), r in self.task_sources.items() if t == task_id]
        return sorted(rows, key=lambda r: (r["search_rank"] is None, r["search_rank"] or 0,
                                           r["url_hash"]))

    def events_for(self, job_id: uuid.UUID) -> list[dict[str, Any]]:
        return [e for e in self.events if e["job_id"] == job_id]

    def evidence_for(self, task_id: uuid.UUID) -> list[dict[str, Any]]:
        return [e for e in self.evidence if e["task_id"] == task_id]

    @staticmethod
    def evidence_key(e: dict[str, Any]) -> tuple[uuid.UUID, uuid.UUID, str]:
        return (e["job_id"], e["source_id"], e["passage_hash"])

    def cite(self, evidence: dict[str, Any]) -> None:
        """Simulate a report revision citing this evidence row (claim_evidence)."""
        self.cited.add(self.evidence_key(evidence))

    # ------------------------------------------------------------ internals

    async def _enter(self, name: str) -> None:
        assert not self.in_tx, "nested store call"
        self.calls.append(name)
        self.in_tx = True
        await asyncio.sleep(0)
        if self.fail_on == name:
            self.in_tx = False
            raise RuntimeError(f"injected failure in {name}")

    def _exit(self) -> None:
        self.in_tx = False

    def _append_events(self, events_state: list[dict[str, Any]], job_id: uuid.UUID,
                       rows: Sequence[EventRow]) -> None:
        keys = {(e["job_id"], e["key"]) for e in events_state}
        for row in rows:
            assert len(row.idempotency_key) <= 200 and len(row.event_type) <= 64
            if (job_id, row.idempotency_key) in keys:
                continue                                    # ON CONFLICT DO NOTHING
            keys.add((job_id, row.idempotency_key))
            events_state.append({"seq": len(events_state) + 1, "job_id": job_id,
                                 "type": row.event_type, "key": row.idempotency_key,
                                 "payload": copy.deepcopy(row.payload),
                                 "agent": row.agent_name})

    def _running(self, ctx: TaskContext) -> FakeTask:
        task = self.tasks[ctx.task_id]
        if (task.status is not TaskStatus.RUNNING or not task.result_summary
                or task.result_summary.get("execution") != ctx.execution):
            raise ExecutionSupersededError("superseded")
        return task

    # ------------------------------------------------------------ protocol

    async def begin_execution(self, owner_id: uuid.UUID, task_id: uuid.UUID, *, rerun: bool,
                              now: datetime, events_for: EventsFor) -> TaskContext | TaskReport:
        await self._enter("begin_execution")
        try:
            task = self.tasks.get(task_id)
            if task is None or self.jobs.get(task.job_id) != owner_id:
                raise TaskNotFoundError("task_not_found")
            summary = dict(task.result_summary or {})
            last = int(summary.get("execution", 0))
            if task.status is TaskStatus.SKIPPED:
                raise TaskNotRunnableError("task_skipped")
            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED) and not rerun:
                return TaskReport.from_summary(task.id, task.status, summary)
            resume = task.status is TaskStatus.RUNNING and not rerun and last > 0
            base = TaskContext(owner_id, task.job_id, task.id, task.question, task.iteration,
                               last if resume else last + 1, resume,
                               bool(summary.get("searched")) if resume else False)
            if resume:
                rows = tuple(CandidateRow(
                    rank=r["search_rank"], url=r["url"], url_hash=r["url_hash"],
                    provider=r["provider"], search_query=r["search_query"],
                    status=r["status"], reason=r["reason"]) for r in self.rows_for(task.id))
                ctx = dataclasses.replace(base, candidates=rows)
                events = list(self.events)
                self._append_events(events, task.job_id, events_for(ctx))
                self.events = events
                return ctx
            # cited evidence can never be deleted (claim_evidence NO ACTION FK)
            if any(self.evidence_key(e) in self.cited for e in self.evidence_for(task.id)):
                raise TaskNotRunnableError("evidence_cited")
            # new execution: drop the previous links (evidence cascades)
            self.task_sources = {k: v for k, v in self.task_sources.items() if k[0] != task.id}
            self.evidence = [e for e in self.evidence if e["task_id"] != task.id]
            task.status = TaskStatus.RUNNING
            task.result_summary = {"execution": base.execution, "state": "running",
                                   "searched": False}
            task.error = None
            task.started_at, task.completed_at = now, None
            events = list(self.events)
            self._append_events(events, task.job_id, events_for(base))
            self.events = events
            return base
        finally:
            self._exit()

    async def record_candidates(self, ctx: TaskContext, rows: Sequence[CandidateRow],
                                events: Sequence[EventRow]) -> None:
        await self._enter("record_candidates")
        try:
            task = self._running(ctx)
            staged = dict(self.task_sources)
            for row in rows:
                assert row.rank is None or row.rank >= 1
                assert len(row.url_hash) == 64
                assert row.reason is None or len(row.reason) <= 64
                staged.setdefault((task.id, row.url_hash), {     # ON CONFLICT DO NOTHING
                    "job_id": task.job_id, "url": row.url, "url_hash": row.url_hash,
                    "provider": row.provider, "search_query": row.search_query,
                    "search_rank": row.rank, "status": row.status, "reason": row.reason,
                    "source_id": None, "relevance_raw": None, "evidence_count": 0})
            ev_state = list(self.events)
            self._append_events(ev_state, task.job_id, events)
            self.task_sources, self.events = staged, ev_state
            task.result_summary = {**(task.result_summary or {}), "searched": True}
        finally:
            self._exit()

    async def fresh_sources(self, url_hashes: Sequence[str], *,
                            not_before: datetime) -> dict[str, StoredSource]:
        await self._enter("fresh_sources")
        try:
            out = {}
            for h in url_hashes:
                s = self.sources.get(h)
                if s and s["retrieved_at"] >= not_before and s["content_text"] is not None:
                    out[h] = StoredSource(s["id"], h, s["retrieved_at"], s["content_text"],
                                          s["content_hash"], s["title"], s["publication_date"],
                                          copy.deepcopy(s["fetch_metadata"]))
            return out
        finally:
            self._exit()

    async def finish_execution(self, ctx: TaskContext, *, now: datetime, status: TaskStatus,
                               error: dict[str, Any] | None, sources: Sequence[SourceRow],
                               outcomes: Sequence[OutcomeRow], evidence: Sequence[EvidenceRow],
                               summary_after: SummaryAfter,
                               events_after: EventsAfter) -> FinishResult:
        await self._enter("finish_execution")
        try:
            task = self._running(ctx)
            src_state = copy.deepcopy(self.sources)
            order: list[str] = []
            for row in sorted(sources, key=lambda r: r.url_hash):   # v6 lock order, 1 row each
                order.append(row.url_hash)
                existing = src_state.get(row.url_hash)
                values = dataclasses.asdict(row)
                values["id"] = existing["id"] if existing else uuid.uuid4()
                assert len(values["content_text"]) <= 500_000
                src_state[row.url_hash] = values
            ts_state = copy.deepcopy(self.task_sources)
            for o in outcomes:
                link = ts_state.get((task.id, o.url_hash))
                assert link is not None, "outcome for an unknown candidate"
                source_id = src_state[o.source_url_hash]["id"] if o.source_url_hash else None
                if o.status in LINKED and source_id is None:
                    raise AssertionError("fetched/cached require a source")
                link.update(status=o.status, reason=o.reason, relevance_raw=o.relevance_raw,
                            source_id=source_id)
            linked_ids = [r["source_id"] for (t, _), r in ts_state.items()
                          if t == task.id and r["source_id"] is not None]
            assert len(linked_ids) == len(set(linked_ids)), "UNIQUE(task, job, source)"
            ev_rows = list(self.evidence)
            existing_keys = {(e["job_id"], e["source_id"], e["passage_hash"]) for e in ev_rows}
            inserted: dict[str, int] = {}
            shared: list[str] = []
            for e in evidence:
                link = ts_state.get((task.id, e.task_source_url_hash))
                if link is None or link["status"] not in LINKED:
                    raise EvidenceLinkError("evidence_link_not_fetched")
                k = (task.job_id, link["source_id"], e.passage_hash)
                assert 0 <= e.relevance_score <= 1
                if k in existing_keys:                           # DO NOTHING
                    shared.append(e.passage_hash)
                    continue
                existing_keys.add(k)
                ev_rows.append({"job_id": task.job_id, "task_id": task.id,
                                "source_id": link["source_id"], "passage": e.passage,
                                "passage_hash": e.passage_hash,
                                "relevance_score": e.relevance_score,
                                "ranking_score": e.ranking_score,
                                "ranking_method": e.ranking_method,
                                "extraction_metadata": copy.deepcopy(e.extraction_metadata)})
                inserted[e.task_source_url_hash] = inserted.get(e.task_source_url_hash, 0) + 1
            for (t, h), link in ts_state.items():
                if t == task.id:
                    link["evidence_count"] = inserted.get(h, 0)
            result = FinishResult(inserted, tuple(shared))
            ev_state = list(self.events)
            self._append_events(ev_state, task.job_id, events_after(result))
            summary = summary_after(result)
            # commit
            self.sources, self.task_sources, self.evidence, self.events = (
                src_state, ts_state, ev_rows, ev_state)
            self.upsert_order.extend(order)
            task.status, task.error, task.completed_at = status, error, now
            task.result_summary = summary
            return result
        finally:
            self._exit()


# ====================================================================== scripted fetcher


@dataclass
class Script:
    """What fetching one URL does. ``gate``: wait for it before answering. ``hang``: never
    answers (until cancelled)."""

    result: FetchResult | FetchFailure | BaseException
    gate: asyncio.Event | None = None
    hang: bool = False


class ScriptedFetcher:
    def __init__(self, scripts: dict[str, Script], *, store: FakeStore | None = None) -> None:
        self.scripts = scripts
        self.store = store
        self.started: list[str] = []
        self.finished: list[str] = []
        self.cancelled: list[str] = []
        self.active = 0
        self.peak = 0
        self.tx_during_fetch: list[str] = []

    async def fetch(self, url: str) -> FetchResult | FetchFailure:
        if self.store is not None and self.store.in_tx:
            self.tx_during_fetch.append(url)
        self.started.append(url)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            script = self.scripts.get(url) or Script(FetchFailure(url,
                                                                  FetchFailureReason.DNS_FAILURE))
            if script.hang:
                await asyncio.Event().wait()
            if script.gate is not None:
                await script.gate.wait()
            await asyncio.sleep(0)
            if isinstance(script.result, BaseException):
                raise script.result
            self.finished.append(url)
            if isinstance(script.result, FetchResult):
                return dataclasses.replace(script.result, url=url)
            return script.result
        except asyncio.CancelledError:
            self.cancelled.append(url)
            raise
        finally:
            self.active -= 1
