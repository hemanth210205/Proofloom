"""TaskAcquisition: one research task's question → search → candidates → fetch/cache → extract →
quality → evidence → persisted outcome. No LLM calls.

Executions
    ``begin_execution`` (store.py) decides whether this run is a NEW execution (number ``n``) or
    the RETRY of an interrupted one (same ``n``). A retry reuses the candidates already recorded
    for ``n`` (no second search), and every event key is ``{task}:x{n}:{slot}`` with outcome-
    independent slots (events.py), written atomically with the facts they describe. So retrying
    an execution cannot duplicate or contradict its events; a deliberate ``rerun=True`` starts
    ``n + 1`` with fresh keys.

Transactions (D8)
    No transaction spans network I/O: begin (tx) → search (network) → record candidates (tx) →
    cache lookup (tx) → fetch/extract (network, child tasks) → evidence selection (CPU) →
    finish (ONE tx: sources upsert, outcomes, evidence, events, task status).

Scheduling (D4), in rank order
    * A cached, still-valid source counts as a success without a network attempt.
    * A network fetch is STARTED only while ``successes < max_sources_per_task``,
      ``attempts < max_fetches_per_task`` and fewer than ``fetch.concurrency`` are in flight.
      Once the attempt limit is reached no fetch is ever started again (later cached candidates
      may still be used); untried candidates stay CANDIDATE.
    * Completions are consumed one at a time, strictly in rank order (wait for the lowest-ranked
      in-flight fetch, then refill; a faster higher-ranked result waits its turn). So which
      candidates are attempted,
      and everything persisted, is a deterministic function of the per-candidate outcomes, never
      of completion timing. The cost is head-of-line waiting, bounded by the fetch timeout.
    * In-flight fetches that complete after the success limit was reached are kept as sources,
      but the KEPT set is always the first ``max_sources_per_task`` successes BY RANK; the others
      become ``REJECTED reason=source_limit``. Persistence is in rank order.

Deadline (D5)
    The whole run shares one absolute deadline (``max_task_seconds``). If it expires during the
    fetch phase: results already completed are collected, outstanding child tasks are cancelled
    AND awaited, the expired timeout context is left, and only then is the partial (COMPLETED,
    ``partial=true``) or failed (``FAILED reason=task_deadline``) outcome persisted in a fresh,
    short transaction. Cancelled in-flight candidates become ``FAILED reason=task_deadline``;
    never-started ones stay CANDIDATE. Outer cancellation is never swallowed: children are
    cancelled and awaited, nothing is persisted, and the task stays RUNNING (resumable).
    Extraction runs in a worker thread (extract_async), which cannot be interrupted; it is
    bounded by the fetch size limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from proofloom.core.config import EvidenceSettings, FetchSettings, LimitSettings
from proofloom.database.models.enums import TaskSourceStatus, TaskStatus
from proofloom.research import events as ev
from proofloom.research.mapping import (
    SOURCE_LIMIT,
    TASK_DEADLINE,
    evidence_row,
    extraction_failure_outcome,
    fetch_failure_outcome,
    rebuild_document,
    source_row,
)
from proofloom.research.store import AcquisitionStore
from proofloom.research.types import (
    CandidateRow,
    EventRow,
    FinishResult,
    OutcomeRow,
    SourceRow,
    StoredSource,
    TaskContext,
    TaskReport,
)
from proofloom.search.errors import SearchError
from proofloom.search.normalize import merge_responses
from proofloom.search.service import SearchService
from proofloom.search.types import SearchResponse
from proofloom.tools.evidence import select_evidence
from proofloom.tools.extract import ExtractedDocument, ExtractionFailure, extract_async
from proofloom.tools.fetcher import FetchFailure, FetchResult
from proofloom.tools.quality import assess_quality
from proofloom.tools.scheduling import TicketError, TransportClosedError
from proofloom.tools.urls import redact_url

logger = logging.getLogger(__name__)

INTERNAL_ERROR = "internal_error"


class Fetcher(Protocol):
    async def fetch(self, url: str) -> FetchResult | FetchFailure: ...


Extractor = Callable[..., Awaitable[ExtractedDocument | ExtractionFailure]]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def rejected_url_hash(url: str) -> str:
    """Hash for a search-REJECTED hit (no canonical form exists). ``raw:`` keeps it in a
    namespace that can never equal a real ``url_hash``."""
    return hashlib.sha256(("raw:" + url).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- attempt results


@dataclass(frozen=True, slots=True)
class Fetched:
    cand: CandidateRow
    doc: ExtractedDocument
    row: SourceRow


@dataclass(frozen=True, slots=True)
class Cached:
    cand: CandidateRow
    doc: ExtractedDocument
    stored: StoredSource


@dataclass(frozen=True, slots=True)
class Failed:
    cand: CandidateRow
    status: TaskSourceStatus
    reason: str


Attempt = Fetched | Cached | Failed


@dataclass(frozen=True, slots=True)
class AcquireResult:
    results: dict[int, Attempt]          # by rank; ranks absent = never tried (CANDIDATE)
    timed_out: bool
    network_attempts: int


@dataclass(frozen=True, slots=True)
class _SearchOutcome:
    rows: list[CandidateRow]
    responses: list[SearchResponse]
    failed_queries: int


class TaskAcquisition:
    def __init__(self, store: AcquisitionStore, search: SearchService, fetcher: Fetcher, *,
                 fetch: FetchSettings, evidence: EvidenceSettings, limits: LimitSettings,
                 deadline_seconds: float | None = None,
                 clock: Callable[[], datetime] = _utcnow,
                 extractor: Extractor = extract_async) -> None:
        self.store = store
        self.search = search
        self.fetcher = fetcher
        self.fetch_settings = fetch
        self.evidence_settings = evidence
        self.max_sources = limits.max_sources_per_task
        self.max_attempts = limits.max_fetches_per_task
        self.concurrency = fetch.concurrency
        self.deadline_seconds = (deadline_seconds if deadline_seconds is not None
                                 else float(limits.max_task_seconds))
        self.clock = clock
        self.extractor = extractor

    # ================================================================== public

    async def run(self, owner_id: uuid.UUID, task_id: uuid.UUID, *,
                  queries: Sequence[str] | None = None, rerun: bool = False) -> TaskReport:
        began = await self.store.begin_execution(
            owner_id, task_id, rerun=rerun, now=self.clock(),
            events_for=lambda c: [ev.task_started(c)])
        if isinstance(began, TaskReport):
            return began
        ctx = began
        deadline = asyncio.get_running_loop().time() + self.deadline_seconds
        query_list = list(queries) if queries else [ctx.question]

        candidates = list(ctx.candidates)
        if not ctx.searched:
            searched = await self._search(query_list, deadline)
            if isinstance(searched, str):
                return await self._finish(ctx, candidates, None, query_list, failure=searched)
            candidates = searched.rows
            provider = searched.responses[0].provider
            await self.store.record_candidates(ctx, candidates, [ev.search_completed(
                ctx, queries=[r.query for r in searched.responses], provider=provider,
                hits=sum(1 for c in candidates if c.rank is not None),
                rejected=sum(1 for c in candidates if c.rank is None),
                failed_queries=searched.failed_queries)])

        to_try = sorted((c for c in candidates
                         if c.status is TaskSourceStatus.CANDIDATE and c.rank is not None),
                        key=lambda c: c.rank or 0)
        fresh: dict[str, StoredSource] = {}
        ttl = self.fetch_settings.cache_ttl_hours
        if ttl > 0 and to_try:
            fresh = await self.store.fresh_sources(
                [c.url_hash for c in to_try], not_before=self.clock() - timedelta(hours=ttl))
        acquired = await self.acquire(to_try, fresh, deadline)
        return await self._finish(ctx, candidates, acquired, query_list)

    # ================================================================== search

    async def _search(self, queries: list[str], deadline: float) -> _SearchOutcome | str:
        responses: list[SearchResponse] = []
        failed = 0
        last_reason = "error"
        try:
            async with asyncio.timeout_at(deadline):
                for query in queries:
                    try:
                        responses.append(await self.search.search(query))
                    except SearchError as exc:
                        failed += 1
                        last_reason = exc.reason
                        if exc.reason == "blocked_challenge":
                            break
        except TimeoutError:
            return TASK_DEADLINE
        if not responses:
            return f"search_{last_reason}"[:64]
        merged = merge_responses(responses, max_results=self.search.settings.max_results)
        query_of: dict[str, str] = {}
        for response in responses:
            for hit in response.hits:
                query_of.setdefault(hit.url_hash, response.query)
        rows = [CandidateRow(rank=h.rank, url=h.url, url_hash=h.url_hash, provider=h.provider,
                             search_query=query_of[h.url_hash]) for h in merged]
        seen = {r.url_hash for r in rows}
        for response in responses:
            for rej in response.rejected:
                if rej.reason == "duplicate" or rej.url is None:
                    continue                    # represented by the kept row / unprintable
                digest = rejected_url_hash(rej.url)
                if digest in seen:
                    continue
                seen.add(digest)
                rows.append(CandidateRow(rank=None, url=rej.url, url_hash=digest,
                                         provider=response.provider, search_query=response.query,
                                         status=TaskSourceStatus.REJECTED, reason=rej.reason))
        return _SearchOutcome(rows, responses, failed)

    # ================================================================== fetch phase

    async def _attempt(self, cand: CandidateRow) -> Attempt:
        result = await self.fetcher.fetch(cand.url)
        if isinstance(result, FetchFailure):
            status, reason = fetch_failure_outcome(result)
            return Failed(cand, status, reason)
        doc = await self.extractor(result, max_chars=self.fetch_settings.max_text_chars)
        if isinstance(doc, ExtractionFailure):
            status, reason = extraction_failure_outcome(doc)
            return Failed(cand, status, reason)
        now = self.clock()
        quality = assess_quality(doc, result, fetched_at=now)
        row = source_row(url=cand.url, url_hash=cand.url_hash, result=result, doc=doc,
                         quality=quality, retrieved_at=now)
        return Fetched(cand, doc, row)             # the response body is not retained

    @staticmethod
    def _harvest(task: asyncio.Task[Attempt], cand: CandidateRow) -> Attempt:
        """Result of a DONE, not-cancelled child. Shutdown errors propagate (the run aborts and
        the task stays RUNNING); any other bug becomes a per-candidate failure."""
        exc = task.exception()
        if exc is None:
            return task.result()
        if isinstance(exc, TransportClosedError | TicketError):
            raise exc
        logger.error("acquisition attempt raised", extra={
            "rank": cand.rank, "error_type": type(exc).__name__})
        return Failed(cand, TaskSourceStatus.FAILED, INTERNAL_ERROR)

    async def acquire(self, cands: Sequence[CandidateRow], fresh: dict[str, StoredSource],
                      deadline: float) -> AcquireResult:
        results: dict[int, Attempt] = {}
        running: dict[asyncio.Task[Attempt], CandidateRow] = {}
        successes = attempts = 0
        index = 0
        timed_out = False
        loop = asyncio.get_running_loop()

        def record(rank: int, attempt: Attempt) -> None:
            nonlocal successes
            results[rank] = attempt
            if not isinstance(attempt, Failed):
                successes += 1

        try:
            async with asyncio.timeout_at(deadline):
                while True:
                    while index < len(cands) and successes < self.max_sources:
                        cand = cands[index]
                        assert cand.rank is not None
                        stored = fresh.get(cand.url_hash)
                        doc = rebuild_document(stored) if stored is not None else None
                        if doc is not None and stored is not None:
                            record(cand.rank, Cached(cand, doc, stored))
                            index += 1
                            continue
                        if attempts >= self.max_attempts:
                            index += 1          # never fetched: stays CANDIDATE
                            continue
                        if len(running) >= self.concurrency:
                            break
                        if loop.time() >= deadline:     # never start work that cannot run
                            raise TimeoutError
                        task = asyncio.create_task(self._attempt(cand),
                                                   name=f"acquire-rank-{cand.rank}")
                        running[task] = cand
                        attempts += 1
                        index += 1
                    if not running:
                        break
                    # Consume exactly ONE completion per step: the lowest-ranked in-flight
                    # fetch, then refill. Every scheduling decision therefore depends only on
                    # outcomes already consumed in rank order, never on which fetch happened to
                    # finish first (a finished higher rank simply waits its turn).
                    head = min(running, key=lambda t: running[t].rank or 0)
                    await asyncio.wait({head})
                    cand = running.pop(head)
                    record(cand.rank or 0, self._harvest(head, cand))
        except TimeoutError:
            timed_out = True
        finally:
            outstanding = [t for t in running if not t.done()]
            for task in outstanding:
                task.cancel()
            if outstanding:
                await asyncio.gather(*outstanding, return_exceptions=True)
        # Only reached when nothing propagated: the timeout context has been exited and every
        # child is finished. Children done in the deadline instant keep their result.
        for task, cand in sorted(running.items(), key=lambda kv: kv[1].rank or 0):
            if task.cancelled():
                results[cand.rank or 0] = Failed(cand, TaskSourceStatus.FAILED, TASK_DEADLINE)
            else:
                record(cand.rank or 0, self._harvest(task, cand))
        return AcquireResult(results, timed_out, attempts)

    # ================================================================== finish

    async def _finish(self, ctx: TaskContext, candidates: list[CandidateRow],
                      acquired: AcquireResult | None, queries: list[str], *,
                      failure: str | None = None) -> TaskReport:
        results = acquired.results if acquired else {}
        timed_out = acquired.timed_out if acquired else failure == TASK_DEADLINE
        successes = [results[r] for r in sorted(results) if not isinstance(results[r], Failed)]
        kept = successes[:self.max_sources]
        extra = successes[self.max_sources:]

        outcomes: list[OutcomeRow] = []
        events: list[tuple[int, str, str | None, str]] = []   # rank, type, reason, url
        evidence = []
        selected = 0
        if kept:
            selection = select_evidence([a.doc for a in kept], question=ctx.question,
                                        search_query=" ".join(queries),
                                        settings=self.evidence_settings)
            for pos, attempt in enumerate(kept):
                outcome = selection.outcomes[pos]
                cand = attempt.cand
                if outcome.status is TaskSourceStatus.DUPLICATE:
                    status, etype = TaskSourceStatus.DUPLICATE, ev.SOURCE_DUPLICATE
                elif isinstance(attempt, Cached):
                    status, etype = TaskSourceStatus.CACHED, ev.SOURCE_CACHED
                else:
                    status, etype = TaskSourceStatus.FETCHED, ev.SOURCE_FETCHED
                outcomes.append(OutcomeRow(cand.url_hash, status, outcome.reason,
                                           outcome.relevance_raw, source_url_hash=cand.url_hash))
                events.append((cand.rank or 0, etype, outcome.reason, cand.url))
            for cand_ev in selection.candidates:
                attempt = kept[cand_ev.source_position]
                evidence.append(evidence_row(
                    cand_ev, task_source_url_hash=attempt.cand.url_hash,
                    source_content_hash=attempt.doc.content_hash))
            selected = len(selection.candidates)
        for attempt in extra:
            cand = attempt.cand
            outcomes.append(OutcomeRow(cand.url_hash, TaskSourceStatus.REJECTED, SOURCE_LIMIT,
                                       source_url_hash=cand.url_hash))
            events.append((cand.rank or 0, ev.SOURCE_REJECTED, SOURCE_LIMIT, cand.url))
        for rank in sorted(results):
            attempt = results[rank]
            if isinstance(attempt, Failed):
                outcomes.append(OutcomeRow(attempt.cand.url_hash, attempt.status, attempt.reason))
                etype = (ev.SOURCE_REJECTED if attempt.status is TaskSourceStatus.REJECTED
                         else ev.SOURCE_FAILED)
                events.append((rank, etype, attempt.reason, attempt.cand.url))
        sources = [a.row for a in kept + extra if isinstance(a, Fetched)]

        final_status = {o.url_hash: o.status for o in outcomes}
        counts: dict[str, int] = {}
        for cand in candidates:
            key = final_status.get(cand.url_hash, cand.status).value
            counts[key] = counts.get(key, 0) + 1
        counts[SOURCE_LIMIT] = len(extra)

        if failure is not None:
            status, reason = TaskStatus.FAILED, failure
        elif kept:
            status, reason = TaskStatus.COMPLETED, None
        elif timed_out:
            status, reason = TaskStatus.FAILED, TASK_DEADLINE
        elif not any(c.rank is not None for c in candidates):
            status, reason = TaskStatus.FAILED, "no_search_results"
        else:
            status, reason = TaskStatus.FAILED, "no_usable_sources"
        partial = bool(timed_out and kept)

        def build_report(fr: FinishResult) -> TaskReport:
            return TaskReport(task_id=ctx.task_id, execution=ctx.execution, status=status,
                              reason=reason, partial=partial, counts=counts,
                              evidence_inserted=sum(fr.inserted_evidence.values()),
                              shared_passages=len(fr.shared_passages))

        def summary_after(fr: FinishResult) -> dict:
            summary = build_report(fr).as_summary()
            summary["searched"] = True
            summary["shared_passage_hashes"] = list(fr.shared_passages)[:50]
            return summary

        def events_after(fr: FinishResult) -> list[EventRow]:
            out = [ev.source_event(ctx, event_type=etype, rank=rank, host=redact_url(url),
                                   reason=why)
                   for rank, etype, why, url in sorted(events, key=lambda e: e[0])]
            if kept:
                out.append(ev.evidence_selected(
                    ctx, selected=selected, inserted=sum(fr.inserted_evidence.values()),
                    shared=len(fr.shared_passages)))
            out.append(ev.task_finished(ctx, failed=status is TaskStatus.FAILED,
                                        summary=summary_after(fr)))
            return out

        error = {"reason": reason} if status is TaskStatus.FAILED else None
        fr = await self.store.finish_execution(
            ctx, now=self.clock(), status=status, error=error, sources=sources,
            outcomes=outcomes, evidence=evidence, summary_after=summary_after,
            events_after=events_after)
        report = build_report(fr)
        logger.info("task acquisition finished", extra={
            "task_id": str(ctx.task_id), "execution": ctx.execution, "status": status.value,
            "reason": reason, "partial": partial, "counts": counts,
            "evidence_inserted": report.evidence_inserted,
            "network_attempts": acquired.network_attempts if acquired else 0})
        return report
