"""TaskAcquisition against FakeStore, a scripted search provider and a scripted fetcher (all
offline). Scheduling tests are made deterministic with per-URL gates."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from proofloom.core.config import EvidenceSettings, FetchSettings, LimitSettings, SearchSettings
from proofloom.database.models.enums import TaskSourceStatus, TaskStatus
from proofloom.research import events as ev
from proofloom.research.mapping import SOURCE_LIMIT, TASK_DEADLINE
from proofloom.research.pipeline import TaskAcquisition, rejected_url_hash
from proofloom.research.store import (
    ExecutionSupersededError,
    TaskNotFoundError,
    TaskNotRunnableError,
)
from proofloom.search.errors import (
    SearchProviderError,
    SearchRateLimitedError,
    SearchUnavailableError,
)
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.scheduling import TransportClosedError
from tests.unit.research_fakes import FakeStore, Script, ScriptedFetcher
from tests.unit.search_fakes import ScriptedProvider, no_external_dns  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_external_dns")

OWNER = uuid.uuid4()
QUESTION = "How did solar panel efficiency change in 2026?"
T0 = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)
S = TaskSourceStatus


def url(i: int) -> str:
    return f"https://site{i}.example/report"


def page(i: int, *, same_as: int | None = None) -> FetchResult:
    n = same_as if same_as is not None else i
    body = (f"Solar panel efficiency report {n}\n\nCommercial solar panel modules reached "
            f"{20 + n} percent efficiency in 2026, according to survey {n}.\n\n"
            f"Unrelated paragraph about gardening number {n}.").encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


class Clock:
    def __init__(self) -> None:
        self.t = T0

    def __call__(self) -> datetime:
        return self.t


def build(store: FakeStore, scripts: dict[str, Script], *, hits: list[Any] | None = None,
          provider: ScriptedProvider | None = None, max_sources: int = 5, max_fetches: int = 12,
          concurrency: int = 2, ttl: int = 168, deadline: float = 30.0,
          clock: Clock | None = None) -> tuple[TaskAcquisition, ScriptedFetcher,
                                               ScriptedProvider]:
    provider = provider or ScriptedProvider([[RawHit(u) for u in (hits or [])]])
    search = SearchService(provider, SearchSettings(min_interval_seconds=0.0, max_retries=0),
                           allowed_ports=[80, 443])
    fetcher = ScriptedFetcher(scripts, store=store)
    pipeline = TaskAcquisition(
        store, search, fetcher,
        fetch=FetchSettings(concurrency=concurrency, cache_ttl_hours=ttl),
        evidence=EvidenceSettings(),
        limits=LimitSettings(max_sources_per_task=max_sources, max_fetches_per_task=max_fetches),
        deadline_seconds=deadline, clock=clock or Clock())
    return pipeline, fetcher, provider


def ok_scripts(*ids: int) -> dict[str, Script]:
    return {url(i): Script(page(i)) for i in ids}


def statuses(store: FakeStore, task_id: uuid.UUID) -> list[tuple[int | None, S, str | None]]:
    return [(r["search_rank"], r["status"], r["reason"]) for r in store.rows_for(task_id)]


async def until(predicate: Any, *, steps: int = 2000) -> None:
    """Yield to the loop until ``predicate()`` holds; fail (never hang) after ``steps``."""
    for _ in range(steps):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


def assert_no_leftover_tasks() -> None:
    current = asyncio.current_task()
    leftovers = [t for t in asyncio.all_tasks() if t is not current and not t.done()
                 and t.get_name().startswith("acquire-")]
    assert leftovers == []


# ====================================================================== happy path


async def test_happy_path_persists_everything_in_rank_order() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, fetcher, _ = build(store, ok_scripts(1, 2, 3), hits=[url(1), url(2), url(3)])
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason, report.partial, report.execution) == (
        TaskStatus.COMPLETED, None, False, 1)
    assert statuses(store, task.id) == [(1, S.FETCHED, None), (2, S.FETCHED, None),
                                        (3, S.FETCHED, None)]
    assert report.evidence_inserted == len(store.evidence_for(task.id)) > 0
    assert store.calls == ["begin_execution", "record_candidates", "fresh_sources",
                           "finish_execution"]
    assert fetcher.tx_during_fetch == []                       # D8: no tx during network I/O
    types = [e["type"] for e in store.events_for(task.job_id)]
    assert types == [ev.TASK_STARTED, ev.SEARCH_COMPLETED, ev.SOURCE_FETCHED, ev.SOURCE_FETCHED,
                     ev.SOURCE_FETCHED, ev.EVIDENCE_SELECTED, ev.TASK_COMPLETED]
    keys = [e["key"] for e in store.events_for(task.job_id)]
    assert keys[0] == f"{task.id}:x1:task.started" and keys[-1] == f"{task.id}:x1:task.finished"
    assert f"{task.id}:x1:source:2" in keys
    stored = store.tasks[task.id]
    assert stored.status is TaskStatus.COMPLETED and stored.result_summary["execution"] == 1
    for e in store.evidence_for(task.id):                      # offsets valid on stored text
        src = next(s for s in store.sources.values() if s["id"] == e["source_id"])
        m = e["extraction_metadata"]
        assert src["content_text"][m["char_start"]:m["char_end"]] == e["passage"]
        assert m["source_content_hash"] == src["content_hash"]
    counts = {r["url_hash"]: r["evidence_count"] for r in store.rows_for(task.id)}
    assert sum(counts.values()) == report.evidence_inserted


async def test_search_rejected_hits_are_recorded_and_never_fetched() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    hits = [url(1), "http://127.0.0.1/admin", url(1) + "#dup", "file:///etc/passwd",
            "https://a.example/\x00", 42]
    pipeline, fetcher, _ = build(store, ok_scripts(1), hits=hits)
    await pipeline.run(OWNER, task.id)
    rows = store.rows_for(task.id)
    assert [(r["search_rank"], r["status"], r["reason"]) for r in rows] == [
        (1, S.FETCHED, None)] + sorted(
        [(None, S.REJECTED, "blocked_address"), (None, S.REJECTED, "unsupported_scheme")],
        key=lambda t: rejected_url_hash("http://127.0.0.1/admin" if t[2] == "blocked_address"
                                        else "file:///etc/passwd"))
    rejected = {r["url"]: r["url_hash"] for r in rows if r["status"] is S.REJECTED}
    assert rejected["http://127.0.0.1/admin"] == rejected_url_hash("http://127.0.0.1/admin")
    assert fetcher.started == [url(1)]


# ====================================================================== failures


async def test_search_failure_fails_the_task_without_candidates() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    provider = ScriptedProvider([SearchRateLimitedError("rate_limited")])
    pipeline, fetcher, _ = build(store, {}, provider=provider)
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason) == (TaskStatus.FAILED, "search_rate_limited")
    assert store.rows_for(task.id) == [] and fetcher.started == []
    assert [e["type"] for e in store.events_for(task.job_id)] == [ev.TASK_STARTED, ev.TASK_FAILED]
    assert store.tasks[task.id].error == {"reason": "search_rate_limited"}


async def test_blocked_challenge_stops_queries_and_never_becomes_no_search_results() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    provider = ScriptedProvider([
        SearchProviderError("blocked_challenge", status=202, retryable=False),
        [RawHit(url(1))],
    ])
    pipeline, fetcher, _ = build(store, {}, provider=provider)
    report = await pipeline.run(OWNER, task.id, queries=["q one", "q two"])
    assert (report.status, report.reason) == (TaskStatus.FAILED, "search_blocked_challenge")
    assert len(provider.calls) == 1
    assert store.rows_for(task.id) == [] and fetcher.started == []
    assert store.tasks[task.id].error == {"reason": "search_blocked_challenge"}


async def test_partial_search_failure_uses_the_queries_that_worked() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"), [RawHit(url(1))]])
    pipeline, _, _ = build(store, ok_scripts(1), provider=provider)
    report = await pipeline.run(OWNER, task.id, queries=["q one", "q two"])
    assert report.status is TaskStatus.COMPLETED
    search_ev = next(e for e in store.events_for(task.job_id) if e["type"] == ev.SEARCH_COMPLETED)
    assert search_ev["payload"]["failed_queries"] == 1


async def test_no_search_results() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, _, _ = build(store, {}, hits=[])
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason) == (TaskStatus.FAILED, "no_search_results")


async def test_every_candidate_failing_is_recorded_with_its_reason() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    empty = dataclasses.replace(page(4), body=b"   \n\n  ")
    scripts = {
        url(1): Script(FetchFailure(url(1), FetchFailureReason.HTTP_ERROR, 404)),
        url(2): Script(FetchFailure(url(2), FetchFailureReason.BLOCKED_ADDRESS)),
        url(3): Script(FetchFailure(url(3), FetchFailureReason.ROBOTS_DISALLOWED)),
        url(4): Script(empty),
        url(5): Script(ValueError("bug with secret text")),
    }
    pipeline, _, _ = build(store, scripts, hits=[url(i) for i in range(1, 6)])
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason) == (TaskStatus.FAILED, "no_usable_sources")
    assert statuses(store, task.id) == [
        (1, S.FAILED, "http_404"), (2, S.REJECTED, "blocked_address"),
        (3, S.REJECTED, "robots_disallowed"), (4, S.FAILED, "extraction_empty"),
        (5, S.FAILED, "internal_error")]
    assert store.evidence == [] and store.sources == {}
    types = [e["type"] for e in store.events_for(task.job_id)]
    assert types.count(ev.SOURCE_FAILED) == 3 and types.count(ev.SOURCE_REJECTED) == 2
    assert ev.EVIDENCE_SELECTED not in types


async def test_transport_shutdown_aborts_without_persisting() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(1): Script(TransportClosedError("closing")), url(2): Script(page(2))}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(1), url(2)])
    with pytest.raises(TransportClosedError):
        await pipeline.run(OWNER, task.id)
    assert "finish_execution" not in store.calls
    assert store.tasks[task.id].status is TaskStatus.RUNNING          # resumable
    assert fetcher.active == 0
    assert_no_leftover_tasks()


async def test_content_duplicate_is_marked_and_quotes_nothing() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(1): Script(page(1)), url(2): Script(page(2, same_as=1))}
    pipeline, _, _ = build(store, scripts, hits=[url(1), url(2)])
    await pipeline.run(OWNER, task.id)
    assert statuses(store, task.id) == [(1, S.FETCHED, None), (2, S.DUPLICATE, "duplicate_content")]
    dup = store.rows_for(task.id)[1]
    assert dup["source_id"] is not None and dup["evidence_count"] == 0
    assert {e["source_id"] for e in store.evidence_for(task.id)} == {
        store.rows_for(task.id)[0]["source_id"]}


# ====================================================================== cache


async def _seed_source(i: int, *, at: datetime) -> FakeStore:
    seed = FakeStore()
    t = seed.add_task(OWNER, QUESTION)
    clock = Clock()
    clock.t = at
    pipeline, _, _ = build(seed, ok_scripts(i), hits=[url(i)], clock=clock)
    await pipeline.run(OWNER, t.id)
    return seed


async def test_fresh_source_is_cached_and_rechunked_identically() -> None:
    seeded = await _seed_source(1, at=T0 - timedelta(hours=1))
    first_evidence = [(e["passage_hash"], e["extraction_metadata"]["chunk_id"])
                      for e in seeded.evidence]
    store = FakeStore(sources=seeded.sources)
    task = store.add_task(OWNER, QUESTION)
    pipeline, fetcher, _ = build(store, ok_scripts(1), hits=[url(1)])
    report = await pipeline.run(OWNER, task.id)
    assert report.status is TaskStatus.COMPLETED and fetcher.started == []
    assert statuses(store, task.id) == [(1, S.CACHED, None)]
    assert [(e["passage_hash"], e["extraction_metadata"]["chunk_id"])
            for e in store.evidence_for(task.id)] == first_evidence
    assert ev.SOURCE_CACHED in [e["type"] for e in store.events_for(task.job_id)]


@pytest.mark.parametrize("variant", ["stale", "purged", "no_layout", "ttl_zero"])
async def test_ineligible_cache_entries_are_refetched(variant: str) -> None:
    at = T0 - timedelta(hours=200) if variant == "stale" else T0 - timedelta(hours=1)
    seeded = await _seed_source(1, at=at)
    sources = seeded.sources
    (row,) = sources.values()
    if variant == "purged":
        row["content_text"] = None
    if variant == "no_layout":
        del row["fetch_metadata"]["block_layout"]
    store = FakeStore(sources=sources)
    task = store.add_task(OWNER, QUESTION)
    pipeline, fetcher, _ = build(store, ok_scripts(1), hits=[url(1)],
                                 ttl=0 if variant == "ttl_zero" else 168)
    await pipeline.run(OWNER, task.id)
    assert fetcher.started == [url(1)]
    assert statuses(store, task.id) == [(1, S.FETCHED, None)]
    assert ("fresh_sources" in store.calls) is (variant != "ttl_zero")
    assert store.sources[next(iter(store.sources))]["id"] == row["id"]     # upsert keeps id


# ====================================================================== scheduling boundaries


async def test_success_limit_stops_new_fetches_and_leaves_the_rest_as_candidates() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, fetcher, _ = build(store, ok_scripts(*range(1, 7)),
                                 hits=[url(i) for i in range(1, 7)], max_sources=2,
                                 concurrency=2)
    report = await pipeline.run(OWNER, task.id)
    # rank 1 succeeds (1/2) -> its slot is refilled with rank 3; rank 2 succeeds (2/2) -> limit:
    # nothing more starts; rank 3 (already in flight) succeeds -> source_limit (D4).
    assert fetcher.started == [url(1), url(2), url(3)]
    assert statuses(store, task.id) == [(1, S.FETCHED, None), (2, S.FETCHED, None),
                                        (3, S.REJECTED, SOURCE_LIMIT)] + [
        (i, S.CANDIDATE, None) for i in range(4, 7)]
    assert report.counts[S.CANDIDATE.value] == 3 and report.counts[SOURCE_LIMIT] == 1


async def test_in_flight_success_after_the_limit_is_source_limit_by_rank() -> None:
    """max_sources=1, concurrency=2: rank 2 finishes FIRST and reaches the limit; rank 1 (still
    in flight) then succeeds too. Kept = rank 1 (lower rank), rank 2 = source_limit."""
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    gate1, gate2 = asyncio.Event(), asyncio.Event()
    scripts = {url(1): Script(page(1), gate=gate1), url(2): Script(page(2), gate=gate2),
               url(3): Script(page(3))}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(1), url(2), url(3)], max_sources=1,
                                 concurrency=2)
    run = asyncio.create_task(pipeline.run(OWNER, task.id))
    await until(lambda: len(fetcher.started) >= 2)
    gate2.set()
    await until(lambda: url(2) in fetcher.finished)
    for _ in range(20):
        await asyncio.sleep(0)                                  # let the scheduler react
    assert fetcher.started == [url(1), url(2)]                  # no third fetch started
    gate1.set()
    report = await run
    assert statuses(store, task.id) == [(1, S.FETCHED, None), (2, S.REJECTED, SOURCE_LIMIT),
                                        (3, S.CANDIDATE, None)]
    limited = store.rows_for(task.id)[1]
    assert limited["source_id"] is not None and limited["evidence_count"] == 0
    assert len(store.sources) == 2                              # kept as a source
    assert report.counts[SOURCE_LIMIT] == 1
    assert {e["source_id"] for e in store.evidence_for(task.id)} == {
        store.rows_for(task.id)[0]["source_id"]}


async def test_attempt_limit_starts_no_more_fetches_but_cache_still_counts() -> None:
    seeded = await _seed_source(6, at=T0 - timedelta(hours=1))
    store = FakeStore(sources=seeded.sources)
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(i): Script(FetchFailure(url(i), FetchFailureReason.TIMEOUT))
               for i in range(1, 6)}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(i) for i in range(1, 8)],
                                 max_fetches=3, concurrency=2)
    report = await pipeline.run(OWNER, task.id)
    assert fetcher.started == [url(1), url(2), url(3)]          # exactly the attempt limit
    assert statuses(store, task.id) == [
        (1, S.FAILED, "timeout"), (2, S.FAILED, "timeout"), (3, S.FAILED, "timeout"),
        (4, S.CANDIDATE, None), (5, S.CANDIDATE, None), (6, S.CACHED, None),
        (7, S.CANDIDATE, None)]
    assert report.status is TaskStatus.COMPLETED


@pytest.mark.parametrize(("concurrency", "max_fetches"), [(1, 1), (2, 3), (4, 2), (4, 12)])
async def test_limits_hold_for_any_concurrency(concurrency: int, max_fetches: int) -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(i): Script(FetchFailure(url(i), FetchFailureReason.CONNECT_FAILED))
               for i in range(1, 11)}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(i) for i in range(1, 11)],
                                 max_fetches=max_fetches, concurrency=concurrency)
    await pipeline.run(OWNER, task.id)
    assert len(fetcher.started) == min(max_fetches, 10)
    assert fetcher.peak <= concurrency


async def test_failures_are_replaced_until_the_success_limit() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(1): Script(FetchFailure(url(1), FetchFailureReason.TIMEOUT)),
               **ok_scripts(2, 3, 4, 5)}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(i) for i in range(1, 6)],
                                 max_sources=2, concurrency=1)
    await pipeline.run(OWNER, task.id)
    assert fetcher.started == [url(1), url(2), url(3)]
    assert statuses(store, task.id)[:4] == [(1, S.FAILED, "timeout"), (2, S.FETCHED, None),
                                            (3, S.FETCHED, None), (4, S.CANDIDATE, None)]


@pytest.mark.parametrize("release_order", [(1, 2, 3, 4, 5), (5, 4, 3, 2, 1), (3, 1, 5, 2, 4)])
async def test_completion_order_never_changes_what_is_attempted_or_persisted(
    release_order: tuple[int, ...],
) -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    gates = {i: asyncio.Event() for i in range(1, 6)}
    scripts = {url(i): Script(page(i), gate=gates[i]) for i in range(1, 6)}
    scripts[url(2)] = Script(FetchFailure(url(2), FetchFailureReason.TIMEOUT), gate=gates[2])
    pipeline, fetcher, _ = build(store, scripts, hits=[url(i) for i in range(1, 7)],
                                 max_sources=2, concurrency=3)
    run = asyncio.create_task(pipeline.run(OWNER, task.id))
    for i in release_order:                        # finish fetches in a chosen order
        for _ in range(200):                       # bounded: a URL may never be started
            if url(i) in fetcher.started or run.done():
                break
            await asyncio.sleep(0)
        gates[i].set()
        for _ in range(10):
            await asyncio.sleep(0)
    for g in gates.values():
        g.set()
    await asyncio.wait_for(run, timeout=10)
    # Identical for every release order. Rank 1 ok (1/2) -> rank 4 starts; rank 2 fails ->
    # rank 5 starts; rank 3 ok (2/2) -> limit; ranks 4, 5 were in flight -> source_limit.
    assert fetcher.started == [url(i) for i in range(1, 6)]
    assert statuses(store, task.id) == [
        (1, S.FETCHED, None), (2, S.FAILED, "timeout"), (3, S.FETCHED, None),
        (4, S.REJECTED, SOURCE_LIMIT), (5, S.REJECTED, SOURCE_LIMIT), (6, S.CANDIDATE, None)]


async def test_runs_are_deterministic() -> None:
    async def once() -> tuple[Any, ...]:
        store = FakeStore()
        task = store.add_task(OWNER, QUESTION)
        scripts = {url(1): Script(FetchFailure(url(1), FetchFailureReason.TIMEOUT)),
                   **ok_scripts(2, 3, 4)}
        pipeline, _, _ = build(store, scripts, hits=[url(i) for i in range(1, 5)],
                               max_sources=2)
        report = await pipeline.run(OWNER, task.id)
        rows = [(r["search_rank"], r["status"], r["reason"], r["relevance_raw"],
                 r["evidence_count"]) for r in store.rows_for(task.id)]
        evs = [(e["type"], e["key"].split(":", 1)[1],
                {k: v for k, v in e["payload"].items() if k != "task_id"})
               for e in store.events_for(task.job_id)]
        evid = [(e["passage_hash"], e["relevance_score"]) for e in store.evidence_for(task.id)]
        return (dataclasses.replace(report, task_id=uuid.UUID(int=0)), rows, evs, evid)

    assert await once() == await once()


# ====================================================================== deadline


class AssertQuietStore(FakeStore):
    """Proves the final transaction starts only after every child has finished."""

    fetcher: ScriptedFetcher | None = None
    active_at_finish: int | None = None

    async def finish_execution(self, ctx, **kw):  # type: ignore[no-untyped-def, override]
        assert self.fetcher is not None
        self.active_at_finish = self.fetcher.active
        assert_no_leftover_tasks()
        return await super().finish_execution(ctx, **kw)


async def test_deadline_keeps_completed_results_and_cancels_the_rest() -> None:
    store = AssertQuietStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(1): Script(page(1)), url(2): Script(page(2), hang=True),
               url(3): Script(page(3), hang=True), **ok_scripts(4)}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(i) for i in range(1, 5)],
                                 concurrency=3, deadline=0.3)
    store.fetcher = fetcher
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.partial) == (TaskStatus.COMPLETED, True)
    assert statuses(store, task.id) == [(1, S.FETCHED, None), (2, S.FAILED, TASK_DEADLINE),
                                        (3, S.FAILED, TASK_DEADLINE), (4, S.FETCHED, None)]
    assert sorted(fetcher.cancelled) == [url(2), url(3)]
    assert store.active_at_finish == 0 and fetcher.active == 0
    assert store.calls[-1] == "finish_execution"
    finished = store.events_for(task.job_id)[-1]
    assert finished["type"] == ev.TASK_COMPLETED and finished["payload"]["partial"] is True
    assert_no_leftover_tasks()


async def test_deadline_with_no_success_fails_and_leaves_unstarted_candidates() -> None:
    store = AssertQuietStore()
    task = store.add_task(OWNER, QUESTION)
    scripts = {url(i): Script(page(i), hang=True) for i in range(1, 4)}
    pipeline, fetcher, _ = build(store, scripts, hits=[url(1), url(2), url(3)], concurrency=1,
                                 deadline=0.2)
    store.fetcher = fetcher
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason, report.partial) == (
        TaskStatus.FAILED, TASK_DEADLINE, False)
    assert statuses(store, task.id) == [(1, S.FAILED, TASK_DEADLINE), (2, S.CANDIDATE, None),
                                        (3, S.CANDIDATE, None)]
    assert fetcher.started == [url(1)] and store.active_at_finish == 0
    assert store.events_for(task.job_id)[-1]["type"] == ev.TASK_FAILED


async def test_deadline_during_search() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    provider = ScriptedProvider([[RawHit(url(1))]], hang=True)
    pipeline, fetcher, _ = build(store, ok_scripts(1), provider=provider, deadline=0.1)
    report = await pipeline.run(OWNER, task.id)
    assert (report.status, report.reason) == (TaskStatus.FAILED, TASK_DEADLINE)
    assert "record_candidates" not in store.calls and fetcher.started == []


async def test_outer_cancellation_cancels_children_persists_nothing_then_resumes() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    gate = asyncio.Event()
    scripts = {url(1): Script(page(1), gate=gate), url(2): Script(page(2), hang=True)}
    pipeline, fetcher, provider = build(store, scripts, hits=[url(1), url(2)], concurrency=2)
    run = asyncio.create_task(pipeline.run(OWNER, task.id))
    await until(lambda: len(fetcher.started) >= 2)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert sorted(fetcher.cancelled) == [url(1), url(2)] and fetcher.active == 0
    assert_no_leftover_tasks()
    assert "finish_execution" not in store.calls
    assert store.tasks[task.id].status is TaskStatus.RUNNING
    events_before = len(store.events)

    # resume the SAME execution: no second search, events written exactly once
    gate.set()
    scripts[url(2)] = Script(page(2))
    report = await pipeline.run(OWNER, task.id)
    assert report.execution == 1 and report.status is TaskStatus.COMPLETED
    assert len(provider.calls) == 1
    keys = [e["key"] for e in store.events_for(task.job_id)]
    assert len(keys) == len(set(keys))
    assert keys.count(f"{task.id}:x1:task.started") == 1
    assert len(store.events) > events_before


# ====================================================================== executions


async def test_finished_task_is_not_rerun_without_request() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, fetcher, provider = build(store, ok_scripts(1), hits=[url(1)])
    first = await pipeline.run(OWNER, task.id)
    n_events = len(store.events)
    again = await pipeline.run(OWNER, task.id)
    assert again.already_finished and again.execution == 1
    assert (again.status, again.counts, again.evidence_inserted) == (
        first.status, first.counts, first.evidence_inserted)
    assert len(store.events) == n_events and len(provider.calls) == 1
    assert fetcher.started == [url(1)]


async def test_rerun_is_a_new_execution_with_new_keys() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, _, provider = build(store, ok_scripts(1, 2), hits=[url(1), url(2)])
    await pipeline.run(OWNER, task.id)
    first_keys = {e["key"] for e in store.events_for(task.job_id)}
    report = await pipeline.run(OWNER, task.id, rerun=True)
    assert report.execution == 2 and not report.already_finished
    keys = [e["key"] for e in store.events_for(task.job_id)]
    assert len(keys) == len(set(keys)) == 2 * len(first_keys)
    assert all(":x1:" in k for k in first_keys)
    assert sum(":x2:" in k for k in keys) == len(first_keys)
    assert len(provider.calls) == 2
    # the previous execution's links/evidence were replaced, not accumulated
    assert len(store.rows_for(task.id)) == 2
    assert len(store.evidence_for(task.id)) == report.evidence_inserted


@pytest.mark.parametrize("crash_in", ["record_candidates", "finish_execution"])
async def test_retry_after_a_crash_reuses_the_execution_and_dedups_events(crash_in: str) -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, _, provider = build(store, ok_scripts(1, 2), hits=[url(1), url(2)])
    store.fail_on = crash_in
    with pytest.raises(RuntimeError, match="injected"):
        await pipeline.run(OWNER, task.id)
    assert store.tasks[task.id].status is TaskStatus.RUNNING
    store.fail_on = None
    report = await pipeline.run(OWNER, task.id)
    assert report.execution == 1 and report.status is TaskStatus.COMPLETED
    expected_searches = 2 if crash_in == "record_candidates" else 1
    assert len(provider.calls) == expected_searches
    keys = [e["key"] for e in store.events_for(task.job_id)]
    assert len(keys) == len(set(keys))
    types = [e["type"] for e in store.events_for(task.job_id)]
    assert types.count(ev.TASK_STARTED) == 1 and types.count(ev.SEARCH_COMPLETED) == 1
    assert types.count(ev.TASK_COMPLETED) == 1 and types.count(ev.SOURCE_FETCHED) == 2


async def test_stale_runner_cannot_overwrite_a_newer_execution() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)

    def hijack() -> list[RawHit]:
        store.tasks[task.id].result_summary = {"execution": 7, "state": "running"}
        return [RawHit(url(1))]

    provider = ScriptedProvider([hijack])
    pipeline, _, _ = build(store, ok_scripts(1), provider=provider)
    with pytest.raises(ExecutionSupersededError):
        await pipeline.run(OWNER, task.id)
    assert store.rows_for(task.id) == []


async def test_ownership_and_skipped() -> None:
    store = FakeStore()
    task = store.add_task(OWNER, QUESTION)
    pipeline, _, _ = build(store, ok_scripts(1), hits=[url(1)])
    with pytest.raises(TaskNotFoundError):
        await pipeline.run(uuid.uuid4(), task.id)
    with pytest.raises(TaskNotFoundError):
        await pipeline.run(OWNER, uuid.uuid4())
    store.tasks[task.id].status = TaskStatus.SKIPPED
    with pytest.raises(TaskNotRunnableError):
        await pipeline.run(OWNER, task.id)


# ====================================================================== cross-task passages (D6)


async def test_same_passage_from_two_tasks_of_one_job_is_stored_once() -> None:
    store = FakeStore()
    job = uuid.uuid4()
    a = store.add_task(OWNER, QUESTION, job_id=job)
    b = store.add_task(OWNER, QUESTION, job_id=job)
    pipeline, _, _ = build(store, ok_scripts(1), hits=[url(1)])
    first = await pipeline.run(OWNER, a.id)
    pipeline_b, _, _ = build(store, ok_scripts(1), hits=[url(1)])
    second = await pipeline_b.run(OWNER, b.id)
    assert first.evidence_inserted > 0
    assert second.evidence_inserted == 0 and second.shared_passages == first.evidence_inserted
    assert statuses(store, b.id) == [(1, S.CACHED, None)]
    assert store.rows_for(b.id)[0]["evidence_count"] == 0
    keys = [(e["job_id"], e["source_id"], e["passage_hash"]) for e in store.evidence]
    assert len(keys) == len(set(keys))
    summary = store.tasks[b.id].result_summary
    assert len(summary["shared_passage_hashes"]) == second.shared_passages


async def test_other_job_gets_its_own_evidence_for_a_shared_source() -> None:
    store = FakeStore()
    a = store.add_task(OWNER, QUESTION)
    b = store.add_task(OWNER, QUESTION)                        # different job
    for t in (a, b):
        pipeline, _, _ = build(store, ok_scripts(1), hits=[url(1)])
        await pipeline.run(OWNER, t.id)
    assert len(store.sources) == 1
    assert len(store.evidence_for(a.id)) == len(store.evidence_for(b.id)) > 0


# ====================================================================== no leaks


async def test_events_and_logs_carry_no_page_text_queries_or_full_urls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    store = FakeStore()
    task = store.add_task(OWNER, "confidential merger question about solar panel efficiency")
    scripts = {url(1): Script(page(1)), url(2): Script(FetchFailure(url(2),
                                                                    FetchFailureReason.TIMEOUT))}
    pipeline, _, _ = build(store, scripts, hits=[url(1), url(2)])
    await pipeline.run(OWNER, task.id)
    blob = repr([e["payload"] for e in store.events]) + "".join(
        repr(r.__dict__) + r.getMessage() for r in caplog.records)
    for leaked in ("percent efficiency", "gardening", "confidential", "merger", "/report"):
        assert leaked not in blob, leaked
    hosts = {e["payload"].get("host") for e in store.events if "host" in e["payload"]}
    assert hosts == {"https://site1.example", "https://site2.example"}
