"""SearchService: pacing under concurrency, bounded retries, deadlines, cancellation, sanitised
errors and logs. Deterministic: a manual clock whose sleep advances time instantly, except for the
few tests that need a real deadline (tens of milliseconds)."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import pytest

from proofloom.core.config import SearchSettings
from proofloom.search.errors import (
    SearchBusyError,
    SearchClosedError,
    SearchConfigError,
    SearchError,
    SearchProviderError,
    SearchQueryError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.service import SearchService, query_fingerprint
from tests.unit.search_fakes import (  # noqa: F401  (fixture)
    ManualClock,
    ScriptedProvider,
    hits,
    no_external_dns,
)

pytestmark = pytest.mark.usefixtures("no_external_dns")

OK = hits("https://a.example/", "http://127.0.0.1/", "https://b.example/")


def make(provider: ScriptedProvider, clock: ManualClock | None = None,
         **overrides: Any) -> SearchService:
    base: dict[str, Any] = {"min_interval_seconds": 0.0, "retry_backoff_seconds": 1.0,
                            "max_retries": 2, "timeout_seconds": 5.0}
    base.update(overrides)
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs = {"clock": clock.now, "sleep": clock.sleep}
    return SearchService(provider, SearchSettings(**base), allowed_ports=[80, 443], **kwargs)


# ---------------------------------------------------------------- success path


async def test_success_normalises_query_and_hits() -> None:
    provider = ScriptedProvider([OK])
    service = make(provider, max_results=7)
    response = await service.search("  !g solar   panels ")
    assert provider.calls == [("solar panels", 7)]
    assert response.query == "solar panels" and response.provider == "fake"
    assert [h.url for h in response.hits] == ["https://a.example/", "https://b.example/"]
    assert [(r.provider_rank, r.reason) for r in response.rejected] == [(2, "blocked_address")]
    assert response.attempts == 1


async def test_query_error_raised_before_any_provider_call() -> None:
    provider = ScriptedProvider([OK])
    with pytest.raises(SearchQueryError):
        await make(provider).search("!g")
    assert provider.calls == []


# ---------------------------------------------------------------- retries


@pytest.mark.parametrize("error", [
    SearchTimeoutError("timeout"),
    SearchRateLimitedError("rate_limited", status=429),
    SearchUnavailableError("connect_failed"),
    SearchProviderError("http_5xx", status=503, retryable=True),
])
async def test_retryable_error_then_success(error: SearchError) -> None:
    clock = ManualClock()
    provider = ScriptedProvider([error, OK])
    response = await make(provider, clock).search("q")
    assert response.attempts == 2 and len(provider.calls) == 2
    assert clock.sleeps == [1.0]


async def test_backoff_doubles_and_retries_are_bounded() -> None:
    clock = ManualClock()
    provider = ScriptedProvider([SearchRateLimitedError("rate_limited")])
    with pytest.raises(SearchRateLimitedError):
        await make(provider, clock, max_retries=2, retry_backoff_seconds=1.5).search("q")
    assert len(provider.calls) == 3
    assert clock.sleeps == [1.5, 3.0]


async def test_zero_retries_means_one_attempt() -> None:
    provider = ScriptedProvider([SearchUnavailableError("connect_failed")])
    with pytest.raises(SearchUnavailableError):
        await make(provider, max_retries=0).search("q")
    assert len(provider.calls) == 1


@pytest.mark.parametrize("error", [
    SearchConfigError("json_format_disabled", status=403),
    SearchProviderError("invalid_payload"),
    SearchProviderError("redirect", status=302),
    SearchProviderError("http_error", status=404),
    SearchBusyError("provider_busy"),
    SearchClosedError("closed"),
    SearchUnavailableError("provider_not_installed", retryable=False),
])
async def test_non_retryable_errors_are_raised_immediately(error: SearchError) -> None:
    provider = ScriptedProvider([error, OK])
    with pytest.raises(type(error)) as info:
        await make(provider).search("q")
    assert info.value is error and len(provider.calls) == 1


async def test_unexpected_provider_exception_is_sanitised() -> None:
    provider = ScriptedProvider([RuntimeError("leaked secret-topic http://10.0.0.1/x")])
    with pytest.raises(SearchProviderError) as info:
        await make(provider).search("secret-topic")
    err = info.value
    assert err.reason == "provider_error" and not err.retryable
    assert "secret" not in str(err) and "10.0.0.1" not in repr(err)
    assert err.__cause__ is None and err.__suppress_context__
    assert len(provider.calls) == 1


async def test_invalid_payload_type() -> None:
    provider = ScriptedProvider([lambda: {"results": []}])
    with pytest.raises(SearchProviderError, match="invalid_payload"):
        await make(provider).search("q")


# ---------------------------------------------------------------- deadlines


async def test_attempt_deadline_retryable_provider() -> None:
    provider = ScriptedProvider([OK], hang=True, timeouts_retryable=True)
    service = make(provider, timeout_seconds=0.02, max_retries=2, retry_backoff_seconds=0.0)
    with pytest.raises(SearchTimeoutError) as info:
        await service.search("q")
    assert info.value.retryable and len(provider.calls) == 3


async def test_attempt_deadline_not_retried_when_worker_keeps_running() -> None:
    provider = ScriptedProvider([OK], hang=True, timeouts_retryable=False)
    service = make(provider, timeout_seconds=0.02, max_retries=2)
    with pytest.raises(SearchTimeoutError) as info:
        await service.search("q")
    assert not info.value.retryable and len(provider.calls) == 1


async def test_provider_raised_timeouterror_is_a_retryable_timeout() -> None:
    clock = ManualClock()
    provider = ScriptedProvider([TimeoutError("inner"), OK], timeouts_retryable=False)
    response = await make(provider, clock).search("q")
    assert response.attempts == 2


async def test_deadline_bounds_wall_clock() -> None:
    provider = ScriptedProvider([OK], hang=True)
    service = make(provider, timeout_seconds=0.05, max_retries=0)
    started = time.perf_counter()
    with pytest.raises(SearchTimeoutError):
        await service.search("q")
    assert time.perf_counter() - started < 1.0


# ---------------------------------------------------------------- cancellation


async def test_cancellation_during_attempt_propagates_without_retry() -> None:
    provider = ScriptedProvider([OK], hang=True)
    task = asyncio.create_task(make(provider).search("q"))
    await provider.called.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(provider.calls) == 1 and provider.active == 0


async def test_cancellation_during_backoff_propagates() -> None:
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"), OK])
    service = make(provider, retry_backoff_seconds=10.0)
    task = asyncio.create_task(service.search("q"))
    await asyncio.sleep(0.05)
    assert len(provider.calls) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(provider.calls) == 1


async def test_cancelled_waiter_does_not_consume_a_start_slot() -> None:
    clock = ManualClock()
    gate = asyncio.Event()

    sleeping = asyncio.Event()

    async def blocked_sleep(dt: float) -> None:
        clock.sleeps.append(dt)
        sleeping.set()
        await gate.wait()
        clock.t += dt

    provider = ScriptedProvider([OK], clock=clock.now)
    service = SearchService(provider, SearchSettings(min_interval_seconds=2.0),
                            allowed_ports=[80, 443], clock=clock.now, sleep=blocked_sleep)
    await service.search("first")
    waiter = asyncio.create_task(service.search("second"))
    await sleeping.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert provider.starts == [1000.0]
    assert service._last_start == 1000.0            # the cancelled waiter took no slot
    assert not service._start_lock.locked()


# ---------------------------------------------------------------- pacing


async def test_min_interval_between_starts_under_concurrency() -> None:
    clock = ManualClock()
    provider = ScriptedProvider([OK], clock=clock.now)
    service = make(provider, clock, min_interval_seconds=2.0)
    await asyncio.gather(*(service.search(f"q{i}") for i in range(4)))
    assert provider.starts == [1000.0, 1002.0, 1004.0, 1006.0]
    assert [q for q, _ in provider.calls] == ["q0", "q1", "q2", "q3"]    # FIFO


async def test_retries_are_paced_too() -> None:
    clock = ManualClock()
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"), OK], clock=clock.now)
    service = make(provider, clock, min_interval_seconds=5.0, retry_backoff_seconds=1.0)
    await service.search("q")
    assert provider.starts == [1000.0, 1005.0]       # backoff 1 s, then 4 s more for the gap
    assert clock.sleeps == [1.0, 4.0]


async def test_min_interval_with_real_clock() -> None:
    provider = ScriptedProvider([OK], clock=time.monotonic)
    service = make(provider, min_interval_seconds=0.05)
    await asyncio.gather(*(service.search(f"q{i}") for i in range(3)))
    gaps = [b - a for a, b in zip(provider.starts, provider.starts[1:], strict=False)]
    assert all(g >= 0.05 - 1e-3 for g in gaps), gaps


async def test_no_interval_allows_concurrent_calls() -> None:
    provider = ScriptedProvider([lambda: asyncio.sleep(0.01, result=OK)])
    service = make(provider)
    await asyncio.gather(*(service.search(f"q{i}") for i in range(3)))
    assert provider.peak == 3


# ---------------------------------------------------------------- lifecycle and logs


async def test_close_is_idempotent_and_blocks_new_searches() -> None:
    provider = ScriptedProvider([OK])
    service = make(provider)
    await service.aclose()
    await service.aclose()
    assert provider.closed and service.closed
    with pytest.raises(SearchClosedError):
        await service.search("q")
    assert provider.calls == []


async def test_close_during_backoff_stops_retrying() -> None:
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"), OK])
    service = make(provider, retry_backoff_seconds=0.3)
    task = asyncio.create_task(service.search("q"))
    await asyncio.sleep(0.05)                          # first attempt failed; now in backoff
    assert len(provider.calls) == 1 and not task.done()
    await service.aclose()
    with pytest.raises(SearchClosedError):
        await task
    assert len(provider.calls) == 1


async def test_close_during_attempt_reraises_the_real_error_without_retry() -> None:
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"), OK])
    service = make(provider, retry_backoff_seconds=0.0)
    task = asyncio.create_task(service.search("q"))
    await provider.called.wait()
    await service.aclose()                             # before the failing attempt returns
    with pytest.raises(SearchUnavailableError):
        await task
    assert len(provider.calls) == 1


async def test_logs_never_contain_query_or_urls(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="proofloom.search")
    provider = ScriptedProvider([SearchUnavailableError("connect_failed"),
                                 hits("https://secret-host.example/private-path")])
    await make(provider, ManualClock()).search("confidential merger topic")
    assert caplog.records
    for record in caplog.records:
        dumped = repr(record.__dict__) + record.getMessage()
        assert "confidential" not in dumped and "merger" not in dumped
        assert "secret-host" not in dumped and "private-path" not in dumped
    ok = [r for r in caplog.records if r.getMessage() == "search ok"][0]
    assert ok.query_sha == query_fingerprint("confidential merger topic")
    assert (ok.attempts, ok.hits) == (2, 1)
