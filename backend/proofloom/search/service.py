"""SearchService: query normalisation → paced, bounded provider attempts → validated hits.

* **Pacing.** Consecutive provider-call STARTS (retries included) are at least
  ``min_interval_seconds`` apart, also under concurrency: the start slot is taken under one
  ``asyncio.Lock`` (FIFO). Per process only, like ``max_concurrent_llm_calls``.
* **Deadline.** Each attempt runs under ``asyncio.timeout(timeout_seconds)``. Time spent waiting
  for a start slot or a backoff is not part of an attempt; the caller's task deadline bounds it.
* **Retries.** At most ``max_retries`` more attempts, only for errors with ``retryable=True``
  (timeouts, rate limits, connection failures, 5xx). Config, query, malformed-payload, busy and
  closed errors are never retried. A timeout at the service deadline is retryable only if the
  provider says so (``timeouts_retryable``; False for ddgs, whose worker thread keeps running).
* **Cancellation** always propagates and never counts as a failure.
* **Logs** carry the provider, ``query_sha`` (first 12 hex of sha256), the query length, counts,
  reason codes and timings. Never the query text or a URL.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Awaitable, Callable, Iterable

from proofloom.core.config import SearchSettings
from proofloom.search.base import SearchProvider
from proofloom.search.errors import (
    SearchClosedError,
    SearchError,
    SearchProviderError,
    SearchTimeoutError,
)
from proofloom.search.normalize import normalize_hits, normalize_query
from proofloom.search.types import SearchResponse

logger = logging.getLogger(__name__)

MAX_BACKOFF_SECONDS = 30.0


def query_fingerprint(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:12]


class SearchService:
    def __init__(self, provider: SearchProvider, settings: SearchSettings, *,
                 allowed_ports: Iterable[int],
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.provider = provider
        self.settings = settings
        self.allowed_ports = frozenset(allowed_ports)
        self._clock = clock
        self._sleep = sleep
        self._start_lock = asyncio.Lock()
        self._last_start: float | None = None
        self._closed = False

    async def __aenter__(self) -> SearchService:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    @property
    def closed(self) -> bool:
        return self._closed

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.provider.aclose()

    # ------------------------------------------------------------ public

    async def search(self, query: str) -> SearchResponse:
        if self._closed:
            raise SearchClosedError("closed")
        s = self.settings
        text = normalize_query(query, max_chars=s.max_query_chars)
        log = {"provider": self.provider.name, "query_sha": query_fingerprint(text),
               "query_chars": len(text)}
        started = self._clock()
        attempt = 0
        while True:
            attempt += 1
            try:
                raw = await self._attempt(text)
                break
            except SearchError as exc:
                retry = exc.retryable and attempt <= s.max_retries and not self._closed
                logger.warning("search attempt failed", extra={
                    **log, "attempt": attempt, "reason": exc.reason, "http_status": exc.status,
                    "will_retry": retry})
                if not retry:
                    raise
            delay = min(s.retry_backoff_seconds * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)
            if delay > 0:
                await self._sleep(delay)
        accepted, rejected = normalize_hits(
            raw, provider=self.provider.name, max_results=s.max_results,
            allowed_ports=self.allowed_ports, internal_hosts=self.provider.internal_hosts)
        elapsed = round(self._clock() - started, 3)
        logger.info("search ok", extra={
            **log, "attempts": attempt, "raw_hits": len(raw), "hits": len(accepted),
            "rejected": len(rejected), "elapsed_s": elapsed})
        return SearchResponse(query=text, provider=self.provider.name, hits=accepted,
                              rejected=rejected, attempts=attempt, elapsed_s=elapsed)

    # ------------------------------------------------------------ internals

    async def _take_start_slot(self) -> None:
        interval = self.settings.min_interval_seconds
        async with self._start_lock:
            if self._closed:
                raise SearchClosedError("closed")
            if self._last_start is not None:
                remaining = self._last_start + interval - self._clock()
                while remaining > 0:
                    await self._sleep(remaining)
                    remaining = self._last_start + interval - self._clock()
            if self._closed:
                raise SearchClosedError("closed")
            self._last_start = self._clock()

    async def _attempt(self, text: str) -> list:
        await self._take_start_slot()
        deadline = asyncio.timeout(self.settings.timeout_seconds)
        try:
            async with deadline:
                raw = await self.provider.search(text, max_results=self.settings.max_results)
        except SearchError:
            raise
        except TimeoutError:
            if deadline.expired():
                raise SearchTimeoutError(
                    "timeout", retryable=self.provider.timeouts_retryable) from None
            raise SearchTimeoutError("timeout") from None
        except Exception as exc:  # a provider bug must not leak its (possibly query-bearing) text
            logger.error("search provider raised unexpectedly", extra={
                "provider": self.provider.name, "error_type": type(exc).__name__})
            raise SearchProviderError("provider_error") from None
        if not isinstance(raw, list | tuple):
            raise SearchProviderError("invalid_payload")
        return list(raw)
