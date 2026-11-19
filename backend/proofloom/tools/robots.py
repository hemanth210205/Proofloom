"""robots.txt policy (RFC 9309) on top of the SAME guarded fetch path and politeness gate.

* Fetched with ``fetch_chain(check_robots=False)``: robots.txt is never itself robots-checked, so
  there is no recursion, and a robots redirect to another origin never takes that origin's lock.
* Read stops at 512 KiB (``truncate`` mode); the prefix is parsed.
* Outcomes: 2xx → parse; 4xx (except 429) → allow everything; 5xx, 429, timeout, blocked or
  network failure → ``robots_unavailable`` (disallow everything), cached for 10 minutes.
* Cache per origin (scheme, host, port), 1 hour. One asyncio.Lock per origin → single flight.
* Must never run while an exchange is active in the calling context (no permit or ticket held).
"""

from __future__ import annotations

import asyncio
import time
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from proofloom.tools.scheduling import TERMINAL, current_ticket
from proofloom.tools.urls import effective_port

if TYPE_CHECKING:
    from proofloom.tools.fetcher import FetchFailureReason, SafeFetcher

ROBOTS_MAX_BYTES = 512 * 1024
ROBOTS_TTL_SECONDS = 3600.0
ROBOTS_UNAVAILABLE_TTL_SECONDS = 600.0
PRODUCT_TOKEN = "ProofLoom"  # noqa: S105


@dataclass(frozen=True, slots=True)
class _Entry:
    kind: str                                   # "parsed" | "allow_all" | "unavailable"
    expires: float
    parser: urllib.robotparser.RobotFileParser | None = None


class RobotsPolicy:
    def __init__(self, fetcher: SafeFetcher, *, clock: Callable[[], float] = time.monotonic,
                 ttl: float = ROBOTS_TTL_SECONDS,
                 unavailable_ttl: float = ROBOTS_UNAVAILABLE_TTL_SECONDS) -> None:
        self.fetcher = fetcher
        self.clock = clock
        self.ttl = ttl
        self.unavailable_ttl = unavailable_ttl
        self._cache: dict[tuple[str, str, int], _Entry] = {}
        self._locks: dict[tuple[str, str, int], asyncio.Lock] = {}
        self.fetches = 0                         # robots.txt requests made (tests)

    async def check(self, u: httpx.URL) -> FetchFailureReason | None:
        """None if fetching ``u`` is allowed, else the failure reason."""
        from proofloom.tools.fetcher import FetchFailureReason

        active = current_ticket.get()
        if active is not None and active.state not in TERMINAL:
            raise RuntimeError("robots check while an exchange (permit) is held")
        origin = (u.scheme, u.raw_host.decode("ascii").lower(), effective_port(u))
        entry = self._fresh(origin)
        if entry is None:
            lock = self._locks.setdefault(origin, asyncio.Lock())
            async with lock:
                entry = self._fresh(origin)       # re-check: another caller may have loaded it
                if entry is None:
                    entry = await self._load(origin)
                    self._cache[origin] = entry
        if entry.kind == "allow_all":
            return None
        if entry.kind == "unavailable":
            return FetchFailureReason.ROBOTS_UNAVAILABLE
        assert entry.parser is not None
        if entry.parser.can_fetch(PRODUCT_TOKEN, str(u)):
            return None
        return FetchFailureReason.ROBOTS_DISALLOWED

    def _fresh(self, origin: tuple[str, str, int]) -> _Entry | None:
        entry = self._cache.get(origin)
        if entry is not None and entry.expires > self.clock():
            return entry
        return None

    async def _load(self, origin: tuple[str, str, int]) -> _Entry:
        from proofloom.tools.fetcher import FetchFailure

        scheme, host, port = origin
        hostpart = f"[{host}]" if ":" in host else host
        default = 443 if scheme == "https" else 80
        robots_url = f"{scheme}://{hostpart}{'' if port == default else f':{port}'}/robots.txt"
        self.fetches += 1
        try:
            async with asyncio.timeout(self.fetcher.settings.robots_timeout_seconds):
                result = await self.fetcher.fetch_chain(
                    robots_url, check_robots=False, max_bytes=ROBOTS_MAX_BYTES,
                    on_limit="truncate", content_types=None)
        except TimeoutError:
            return _Entry("unavailable", self.clock() + self.unavailable_ttl)
        now = self.clock()
        if isinstance(result, FetchFailure):
            status = result.http_status
            if status is not None and 400 <= status < 500 and status != 429:
                return _Entry("allow_all", now + self.ttl)
            return _Entry("unavailable", now + self.unavailable_ttl)
        parser = urllib.robotparser.RobotFileParser()
        parser.parse(result.body.decode("utf-8", "replace").splitlines())
        parser.modified()                        # can_fetch() refuses until "last checked" is set
        return _Entry("parsed", now + self.ttl, parser)
