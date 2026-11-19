"""Test helpers for the search layer: a scripted provider, a manual clock and a DNS guard.

``no_external_dns`` makes any non-loopback name resolution fail loudly, so a search test that
accidentally reached for the network would error instead of silently using the internet.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

from proofloom.search.types import RawHit

_LOOPBACK_NAMES = frozenset({"127.0.0.1", "::1", "localhost"})


@pytest.fixture
def no_external_dns(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    attempts: list[str] = []
    real = socket.getaddrinfo

    def guarded(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name not in _LOOPBACK_NAMES:
            attempts.append(name)
            raise AssertionError(f"test attempted DNS resolution of {name!r}")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)
    yield attempts
    assert attempts == [], attempts


Step = Sequence[RawHit] | BaseException | Callable[[], Any]


class ScriptedProvider:
    """Returns/raises the scripted steps in order (the last step repeats). Records the call
    start times taken from ``clock``."""

    name = "fake"
    internal_hosts: frozenset[str] = frozenset({"engine.example"})

    def __init__(self, steps: list[Step], *, clock: Callable[[], float] | None = None,
                 timeouts_retryable: bool = True, hang: bool = False) -> None:
        self.steps = steps
        self.calls: list[tuple[str, int]] = []
        self.starts: list[float] = []
        self.clock = clock
        self.timeouts_retryable = timeouts_retryable
        self.hang = hang
        self.closed = False
        self.active = 0
        self.peak = 0
        self.called = asyncio.Event()

    async def search(self, query: str, *, max_results: int) -> Sequence[RawHit]:
        self.calls.append((query, max_results))
        self.called.set()
        if self.clock is not None:
            self.starts.append(self.clock())
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            step = self.steps[min(len(self.calls) - 1, len(self.steps) - 1)]
            if self.hang:
                await asyncio.Event().wait()
            await asyncio.sleep(0)
            if isinstance(step, BaseException):
                raise step
            if callable(step):
                result = step()
                if asyncio.iscoroutine(result):
                    result = await result
                return result
            return step
        finally:
            self.active -= 1

    async def aclose(self) -> None:
        self.closed = True


class ManualClock:
    """``now()`` plus an async ``sleep`` that advances time instantly (deterministic)."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    async def sleep(self, dt: float) -> None:
        self.sleeps.append(dt)
        if dt > 0:
            self.t += dt
        await asyncio.sleep(0)


def hits(*urls: object, title: object = "t", snippet: object = "s") -> list[RawHit]:
    return [RawHit(url=u, title=title, snippet=snippet, engine="fake") for u in urls]
