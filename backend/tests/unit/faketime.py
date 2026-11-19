"""Deterministic virtual time for scheduler tests, and a fake-exchange harness.

``FakeTime`` implements the scheduler's ``Clock`` and ``Timer`` protocols. It NEVER cancels a task:
a waiter whose absolute deadline has passed is woken with ``cond.notify_all()`` under the lock, so
its ``cond.wait()`` returns normally with the lock re-acquired (spurious wakes of co-waiters are
allowed by the Timer contract — they re-check and wait again). Genuine cancellation of a waiting
task still propagates as CancelledError.

Quiescence (``settle``) is detected by yielding until the event loop has no ready callbacks and the
progress counter is stable. This reads the loop's private ``_ready`` queue: test-only.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

from proofloom.tools.scheduling import ExchangeTicket, Scheduler


@dataclass(eq=False)
class _Waiter:
    deadline: float | None
    cond: asyncio.Condition
    fired: bool = False


class FakeTime:
    def __init__(self, start: float = 0.0) -> None:
        self._now = start
        self.waiters: list[_Waiter] = []
        self.progress = 0
        # (condition, deadline, now) for every wait() call — lets tests prove that no deadline
        # passed to the timer is ever in the past (no expired-deadline busy loop).
        self.wait_calls: list[tuple[asyncio.Condition, float | None, float]] = []
        self._sleep_cond: asyncio.Condition | None = None

    # Clock
    def now(self) -> float:
        return self._now

    # Timer
    async def wait(self, cond: asyncio.Condition, deadline: float | None) -> None:
        self.wait_calls.append((cond, deadline, self._now))
        rec = _Waiter(deadline, cond)
        self.waiters.append(rec)
        self.progress += 1
        try:
            if deadline is not None and deadline <= self._now:
                return
            await cond.wait()
        finally:
            self.waiters.remove(rec)
            self.progress += 1

    async def settle(self) -> None:
        loop = asyncio.get_running_loop()
        stable = 0
        last = None
        while stable < 5:
            await asyncio.sleep(0)
            signature = (self.progress, len(self.waiters), len(loop._ready))  # type: ignore[attr-defined]
            if signature == last and not loop._ready:  # type: ignore[attr-defined]
                stable += 1
            else:
                stable = 0
            last = signature

    async def advance(self, dt: float) -> None:
        self._now += dt
        conds: list[asyncio.Condition] = []
        for w in self.waiters:
            if w.deadline is not None and w.deadline <= self._now and not w.fired:
                w.fired = True
                if w.cond not in conds:
                    conds.append(w.cond)
        for cond in conds:
            async with cond:
                cond.notify_all()
        await self.settle()

    async def advance_to(self, t: float) -> None:
        await self.advance(max(0.0, t - self._now))

    def next_deadline(self) -> float | None:
        pending = [w.deadline for w in self.waiters if w.deadline is not None and not w.fired]
        return min(pending) if pending else None

    async def run_until(self, t_end: float, *, idle: Callable[[], bool] | None = None) -> None:
        """Advance virtual time event by event until ``t_end`` (or until ``idle()`` is true)."""
        await self.settle()
        while self._now < t_end:
            if idle is not None and idle():
                return
            nxt = self.next_deadline()
            if nxt is None or nxt > t_end:
                await self.advance_to(t_end)
                return
            await self.advance_to(nxt)

    async def sleep_until(self, t: float) -> None:
        if self._sleep_cond is None:
            self._sleep_cond = asyncio.Condition()
        async with self._sleep_cond:
            while self._now < t:
                await self.wait(self._sleep_cond, t)

    async def sleep(self, dt: float) -> None:
        await self.sleep_until(self._now + dt)


# ---------------------------------------------------------------------- harness


class _Owner:
    """Stand-in for a SafeTransport in pure scheduler tests."""


@dataclass
class FakeExchange:
    host: str
    setup: float = 0.0
    write: float = 0.0
    response: float = 0.0
    ticket: ExchangeTicket | None = None
    outcome: str = "pending"          # "closed" | "aborted:<Error>"
    task: asyncio.Task[None] | None = None
    admitted_at: float | None = None
    granted_at: float | None = None
    closed_at: float | None = None


@dataclass
class Harness:
    """Drives full ticket lifecycles through the REAL Scheduler with FakeTime durations."""

    time: FakeTime
    scheduler: Scheduler
    owner: _Owner = field(default_factory=_Owner)
    exchanges: list[FakeExchange] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=itertools.count)

    @classmethod
    def build(cls, *, concurrency: int, delay: float, start: float = 0.0) -> Harness:
        ft = FakeTime(start)
        sched = Scheduler(concurrency=concurrency, delay=delay, clock=ft, timer=ft, record=True)
        return cls(ft, sched)

    def submit(self, host: str, *, setup: float = 0.0, write: float = 0.0,
               response: float = 0.0) -> FakeExchange:
        ex = FakeExchange(host, setup, write, response)
        self.exchanges.append(ex)
        ex.task = asyncio.ensure_future(self._run(ex))
        return ex

    async def _run(self, ex: FakeExchange) -> None:
        t = ExchangeTicket(owner=self.owner, host=ex.host, origin=(ex.host, 80),
                           owner_task=asyncio.current_task())
        ex.ticket = t
        ok = False
        try:
            await self.scheduler.admit(t)
            ex.admitted_at = self.time.now()
            if ex.setup:
                await self.time.sleep(ex.setup)

            async def send() -> None:
                ex.granted_at = self.time.now()
                if ex.write:
                    await self.time.sleep(ex.write)

            await self.scheduler.dispatch(t, f"conn-{next(self._ids)}", send)
            if ex.response:
                await self.time.sleep(ex.response)
            ok = True
            ex.outcome = "closed"
        except BaseException as exc:
            ex.outcome = f"aborted:{type(exc).__name__}"
            raise
        finally:
            await self.scheduler.finish(t, ok)
            ex.closed_at = self.time.now()

    def all_done(self) -> bool:
        return all(e.task is not None and e.task.done() for e in self.exchanges)

    def check_invariants(self) -> None:
        s = self.scheduler
        assert 0 <= s.S_free <= s.S_cap, s.S_free
        assert 0 <= s.P_free <= s.P_cap, s.P_free
        held_S = sum(1 for e in self.exchanges if e.ticket and e.ticket.holds_S)
        held_P = sum(1 for e in self.exchanges if e.ticket and e.ticket.holds_P)
        assert s.S_free + held_S == s.S_cap
        assert s.P_free + held_P == s.P_cap
        for hs in s.hosts.values():
            assert hs.admitted is None or hs.admitted.holds_P or hs.admitted.state.name in (
                "GRANT_PENDING", "ABORTED", "CLOSED")
