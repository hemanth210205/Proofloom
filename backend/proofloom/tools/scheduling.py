"""Dispatch scheduling for outbound requests: politeness, admission and concurrency.

One ``asyncio.Condition`` (``Scheduler.cond``) guards all scheduling state. Rules:

* State is read and changed only while holding ``cond``; every change is followed by
  ``notify_all()`` before the lock is released. Cleanup paths that may run under cancellation use
  ``_locked()``, which applies the change under the lock in a shielded task.
* Waiters evaluate their predicate under the lock and wait with ``cond.wait()``, which releases the
  lock atomically with enqueueing the waiter, so a notification can never be lost.
* A time deadline is passed to the timer ONLY while time is an actual remaining blocker; otherwise
  the waiter waits for a notification (no expired-deadline busy loop).

Resources (see docs/development.md, "Outbound fetching"):

* ``P`` pre-dispatch permits: held from admission (before the connection pool is touched) until
  the dispatch grant. Admission is capacity 1 per host, so a host waiting on politeness holds no
  pool connection and no permit, and cannot starve other hosts.
* ``S`` active-exchange permits: held from the dispatch grant until the exchange closes.
* Per-host politeness: a dispatch write may start only ``delay`` seconds after the previous
  dispatch write for that host COMPLETED. Enforced at the first request write on the network
  stream (``GatedStream`` in net_guard.py), i.e. at the actual dispatch boundary.

Ordering: a free ``P`` goes to the oldest (smallest ``seq``) host-eligible head; a free ``S`` goes
to the oldest grant-waiting ticket. Newer tickets can never overtake an older host-eligible or
grant-waiting ticket. No wall-clock bound is promised.
"""

from __future__ import annotations

import asyncio
import contextvars
import enum
import itertools
import math
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

# ---------------------------------------------------------------------- errors


class TransportClosedError(RuntimeError):
    """The transport is shutting down or closed. Raised (never turned into a FetchFailure)."""


class TicketError(RuntimeError):
    """A request write violated exchange-ticket rules. Always fails closed."""


class UngatedDispatchError(TicketError):
    """A request write without an exchange ticket."""


class TicketMismatchError(TicketError):
    """A ticket used with the wrong transport, origin, task or connection."""


class ExpiredTicketError(TicketError):
    """A ticket used after its exchange completed, failed or was cancelled."""


class TicketStateError(TicketError):
    """A write in a ticket state that does not allow one."""


class ConcurrentWriteError(TicketStateError):
    """A second write while the first request write of the same ticket is pending or running."""


class RebindError(TicketError):
    """An attempt to bind a ticket to a second connection."""


class NestedExchangeError(TicketError):
    """An exchange started while another exchange of the same context is still active."""


# ---------------------------------------------------------------------- time


class Clock(Protocol):
    def now(self) -> float: ...


class Timer(Protocol):
    async def wait(self, cond: asyncio.Condition, deadline: float | None) -> None:
        """Caller holds ``cond``. Release it while waiting; return NORMALLY with the lock
        re-acquired when notified, when the ABSOLUTE ``deadline`` (Clock units) passes, or
        spuriously. ``None`` = wake on notify only. Genuine cancellation propagates as
        CancelledError (lock still re-acquired, per Condition.wait)."""
        ...


class PerfClock:
    """High-resolution monotonic clock (time.monotonic is ~15 ms coarse on Windows)."""

    def now(self) -> float:
        return time.perf_counter()


class RealTimer:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock

    async def wait(self, cond: asyncio.Condition, deadline: float | None) -> None:
        if deadline is None:
            await cond.wait()
            return
        # The ONLY place an absolute deadline becomes a relative duration. asyncio.timeout takes a
        # duration, so perf_counter is never mixed with loop.time().
        remaining = deadline - self.clock.now()
        if remaining <= 0:
            return
        try:
            async with asyncio.timeout(remaining):
                await cond.wait()
        except TimeoutError:
            return  # our own expiry; an external cancel() still propagates as CancelledError


# ---------------------------------------------------------------------- tickets


class TicketState(enum.Enum):
    CREATED = "created"
    QUEUED = "queued"
    ADMITTED = "admitted"
    GRANT_PENDING = "grant_pending"
    DISPATCHING = "dispatching"
    DISPATCHED = "dispatched"
    CLOSED = "closed"
    ABORTED = "aborted"


TERMINAL = frozenset({TicketState.CLOSED, TicketState.ABORTED})


@dataclass(eq=False)
class ExchangeTicket:
    """One request exchange. Created only by ``SafeTransport.stream()`` (or test harnesses)."""

    owner: object                      # the exact SafeTransport (identity)
    host: str                          # politeness key (lower-case host)
    origin: tuple[str, int]            # (host, port) the request may be written to
    owner_task: asyncio.Task[object] | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    seq: int = -1
    state: TicketState = TicketState.CREATED
    connection_id: str | None = None
    holds_P: bool = False
    holds_S: bool = False

    def bind_connection(self, connection_id: str) -> None:
        if self.connection_id is not None:
            raise RebindError("ticket already bound to a connection")
        self.connection_id = connection_id


current_ticket: contextvars.ContextVar[ExchangeTicket | None] = contextvars.ContextVar(
    "proofloom_exchange_ticket", default=None
)


# ---------------------------------------------------------------------- scheduler


@dataclass
class _HostState:
    queue: deque[ExchangeTicket] = field(default_factory=deque)
    admitted: ExchangeTicket | None = None
    busy: bool = False
    last_end: float = -math.inf


@dataclass
class SchedulerMetrics:
    waits: int = 0
    expired_deadline_waits: int = 0   # must stay 0 (defensive guard against a busy loop)
    gate_politeness_waits: int = 0    # must stay 0 (admission already guarantees politeness)
    admissions: int = 0
    grants: int = 0
    state_changes: int = 0


class Scheduler:
    def __init__(
        self,
        *,
        concurrency: int,
        delay: float,
        clock: Clock | None = None,
        timer: Timer | None = None,
        is_closing: Callable[[], bool] | None = None,
        record: bool = False,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self.cond = asyncio.Condition()
        self.clock: Clock = clock or PerfClock()
        self.timer: Timer = timer or RealTimer(self.clock)
        self.delay = max(0.0, delay)
        self.concurrency = concurrency
        self.S_cap = self.S_free = concurrency
        self.P_cap = self.P_free = concurrency
        self._seq = itertools.count()
        self.hosts: dict[str, _HostState] = {}
        self.awaiting_S: set[ExchangeTicket] = set()
        self._closing_flag = False
        self._is_closing = is_closing
        self.metrics = SchedulerMetrics()
        self.log: list[tuple[str, float, object]] | None = [] if record else None
        self.on_change: Callable[[Scheduler], None] | None = None  # test invariant hook

    # ------------------------------------------------------------ helpers (call under cond)

    @property
    def closing(self) -> bool:
        return self._closing_flag or (self._is_closing is not None and self._is_closing())

    def _host(self, host: str) -> _HostState:
        hs = self.hosts.get(host)
        if hs is None:
            hs = self.hosts[host] = _HostState()
        return hs

    def _changed(self) -> None:
        self.metrics.state_changes += 1
        self.cond.notify_all()
        if self.on_change is not None:
            self.on_change(self)

    def _record(self, event: str, payload: object) -> None:
        if self.log is not None:
            self.log.append((event, self.clock.now(), payload))

    def host_eligible(self, t: ExchangeTicket, now: float) -> bool:
        """D1: queue head, host free (no admitted ticket, not busy), politeness elapsed."""
        hs = self.hosts.get(t.host)
        return (hs is not None and bool(hs.queue) and hs.queue[0] is t and hs.admitted is None
                and not hs.busy and now >= hs.last_end + self.delay)

    def oldest_host_eligible(self, now: float) -> ExchangeTicket | None:
        best: ExchangeTicket | None = None
        for hs in self.hosts.values():
            if hs.queue and self.host_eligible(hs.queue[0], now) and (
                    best is None or hs.queue[0].seq < best.seq):
                best = hs.queue[0]
        return best

    def _admission_state(self, t: ExchangeTicket, now: float) -> tuple[bool, float | None]:
        hs = self.hosts[t.host]
        if hs.queue[0] is not t or hs.admitted is not None or hs.busy:
            return False, None                      # blocked by state: a notify will come
        due = hs.last_end + self.delay
        if now < due:
            return False, due                       # time is the remaining blocker
        if self.P_free == 0 or self.oldest_host_eligible(now) is not t:
            return False, None                      # host-eligible; wait for P / older tickets
        return True, None                           # globally admissible

    def _grant_state(self, t: ExchangeTicket, now: float) -> tuple[bool, float | None]:
        hs = self.hosts[t.host]
        if hs.busy:
            self.metrics.gate_politeness_waits += 1
            return False, None
        due = hs.last_end + self.delay
        if now < due:
            self.metrics.gate_politeness_waits += 1
            return False, due
        if self.S_free == 0 or min(self.awaiting_S, key=lambda x: x.seq) is not t:
            return False, None                      # grant-waiting; wait for S / older tickets
        return True, None                           # grantable

    async def _wait(
        self, state_fn: Callable[[ExchangeTicket, float], tuple[bool, float | None]],
        t: ExchangeTicket,
    ) -> None:
        while True:
            if self.closing:                        # FIRST, every iteration
                raise TransportClosedError("transport is closing")
            now = self.clock.now()
            ready, deadline = state_fn(t, now)
            if ready:
                return
            if deadline is not None and deadline <= now:   # defensive: should be impossible
                self.metrics.expired_deadline_waits += 1
                deadline = None
            self.metrics.waits += 1
            await self.timer.wait(self.cond, deadline)

    async def _locked(self, fn: Callable[[], None]) -> None:
        """Apply ``fn`` under the lock and notify, even if the caller is being cancelled."""
        async def run() -> None:
            async with self.cond:
                fn()
                self._changed()

        task = asyncio.ensure_future(run())
        await asyncio.shield(task)

    # ------------------------------------------------------------ phase 1: admission

    async def admit(self, t: ExchangeTicket) -> None:
        async with self.cond:
            if self.closing:
                t.state = TicketState.ABORTED
                raise TransportClosedError("transport is closing")
            t.seq = next(self._seq)
            hs = self._host(t.host)
            hs.queue.append(t)
            t.state = TicketState.QUEUED
            self._changed()
            try:
                await self._wait(self._admission_state, t)
                if self.closing:                     # explicit re-check before consuming P
                    raise TransportClosedError("transport is closing")
            except BaseException:
                if t in hs.queue:
                    hs.queue.remove(t)
                t.state = TicketState.ABORTED
                self._changed()
                raise
            hs.queue.popleft()
            hs.admitted = t
            self.P_free -= 1
            t.holds_P = True
            t.state = TicketState.ADMITTED
            self.metrics.admissions += 1
            self._record("admit", t)
            self._changed()

    # ------------------------------------------------------------ phase 3: dispatch grant

    async def dispatch(
        self, t: ExchangeTicket, connection_id: str, send: Callable[[], Awaitable[None]]
    ) -> None:
        """Gate the FIRST request write of ``t``; binds the connection; runs ``send``."""
        async with self.cond:
            if t.state in (TicketState.GRANT_PENDING, TicketState.DISPATCHING):
                raise ConcurrentWriteError("first request write already in progress")
            if t.state in TERMINAL:
                raise ExpiredTicketError("ticket is no longer valid")
            if t.state is not TicketState.ADMITTED:
                raise TicketStateError(f"write not allowed in state {t.state.value}")
            t.state = TicketState.GRANT_PENDING      # claimed under the lock: exclusive
            self.awaiting_S.add(t)
            self._changed()
            try:
                await self._wait(self._grant_state, t)
                if self.closing:                     # explicit re-check before consuming S
                    raise TransportClosedError("transport is closing")
            except BaseException:
                self.awaiting_S.discard(t)
                t.state = TicketState.ABORTED
                self._changed()
                raise
            self.awaiting_S.discard(t)
            t.bind_connection(connection_id)
            hs = self.hosts[t.host]
            hs.busy = True
            hs.admitted = None
            self.P_free += 1
            t.holds_P = False
            self.S_free -= 1
            t.holds_S = True
            t.state = TicketState.DISPATCHING
            self.metrics.grants += 1
            self._record("grant", t)
            self._changed()
        ok = False
        try:
            await send()
            ok = True
        finally:
            def after_write() -> None:
                hs.last_end = self.clock.now()
                hs.busy = False
                if t.state is TicketState.DISPATCHING:
                    t.state = TicketState.DISPATCHED if ok else TicketState.ABORTED
                self._record("write_end", t)
            await self._locked(after_write)

    # ------------------------------------------------------------ phase 4: exchange end

    def _finish_now(self, t: ExchangeTicket, ok: bool) -> None:
        hs = self.hosts.get(t.host)
        if hs is not None:
            if t in hs.queue:
                hs.queue.remove(t)
            if hs.admitted is t:
                hs.admitted = None
        self.awaiting_S.discard(t)
        if t.holds_P:
            self.P_free += 1
            t.holds_P = False
        if t.holds_S:
            self.S_free += 1
            t.holds_S = False
        if t.state not in TERMINAL:
            t.state = (TicketState.CLOSED if ok and t.state is TicketState.DISPATCHED
                       else TicketState.ABORTED)
        self._record("finish", t)

    async def finish(self, t: ExchangeTicket, ok: bool) -> None:
        await self._locked(lambda: self._finish_now(t, ok))

    # ------------------------------------------------------------ shutdown

    async def shutdown(self) -> None:
        """Mark closing (synchronously) and wake every waiter; they raise TransportClosedError."""
        self._closing_flag = True
        await self._locked(lambda: None)

    # ------------------------------------------------------------ introspection (tests)

    def waiting_tickets(self) -> int:
        return sum(len(hs.queue) for hs in self.hosts.values()) + len(self.awaiting_S)
