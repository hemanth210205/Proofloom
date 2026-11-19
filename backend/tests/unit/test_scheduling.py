"""Scheduler: no busy loop, race-free wake-ups, shutdown vs admission, cancellation, spacing.

All tests use FakeTime (deterministic virtual time) and the REAL Scheduler.
"""

from __future__ import annotations

import asyncio
import random

import pytest

from proofloom.tools.scheduling import ExchangeTicket, TicketState, TransportClosedError
from tests.unit.faketime import Harness

T = 5.0  # generous real-time guard against hangs


def _ticket(h: Harness, host: str) -> ExchangeTicket:
    return ExchangeTicket(owner=h.owner, host=host, origin=(host, 80),
                          owner_task=asyncio.current_task())


def _sched_waits(h: Harness) -> list[tuple[float | None, float]]:
    return [(d, now) for cond, d, now in h.time.wait_calls if cond is h.scheduler.cond]


async def _hold_P(h: Harness, host: str) -> ExchangeTicket:
    """Admit a ticket directly (in the test task) and keep its P permit."""
    t = _ticket(h, host)
    await h.scheduler.admit(t)
    return t


# ---------------------------------------------------------------- no expired-deadline busy loop

async def test_phase1_politeness_satisfied_P_exhausted_waits_without_deadline() -> None:
    h = Harness.build(concurrency=1, delay=1.0)
    holder = await _hold_P(h, "z.test")                       # P_free == 0
    b = h.submit("b.test")                                    # host-eligible, needs P
    await h.time.settle()
    assert _sched_waits(h) == [(None, 0.0)]                   # no deadline: time is not a blocker
    waits_before = h.scheduler.metrics.waits
    await h.time.advance(10_000)
    assert h.scheduler.metrics.waits == waits_before          # zero wake-ups from time
    await h.scheduler.finish(holder, ok=False)                # release P → one notify
    await h.time.settle()
    assert b.admitted_at == 10_000 and h.scheduler.metrics.waits == waits_before
    await asyncio.wait_for(b.task, T)
    assert h.scheduler.metrics.expired_deadline_waits == 0


async def test_phase3_politeness_satisfied_S_exhausted_waits_without_deadline() -> None:
    h = Harness.build(concurrency=1, delay=1.0)
    a = _ticket(h, "a.test")
    await h.scheduler.admit(a)

    async def noop() -> None:
        return None

    await h.scheduler.dispatch(a, "conn-a", noop)            # a now holds S (not finished)
    b = h.submit("b.test")                                    # admitted (P free), waits for S
    await h.time.settle()
    assert b.admitted_at == 0.0 and b.granted_at is None
    assert _sched_waits(h)[-1] == (None, 0.0)
    waits_before = h.scheduler.metrics.waits
    await h.time.advance(10_000)
    assert h.scheduler.metrics.waits == waits_before
    await h.scheduler.finish(a, ok=True)
    await asyncio.wait_for(b.task, T)
    assert b.granted_at == 10_000
    assert h.scheduler.metrics.expired_deadline_waits == 0
    assert h.scheduler.metrics.gate_politeness_waits == 0


async def test_time_and_permit_both_blocking_wakes_once_then_waits_on_notify() -> None:
    h = Harness.build(concurrency=1, delay=5.0)
    first = h.submit("a.test")                                # writes at t=0 → a.test due at 5
    await asyncio.wait_for(first.task, T)
    holder = await _hold_P(h, "c.test")                       # P_free == 0
    second = h.submit("a.test")
    await h.time.settle()
    assert _sched_waits(h)[-1] == (5.0, 0.0)                  # time IS a blocker
    await h.time.advance(5.0)                                 # one timed wake...
    assert _sched_waits(h)[-1] == (None, 5.0)                 # ...then only P blocks: no deadline
    waits = h.scheduler.metrics.waits
    await h.time.advance(100)
    assert h.scheduler.metrics.waits == waits                 # no further wakes
    await h.scheduler.finish(holder, ok=False)
    await asyncio.wait_for(second.task, T)
    assert second.admitted_at == 105.0
    assert h.scheduler.metrics.expired_deadline_waits == 0


async def test_real_timer_no_spin_while_permit_blocked() -> None:
    from proofloom.tools.scheduling import Scheduler

    sched = Scheduler(concurrency=1, delay=0.0)
    owner = object()
    holder = ExchangeTicket(owner=owner, host="z", origin=("z", 80), owner_task=None)
    await sched.admit(holder)
    waiter = ExchangeTicket(owner=owner, host="b", origin=("b", 80), owner_task=None)
    task = asyncio.ensure_future(sched.admit(waiter))
    await asyncio.sleep(0.5)                                   # real time, P blocked
    assert sched.metrics.waits <= 2
    await sched.finish(holder, ok=False)
    await asyncio.wait_for(task, T)
    assert waiter.state is TicketState.ADMITTED and sched.metrics.expired_deadline_waits == 0


# ---------------------------------------------------------------- shutdown vs admission / grant

async def test_shutdown_before_admitter_gets_lock_admits_nothing() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    s = h.scheduler
    t = _ticket(h, "a.test")
    async with s.cond:                                        # hold the lock...
        task = asyncio.ensure_future(s.admit(t))              # ...predicate would be true
        await asyncio.sleep(0)
        s._closing_flag = True                                # noqa: SLF001 - shutdown under lock
        s.cond.notify_all()
    with pytest.raises(TransportClosedError):
        await asyncio.wait_for(task, T)
    assert s.P_free == 1 and s.metrics.admissions == 0 and t.state is TicketState.ABORTED


async def test_shutdown_at_politeness_deadline_admits_nothing() -> None:
    h = Harness.build(concurrency=1, delay=2.0)
    first = h.submit("a.test")
    await asyncio.wait_for(first.task, T)
    second = h.submit("a.test")
    await h.time.settle()
    evaluated_while_closing: list[bool] = []
    original = h.scheduler._admission_state                   # noqa: SLF001

    def spy(t: ExchangeTicket, now: float) -> tuple[bool, float | None]:
        evaluated_while_closing.append(h.scheduler.closing)
        return original(t, now)

    h.scheduler._admission_state = spy                        # type: ignore[method-assign]
    h.time._now = 2.0                                          # noqa: SLF001 - deadline reached...
    await h.scheduler.shutdown()                               # ...and shutdown in the same step
    await h.time.settle()
    assert second.outcome == "aborted:TransportClosedError"
    assert True not in evaluated_while_closing                 # closing is checked FIRST
    assert h.scheduler.metrics.admissions == 1 and h.scheduler.P_free == 1


async def test_shutdown_when_grant_predicate_true_grants_nothing() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    s = h.scheduler
    t = _ticket(h, "a.test")
    await s.admit(t)
    sent: list[bool] = []

    async def send() -> None:
        sent.append(True)

    async with s.cond:
        task = asyncio.ensure_future(s.dispatch(t, "conn", send))
        await asyncio.sleep(0)
        s._closing_flag = True                                 # noqa: SLF001
        s.cond.notify_all()
    with pytest.raises(TransportClosedError):
        await asyncio.wait_for(task, T)
    assert sent == [] and s.S_free == 1 and s.metrics.grants == 0
    await s.finish(t, ok=False)
    assert s.P_free == 1


# ---------------------------------------------------------------- race-free wake-ups

async def test_notify_immediately_before_wait_is_not_lost() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    holder = await _hold_P(h, "z.test")
    real_wait = h.time.wait

    async def wait_with_race(cond: asyncio.Condition, deadline: float | None) -> None:
        if cond is h.scheduler.cond and holder.holds_P:
            # Between the predicate check and cond.wait(): schedule the release that would
            # notify. It needs the lock, so it can only run once we are enqueued.
            asyncio.ensure_future(h.scheduler.finish(holder, ok=False))
        await real_wait(cond, deadline)

    class _T:
        wait = staticmethod(wait_with_race)

    h.scheduler.timer = _T()                                   # type: ignore[assignment]
    b = h.submit("b.test")
    await asyncio.wait_for(b.task, T)                          # admitted: the wake-up was not lost
    assert b.outcome == "closed"


async def test_release_before_check_admits_without_waiting() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    holder = await _hold_P(h, "z.test")
    await h.scheduler.finish(holder, ok=False)
    waits = h.scheduler.metrics.waits
    b = h.submit("b.test")
    await asyncio.wait_for(b.task, T)
    assert h.scheduler.metrics.waits == waits


async def test_multiple_waiters_only_oldest_admissible_proceeds() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    holder = await _hold_P(h, "z.test")
    exchanges = [h.submit(f"h{i}.test", setup=1.0) for i in range(6)]
    await h.time.settle()
    assert all(e.admitted_at is None for e in exchanges)
    await h.scheduler.finish(holder, ok=False)
    await h.time.settle()
    assert [e.admitted_at is not None for e in exchanges] == [True] + [False] * 5
    await h.time.run_until(100, idle=h.all_done)
    order = sorted(exchanges, key=lambda e: e.admitted_at)     # type: ignore[arg-type,return-value]
    assert order == exchanges                                  # admitted in seq order
    assert all(e.outcome == "closed" for e in exchanges)


async def test_cancel_queue_head_promotes_next() -> None:
    h = Harness.build(concurrency=3, delay=5.0)
    first = h.submit("a.test")
    await asyncio.wait_for(first.task, T)                      # a.test due at 5
    e1, e2, e3 = (h.submit("a.test") for _ in range(3))
    await h.time.settle()
    assert e1.task is not None
    e1.task.cancel()
    await h.time.settle()
    assert e1.outcome == "aborted:CancelledError"
    await h.time.advance_to(5.0)
    assert e2.admitted_at == 5.0 and e3.admitted_at is None
    await h.time.run_until(50, idle=h.all_done)
    assert e3.admitted_at == 10.0 and h.scheduler.P_free == 3 and h.scheduler.S_free == 3


async def test_cancel_admitted_ticket_releases_P_and_unblocks() -> None:
    h = Harness.build(concurrency=1, delay=0.0)
    a = h.submit("a.test", setup=10.0)                         # holds P during setup
    b = h.submit("b.test")
    await h.time.settle()
    assert a.admitted_at == 0.0 and b.admitted_at is None
    assert a.task is not None
    a.task.cancel()
    await h.time.settle()
    assert b.admitted_at == 0.0
    await asyncio.wait_for(b.task, T)
    assert h.scheduler.P_free == 1 and h.scheduler.S_free == 1


async def test_shutdown_wakes_all_waiters() -> None:
    h = Harness.build(concurrency=1, delay=5.0)
    active = h.submit("a.test", response=50.0)                 # holds S while "responding"
    await h.time.settle()
    waiting = [h.submit("a.test")]                             # politeness + host busy chain
    waiting += [h.submit(f"h{i}.test") for i in range(8)]      # P / S starved
    await h.time.settle()
    await h.scheduler.shutdown()
    await h.time.settle()
    assert all(w.outcome == "aborted:TransportClosedError" for w in waiting)
    await h.time.run_until(100, idle=h.all_done)
    assert active.outcome == "closed"
    assert h.scheduler.P_free == 1 and h.scheduler.S_free == 1
    assert h.scheduler.waiting_tickets() == 0
    assert len(h.scheduler.cond._waiters) == 0                 # noqa: SLF001


async def test_time_based_readiness_without_notify() -> None:
    h = Harness.build(concurrency=1, delay=3.0)
    first = h.submit("a.test", write=0.5)
    await h.time.run_until(1.0, idle=h.all_done)
    second = h.submit("a.test")
    await h.time.run_until(100, idle=h.all_done)
    assert first.granted_at == 0.0
    assert second.admitted_at == 3.5                           # write end (0.5) + delay (3.0)


async def test_spacing_between_dispatches_with_fake_clock() -> None:
    h = Harness.build(concurrency=2, delay=1.0)
    exchanges = [h.submit("a.test", write=0.1) for _ in range(4)]
    await h.time.run_until(100, idle=h.all_done)
    assert [round(e.granted_at, 6) for e in exchanges] == [0.0, 1.1, 2.2, 3.3]  # type: ignore[arg-type]
    assert h.scheduler.metrics.gate_politeness_waits == 0


# ---------------------------------------------------------------- randomised schedules

@pytest.mark.parametrize("seed", range(20))
async def test_randomised_schedule_invariants(seed: int) -> None:
    rnd = random.Random(seed)  # noqa: S311
    h = Harness.build(concurrency=rnd.choice([1, 2, 3]), delay=rnd.choice([0.0, 0.3, 1.0]))
    violations: list[str] = []

    def check(_s: object) -> None:
        try:
            h.check_invariants()
            per_host: dict[str, int] = {}
            for e in h.exchanges:
                if e.ticket and e.ticket.state in (TicketState.ADMITTED,
                                                   TicketState.GRANT_PENDING):
                    per_host[e.host] = per_host.get(e.host, 0) + 1
            assert all(n <= 1 for n in per_host.values()), per_host
        except AssertionError as exc:
            violations.append(str(exc))

    h.scheduler.on_change = check
    hosts = [f"h{i}.test" for i in range(5)]
    arrivals = sorted((rnd.uniform(0, 10), rnd.choice(hosts)) for _ in range(50))
    shutdown_at = rnd.uniform(3, 12) if seed % 2 else None
    cancelled = 0
    for at, host in arrivals:
        await h.time.run_until(at)
        if shutdown_at is not None and h.time.now() >= shutdown_at and not h.scheduler.closing:
            await h.scheduler.shutdown()
        if h.scheduler.closing:
            break
        ex = h.submit(host, setup=rnd.uniform(0, 0.3), write=rnd.uniform(0, 0.1),
                      response=rnd.uniform(0, 0.5))
        if rnd.random() < 0.1:
            await h.time.settle()
            assert ex.task is not None
            ex.task.cancel()
            cancelled += 1
    if shutdown_at is not None and not h.scheduler.closing:
        await h.time.run_until(shutdown_at)
        await h.scheduler.shutdown()
    await h.time.run_until(10_000, idle=h.all_done)
    await h.time.settle()

    assert violations == []
    assert h.all_done()
    assert all(e.outcome == "closed" or e.outcome.startswith("aborted:") for e in h.exchanges)
    assert all(e.ticket is not None and e.ticket.state in (TicketState.CLOSED, TicketState.ABORTED)
               for e in h.exchanges)
    assert h.scheduler.S_free == h.scheduler.S_cap and h.scheduler.P_free == h.scheduler.P_cap
    assert h.scheduler.waiting_tickets() == 0 and h.time.waiters == []
    # No deadline handed to the timer is ever in the past.
    assert all(d is None or d > now for d, now in _sched_waits(h))
    assert h.scheduler.metrics.expired_deadline_waits == 0
    assert h.scheduler.metrics.gate_politeness_waits == 0
    # Per-host spacing at the dispatch boundary: grant ≥ previous write end + delay.
    log = h.scheduler.log or []
    last_end: dict[str, float] = {}
    for event, at, ticket in log:
        assert isinstance(ticket, ExchangeTicket)
        if event == "grant" and ticket.host in last_end:
            assert at >= last_end[ticket.host] + h.scheduler.delay - 1e-9
        if event == "write_end":
            last_end[ticket.host] = at
