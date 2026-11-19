"""Fairness through completion: newer tickets never overtake older host-eligible / grant-waiting
ones (G1), overtakers are a fixed set of older tickets (G2), and everyone completes (G3 under A1).
No wall-clock bound is asserted (documented limitation L4).
"""

from __future__ import annotations

import asyncio
import random

from proofloom.tools.scheduling import ExchangeTicket, TicketState
from tests.unit.faketime import FakeExchange, Harness


async def _sustained(h: Harness, run_length: float, *, arrival_every: float = 0.1,
                     extra: list[tuple[float, str]], service: dict[str, float],
                     overrides: dict[str, dict[str, float]] | None = None,
                     cancel: random.Random | None = None) -> dict[str, FakeExchange]:
    """Host A gets a ticket every ``arrival_every`` for the whole run; ``extra`` adds single
    tickets for other hosts. Returns the extra exchanges by host."""
    named: dict[str, FakeExchange] = {}
    events = [(i * arrival_every, "a.test") for i in range(int(run_length / arrival_every))]
    events += extra
    for at, host in sorted(events):
        await h.time.run_until(at)
        ex = h.submit(host, **{**service, **(overrides or {}).get(host, {})})
        if host != "a.test":
            named[host] = ex
        elif cancel is not None and cancel.random() < 0.2:
            await h.time.settle()
            assert ex.task is not None
            ex.task.cancel()
    return named


def _admission_log(h: Harness) -> list[tuple[float, ExchangeTicket]]:
    return [(at, t) for event, at, t in h.scheduler.log or [] if event == "admit"]  # type: ignore[misc]


def _grant_log(h: Harness) -> list[tuple[float, ExchangeTicket]]:
    return [(at, t) for event, at, t in h.scheduler.log or [] if event == "grant"]  # type: ignore[misc]


def _assert_no_newer_overtakes(h: Harness, x: FakeExchange) -> None:
    """G1 at admission and grant, checked against snapshots recorded at every state change."""
    assert x.ticket is not None
    for at, t in _admission_log(h):
        if t is x.ticket:
            break
        if t.seq > x.ticket.seq:
            # A newer ticket was admitted before x: x must not have been host-eligible then.
            assert not h._eligible_at.get((id(x.ticket), at), False), (at, t.seq, x.ticket.seq)  # type: ignore[attr-defined]
    for at, t in _grant_log(h):
        if t is x.ticket:
            break
        if t.seq > x.ticket.seq:
            assert not h._grant_waiting_at.get((id(x.ticket), at), False)  # type: ignore[attr-defined]


def _track_eligibility(h: Harness) -> None:
    """At every state change, record which tickets are host-eligible (D1) or grant-waiting (D3)."""
    h._eligible_at = {}           # type: ignore[attr-defined]
    h._grant_waiting_at = {}      # type: ignore[attr-defined]
    s = h.scheduler

    def snapshot(_s: object) -> None:
        now = h.time.now()
        h.check_invariants()
        for e in h.exchanges:
            t = e.ticket
            if t is None:
                continue
            if s.host_eligible(t, now):
                h._eligible_at[(id(t), now)] = True         # type: ignore[attr-defined]
            if t.state is TicketState.GRANT_PENDING:
                h._grant_waiting_at[(id(t), now)] = True    # type: ignore[attr-defined]

    s.on_change = snapshot


async def _complete_then_drain(h: Harness, targets: list[FakeExchange]) -> None:
    """Run until every target has finished (served through completion, not cancelled by us),
    then cancel host A's remaining backlog and drain. Serving that whole backlog one by one
    at A's politeness rate would add nothing to the property under test."""
    await h.time.run_until(1e9, idle=lambda: all(t.task is not None and t.task.done()
                                                 for t in targets))
    for e in h.exchanges:
        if e.task is not None and not e.task.done():
            e.task.cancel()
    await h.time.settle()
    await h.time.run_until(2e9, idle=h.all_done)


def _assert_drained(h: Harness) -> None:
    s = h.scheduler
    assert h.all_done()
    assert s.S_free == s.S_cap and s.P_free == s.P_cap
    assert s.waiting_tickets() == 0 and len(s.cond._waiters) == 0   # noqa: SLF001
    assert h.time.waiters == []
    assert all(e.ticket is not None and e.ticket.state in (TicketState.CLOSED,
                                                           TicketState.ABORTED)
               for e in h.exchanges)


async def _run_scenario(run_length: float) -> tuple[Harness, dict[str, FakeExchange]]:
    h = Harness.build(concurrency=1, delay=0.5)
    _track_eligibility(h)
    # setup 0.4 s holds P most of the time, so B and C really compete with host A for it.
    named = await _sustained(h, run_length, extra=[(1.0, "b.test"), (3.0, "c.test")],
                             service={"setup": 0.4, "write": 0.01, "response": 0.2})
    await _complete_then_drain(h, [named["b.test"], named["c.test"]])
    return h, named


async def test_sustained_arrivals_older_tickets_complete() -> None:
    # Host A arrives every 0.1 s, faster than its own politeness allows (one dispatch per
    # ~0.51 s), so its backlog grows for the whole run and newer A tickets constantly compete.
    results = {}
    for run_length in (10.0, 20.0, 40.0):
        h, named = await _run_scenario(run_length)
        for host in ("b.test", "c.test"):
            x = named[host]
            assert x.outcome == "closed" and x.ticket is not None
            assert x.ticket.state is TicketState.CLOSED
            _assert_no_newer_overtakes(h, x)
            # G2: everything admitted between x becoming host-eligible and x's admission is older.
            for at, t in _admission_log(h):
                if t is x.ticket:
                    break
                assert t.seq < x.ticket.seq or not h._eligible_at.get((id(x.ticket), at))  # type: ignore[attr-defined]
        _assert_drained(h)
        results[run_length] = {}
        for host in ("b.test", "c.test"):
            x = named[host]
            assert x.ticket is not None
            ahead: list[int] = []
            for _, t in _admission_log(h):
                if t is x.ticket:
                    break
                ahead.append(t.seq)
            # (Newer tickets may go first only while x is NOT host-eligible: that is G1,
            # asserted by _assert_no_newer_overtakes above against per-change snapshots.)
            results[run_length][host] = (x.admitted_at, x.granted_at, x.closed_at,
                                         tuple(ahead))    # exactly who went first
        # Real contention happened: at least one ticket was admitted ahead of C.
        assert results[run_length]["c.test"][3]
    # Independence from how long host A keeps sending: identical outcomes for B and C.
    assert results[10.0] == results[20.0] == results[40.0]


async def test_sustained_arrivals_S_contention_completes() -> None:
    h = Harness.build(concurrency=2, delay=0.5)
    _track_eligibility(h)
    named = await _sustained(h, 20.0, extra=[(1.0, "b.test")],
                             service={"setup": 0.05, "write": 0.01, "response": 1.0})
    await _complete_then_drain(h, [named["b.test"]])
    b = named["b.test"]
    assert b.outcome == "closed"
    _assert_no_newer_overtakes(h, b)
    _assert_drained(h)


async def test_cancellation_during_sustained_run() -> None:
    h = Harness.build(concurrency=1, delay=0.5)
    _track_eligibility(h)
    named = await _sustained(h, 20.0, extra=[(1.0, "b.test"), (3.0, "c.test")],
                             service={"setup": 0.3, "write": 0.01, "response": 0.2},
                             overrides={"c.test": {"setup": 1e6}},   # C stays in setup, holding P
                             cancel=random.Random(7))  # noqa: S311
    c = named["c.test"]
    await h.time.run_until(h.time.now() + 50, idle=lambda: c.admitted_at is not None)
    assert c.admitted_at is not None and c.task is not None and not c.task.done()
    assert c.ticket is not None and c.ticket.holds_P
    c.task.cancel()
    await _complete_then_drain(h, [named["b.test"], c])
    assert named["b.test"].outcome == "closed"
    _assert_no_newer_overtakes(h, named["b.test"])
    assert c.outcome == "aborted:CancelledError" and c.ticket is not None
    assert c.ticket.state is TicketState.ABORTED and not c.ticket.holds_P
    assert any(e.outcome == "aborted:CancelledError" for e in h.exchanges if e.host == "a.test")
    _assert_drained(h)


async def test_shutdown_during_sustained_run() -> None:
    h = Harness.build(concurrency=1, delay=0.5)
    _track_eligibility(h)
    await _sustained(h, 20.0, extra=[(1.0, "b.test")],
                     service={"setup": 0.05, "write": 0.01, "response": 0.2})
    closing_at = h.time.now()
    admissions_before = h.scheduler.metrics.admissions
    grants_before = h.scheduler.metrics.grants
    await h.scheduler.shutdown()
    await h.time.settle()
    assert h.scheduler.metrics.admissions == admissions_before
    await h.time.run_until(closing_at + 10_000, idle=h.all_done)
    # Nothing admitted or granted after shutdown began.
    assert all(at <= closing_at for at, _ in _admission_log(h))
    assert h.scheduler.metrics.grants >= grants_before
    assert all(at <= closing_at for at, _ in _grant_log(h))
    waiting = [e for e in h.exchanges if e.outcome == "aborted:TransportClosedError"]
    assert waiting, "queued tickets must be released by shutdown"
    _assert_drained(h)


async def test_older_backlog_goes_first_documented_limit() -> None:
    h = Harness.build(concurrency=1, delay=1.0)
    _track_eligibility(h)
    backlog = [h.submit("a.test", write=0.01) for _ in range(5)]   # all older than B
    await h.time.settle()
    b = h.submit("b.test")
    await h.time.run_until(1_000, idle=h.all_done)
    assert b.outcome == "closed" and b.ticket is not None
    ahead = [t for at, t in _admission_log(h) if t.seq < b.ticket.seq
             and at <= (b.admitted_at or 0)]
    assert all(t.host == "a.test" for t in ahead)                  # only OLDER tickets went first
    assert [e.outcome for e in backlog] == ["closed"] * 5
    _assert_drained(h)


async def test_non_host_eligible_head_does_not_block_other_hosts() -> None:
    h = Harness.build(concurrency=1, delay=10.0)
    first = h.submit("a.test")
    await asyncio.wait_for(first.task, 5)                          # a.test now due at t=10
    a2 = h.submit("a.test")                                        # older, but NOT host-eligible
    b = h.submit("b.test")                                         # newer, host-eligible
    await h.time.settle()
    assert b.admitted_at == 0.0 and a2.admitted_at is None         # P2: no head-of-line blocking
    await h.time.run_until(100, idle=h.all_done)
    assert a2.admitted_at == 10.0
    _assert_drained(h)


# ---------------------------------------------------------------- age order ≠ wake order
# asyncio.Condition wakes waiters in the order they (re-)entered wait(). These scenarios make that
# order DIFFER from ticket age, so a scheduler relying on wake order would pick the wrong ticket.

async def test_admission_follows_age_not_condition_wake_order() -> None:
    h = Harness.build(concurrency=1, delay=5.0)
    s = h.scheduler
    prev_a = h.submit("a.test")                       # a.test write ends at t=0 → due at 5
    await asyncio.wait_for(prev_a.task, 5)
    await h.time.advance_to(1.0)
    prev_b = h.submit("b.test")                       # b.test write ends at t=1 → due at 6
    await h.time.settle()
    await asyncio.wait_for(prev_b.task, 5)
    holder = ExchangeTicket(owner=h.owner, host="z.test", origin=("z.test", 80),
                            owner_task=asyncio.current_task())
    await s.admit(holder)                             # P_free == 0 from now on
    older_b = h.submit("b.test")                      # OLDER (smaller seq), due at 6
    newer_a = h.submit("a.test")                      # NEWER, due at 5
    await h.time.settle()
    assert older_b.ticket is not None and newer_a.ticket is not None
    assert older_b.ticket.seq < newer_a.ticket.seq
    await h.time.advance_to(7.0)  # A re-enters wait() at 5, B at 6: wake order is A then B
    await s.finish(holder, ok=False)                  # free P
    await h.time.run_until(100, idle=h.all_done)
    admitted = [t for _, t in _admission_log(h)]
    # Age order wins over the condition's wake order: the older B is admitted before newer A.
    assert admitted.index(older_b.ticket) < admitted.index(newer_a.ticket)
    assert older_b.admitted_at == 7.0
    _assert_drained(h)


async def test_grant_follows_age_not_condition_wake_order() -> None:
    h = Harness.build(concurrency=2, delay=0.0)
    s = h.scheduler
    holders = [h.submit(f"hold{i}.test", response=1e6) for i in range(2)]   # hold both S
    await h.time.settle()
    assert s.S_free == 0
    # A ticket that changes state and then waits re-enters the condition AHEAD of the waiters it
    # just woke, so whoever entered grant-waiting LAST is woken FIRST. Make that the newer one.
    older_x = h.submit("x.test", setup=1.0)           # older; enters grant-waiting at t=1
    newer_y = h.submit("y.test", setup=10.0)          # newer; enters grant-waiting at t=10
    await h.time.settle()                             # both admitted at t=0, now in setup
    await h.time.advance_to(1.0)
    await h.time.advance_to(10.0)                     # wake order is now Y, then X
    await h.time.advance_to(11.0)
    assert older_x.ticket is not None and newer_y.ticket is not None
    assert older_x.ticket.seq < newer_y.ticket.seq
    assert older_x.ticket.state is TicketState.GRANT_PENDING
    assert newer_y.ticket.state is TicketState.GRANT_PENDING
    assert holders[0].task is not None
    holders[0].task.cancel()                          # frees one S
    await h.time.settle()
    assert holders[1].task is not None
    holders[1].task.cancel()
    await h.time.run_until(100, idle=h.all_done)
    granted = [t for _, t in _grant_log(h)]
    # Age order wins over the condition's wake order: the older X is granted before newer Y.
    assert granted.index(older_x.ticket) < granted.index(newer_y.ticket)
    assert older_x.outcome == newer_y.outcome == "closed"
    _assert_drained(h)
