"""Timer semantics: absolute deadlines, normal return on expiry, genuine cancellation propagates."""

from __future__ import annotations

import asyncio
import time

import pytest

from proofloom.tools.scheduling import RealTimer
from tests.unit.faketime import FakeTime


async def _start_waiter(ft: FakeTime, cond: asyncio.Condition, deadline: float | None,
                        result: dict[str, object]) -> asyncio.Task[None]:
    async def body() -> None:
        async with cond:
            await ft.wait(cond, deadline)
            result["returned_at"] = ft.now()
            result["locked_after"] = cond.locked()
            result["cancelling"] = asyncio.current_task().cancelling()  # type: ignore[union-attr]
            await asyncio.sleep(0)       # further awaits work: no stray CancelledError
            result["ok"] = True

    task = asyncio.ensure_future(body())
    await ft.settle()
    return task


@pytest.mark.parametrize("offset", [0.0, 1e9, 123456.789])
async def test_fake_expiry_returns_normally_with_lock_held(offset: float) -> None:
    ft = FakeTime(offset)
    cond = asyncio.Condition()
    result: dict[str, object] = {}
    task = await _start_waiter(ft, cond, ft.now() + 2.0, result)
    await ft.advance(1.999)
    assert not task.done() and "returned_at" not in result
    await ft.advance(0.001)
    await asyncio.wait_for(task, 1)
    assert result == {"returned_at": offset + 2.0, "locked_after": True, "cancelling": 0,
                      "ok": True}
    assert ft.waiters == [] and len(cond._waiters) == 0  # noqa: SLF001 - leak check (test-only)


async def test_fake_expiry_does_not_cancel_task() -> None:
    ft = FakeTime()
    cond = asyncio.Condition()
    result: dict[str, object] = {}
    task = await _start_waiter(ft, cond, 1.0, result)
    original_cancel = task.cancel
    calls: list[object] = []
    task.cancel = lambda *a, **k: calls.append(a) or original_cancel(*a, **k)  # type: ignore[method-assign]
    await ft.advance(5)
    await asyncio.wait_for(task, 1)
    assert calls == [] and result["ok"] is True


async def test_fake_genuine_cancellation_propagates() -> None:
    ft = FakeTime()
    cond = asyncio.Condition()
    task = await _start_waiter(ft, cond, 10.0, {})
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The lock was re-acquired by Condition.wait and released by the caller's `async with`.
    async with asyncio.timeout(1):
        async with cond:
            assert cond.locked()
    assert ft.waiters == [] and len(cond._waiters) == 0  # noqa: SLF001


async def test_fake_cancellation_and_expiry_same_step() -> None:
    ft = FakeTime()
    cond = asyncio.Condition()
    task = await _start_waiter(ft, cond, 1.0, {})
    task.cancel()
    await ft.advance(5)          # expiry notify lands in the same step as the cancel
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ft.waiters == []


async def test_none_deadline_waits_for_notify_only() -> None:
    ft = FakeTime()
    timed, untimed = asyncio.Condition(), asyncio.Condition()
    r_timed: dict[str, object] = {}
    r_untimed: dict[str, object] = {}
    t_timed = await _start_waiter(ft, timed, 100.0, r_timed)
    t_untimed = await _start_waiter(ft, untimed, None, r_untimed)
    await ft.advance(1e6)                    # time alone wakes only the deadline waiter
    await asyncio.wait_for(t_timed, 1)
    assert not t_untimed.done()
    async with untimed:
        untimed.notify_all()                 # a notify wakes the deadline-less waiter
    await asyncio.wait_for(t_untimed, 1)
    assert r_untimed["ok"] is True and r_untimed["returned_at"] == 1e6
    assert ft.waiters == []


async def test_notify_wakes_before_deadline() -> None:
    ft = FakeTime()
    cond = asyncio.Condition()
    result: dict[str, object] = {}
    task = await _start_waiter(ft, cond, 100.0, result)
    async with cond:
        cond.notify_all()
    await asyncio.wait_for(task, 1)
    assert result["returned_at"] == 0.0 and ft.waiters == []


async def test_fake_spurious_wake_of_cowaiter_rewaits() -> None:
    ft = FakeTime()
    cond = asyncio.Condition()
    woke: list[str] = []

    async def waiter(name: str, deadline: float) -> None:
        async with cond:
            while ft.now() < deadline:          # the documented caller pattern: re-check
                await ft.wait(cond, deadline)
                woke.append(name)

    a = asyncio.ensure_future(waiter("a", 1.0))
    b = asyncio.ensure_future(waiter("b", 3.0))
    await ft.settle()
    await ft.advance(1.0)
    assert a.done() and not b.done()            # b woke spuriously, re-checked, waits again
    assert woke.count("b") <= 1
    await ft.advance(2.0)
    await asyncio.wait_for(b, 1)
    assert ft.waiters == []


async def test_fake_deadline_in_past_returns_immediately() -> None:
    ft = FakeTime(50.0)
    cond = asyncio.Condition()
    async with cond:
        await asyncio.wait_for(ft.wait(cond, 49.0), 1)
    assert ft.waiters == []


class _OffsetClock:
    def __init__(self, offset: float) -> None:
        self.offset = offset

    def now(self) -> float:
        return time.perf_counter() + self.offset


async def test_real_timer_converts_absolute_deadline() -> None:
    clock = _OffsetClock(1e9)
    timer = RealTimer(clock)
    cond = asyncio.Condition()
    async with cond:
        start = time.perf_counter()
        await timer.wait(cond, clock.now() + 0.2)
        elapsed = time.perf_counter() - start
        assert cond.locked()
        assert asyncio.current_task().cancelling() == 0  # type: ignore[union-attr]
    assert 0.2 - 0.03 <= elapsed < 0.3   # 30 ms allows Windows loop-timer resolution


async def test_real_timer_expiry_returns_normally_and_past_deadline_is_immediate() -> None:
    timer = RealTimer(_OffsetClock(0))
    cond = asyncio.Condition()
    async with cond:
        await timer.wait(cond, time.perf_counter() + 0.05)
        assert cond.locked()
        start = time.perf_counter()
        await timer.wait(cond, time.perf_counter() - 1)
        assert time.perf_counter() - start < 0.01


async def test_real_timer_external_cancel_propagates() -> None:
    timer = RealTimer(_OffsetClock(0))
    cond = asyncio.Condition()

    async def body() -> None:
        async with cond:
            await timer.wait(cond, time.perf_counter() + 5)

    task = asyncio.ensure_future(body())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(cond._waiters) == 0  # noqa: SLF001
