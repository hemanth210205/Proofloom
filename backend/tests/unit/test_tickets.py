"""Exchange tickets: ownership, lifecycle, exactly-once gating, connection binding (fail closed)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpcore
import pytest

from proofloom.tools import net_guard
from proofloom.tools.net_guard import GatedStream, SafeTransport
from proofloom.tools.scheduling import (
    ConcurrentWriteError,
    ExchangeTicket,
    ExpiredTicketError,
    NestedExchangeError,
    RebindError,
    TicketMismatchError,
    TicketState,
    TicketStateError,
    UngatedDispatchError,
    current_ticket,
)
from proofloom.tools.urls import request_url
from tests.unit.netfixtures import FakeResolver, LocalServer, allow_loopback, settings_for


class FakeStream(httpcore.AsyncNetworkStream):
    def __init__(self, write_delay: float = 0.0) -> None:
        self.writes: list[bytes] = []
        self.write_delay = write_delay

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return b""

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        if self.write_delay:
            await asyncio.sleep(self.write_delay)
        self.writes.append(buffer)

    async def aclose(self) -> None:
        return None

    async def start_tls(self, *a: Any, **k: Any) -> httpcore.AsyncNetworkStream:
        return FakeStream(self.write_delay)

    def get_extra_info(self, info: str) -> Any:
        return None


def _gated(transport: SafeTransport, *, origin: tuple[str, int] = ("h.test", 80),
           cid: str = "conn-1", write_delay: float = 0.0) -> tuple[GatedStream, FakeStream]:
    inner = FakeStream(write_delay)
    return GatedStream(inner, transport=transport, origin=origin, connection_id=cid), inner


async def _admitted(transport: SafeTransport, host: str = "h.test") -> ExchangeTicket:
    t = ExchangeTicket(owner=transport, host=host, origin=(host, 80),
                       owner_task=asyncio.current_task())
    await transport.scheduler.admit(t)
    return t


@pytest.fixture
async def transport() -> Any:
    t = SafeTransport(settings_for(80))
    yield t
    await t.aclose()


# ---------------------------------------------------------------- ownership

async def test_write_without_ticket_is_refused(transport: SafeTransport) -> None:
    stream, inner = _gated(transport)
    with pytest.raises(UngatedDispatchError):
        await stream.write(b"GET / HTTP/1.1\r\n\r\n")
    assert inner.writes == []


async def test_ticket_of_another_transport_is_refused(transport: SafeTransport) -> None:
    other = SafeTransport(settings_for(80))
    try:
        t = await _admitted(other)
        token = current_ticket.set(t)
        try:
            stream, inner = _gated(transport)
            with pytest.raises(TicketMismatchError):
                await stream.write(b"x")
            assert inner.writes == [] and t.state is TicketState.ADMITTED
        finally:
            current_ticket.reset(token)
    finally:
        await other.aclose()


async def test_ticket_for_another_origin_is_refused(transport: SafeTransport) -> None:
    t = await _admitted(transport)
    token = current_ticket.set(t)
    try:
        stream, inner = _gated(transport, origin=("other.test", 80))
        with pytest.raises(TicketMismatchError):
            await stream.write(b"x")
        assert inner.writes == []
    finally:
        current_ticket.reset(token)


async def test_child_task_inheriting_context_is_refused(transport: SafeTransport) -> None:
    t = await _admitted(transport)
    token = current_ticket.set(t)
    try:
        stream, inner = _gated(transport)
        child = asyncio.ensure_future(stream.write(b"x"))   # copies the context, other task
        with pytest.raises(TicketMismatchError):
            await child
        assert inner.writes == [] and t.state is TicketState.ADMITTED
    finally:
        current_ticket.reset(token)


# ---------------------------------------------------------------- state machine & exactly-once

@pytest.mark.parametrize("state", [TicketState.CREATED, TicketState.QUEUED])
async def test_write_before_admission_is_refused(transport: SafeTransport,
                                                 state: TicketState) -> None:
    t = ExchangeTicket(owner=transport, host="h.test", origin=("h.test", 80),
                       owner_task=asyncio.current_task(), state=state)
    token = current_ticket.set(t)
    try:
        stream, inner = _gated(transport)
        with pytest.raises(TicketStateError):
            await stream.write(b"x")
        assert inner.writes == []
    finally:
        current_ticket.reset(token)


@pytest.mark.parametrize("state", [TicketState.CLOSED, TicketState.ABORTED])
async def test_terminal_ticket_is_expired(transport: SafeTransport, state: TicketState) -> None:
    t = ExchangeTicket(owner=transport, host="h.test", origin=("h.test", 80),
                       owner_task=asyncio.current_task(), state=state)
    token = current_ticket.set(t)
    try:
        stream, inner = _gated(transport)
        with pytest.raises(ExpiredTicketError):
            await stream.write(b"x")
        assert inner.writes == []
    finally:
        current_ticket.reset(token)


async def test_first_write_gated_exactly_once_then_same_connection_allowed(
    transport: SafeTransport,
) -> None:
    t = await _admitted(transport)
    token = current_ticket.set(t)
    try:
        stream, inner = _gated(transport, cid="conn-A")
        await stream.write(b"GET / HTTP/1.1\r\n\r\n")       # headers: the dispatch grant
        await stream.write(b"")                               # EndOfMessage: no new grant
        assert transport.scheduler.metrics.grants == 1
        assert t.state is TicketState.DISPATCHED and t.connection_id == "conn-A"
        assert inner.writes == [b"GET / HTTP/1.1\r\n\r\n", b""]
        other, other_inner = _gated(transport, cid="conn-B")
        with pytest.raises(TicketMismatchError):
            await other.write(b"x")                           # rebinding to another connection
        assert other_inner.writes == [] and t.connection_id == "conn-A"
    finally:
        current_ticket.reset(token)
        await transport.scheduler.finish(t, ok=True)


async def test_bind_connection_is_write_once() -> None:
    t = ExchangeTicket(owner=object(), host="h", origin=("h", 80), owner_task=None)
    t.bind_connection("c1")
    with pytest.raises(RebindError):
        t.bind_connection("c2")
    assert t.connection_id == "c1"


async def test_concurrent_first_writes_one_grant_no_rebind(
    transport: SafeTransport, monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = await _admitted(transport)
    sentinel = object()
    t.owner_task = sentinel  # type: ignore[assignment]
    monkeypatch.setattr(net_guard, "_current_task", lambda: sentinel)  # simulate a buggy caller
    token = current_ticket.set(t)
    try:
        s1, inner1 = _gated(transport, cid="conn-1")
        s2, inner2 = _gated(transport, cid="conn-2")
        cond = transport.scheduler.cond
        async with cond:                       # both pass the pre-check (ADMITTED), then queue
            w1 = asyncio.ensure_future(s1.write(b"one"))
            w2 = asyncio.ensure_future(s2.write(b"two"))
            await asyncio.sleep(0)
        results = await asyncio.gather(w1, w2, return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        assert len(errors) == 1 and isinstance(errors[0], ConcurrentWriteError)
        assert transport.scheduler.metrics.grants == 1
        winner = "conn-1" if results[0] is None else "conn-2"
        assert t.connection_id == winner
        assert sorted([inner1.writes, inner2.writes]) == [[], [b"one" if winner == "conn-1"
                                                              else b"two"]]
    finally:
        current_ticket.reset(token)
        await transport.scheduler.finish(t, ok=True)


async def test_write_during_dispatching_is_concurrent_write(
    transport: SafeTransport, monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = await _admitted(transport)
    sentinel = object()
    t.owner_task = sentinel  # type: ignore[assignment]
    monkeypatch.setattr(net_guard, "_current_task", lambda: sentinel)
    token = current_ticket.set(t)
    try:
        s1, _ = _gated(transport, cid="conn-1", write_delay=0.2)
        s2, inner2 = _gated(transport, cid="conn-2")
        first = asyncio.ensure_future(s1.write(b"one"))
        await asyncio.sleep(0.05)
        assert t.state is TicketState.DISPATCHING
        with pytest.raises(ConcurrentWriteError):
            await s2.write(b"two")
        await first
        assert t.connection_id == "conn-1" and inner2.writes == []
    finally:
        current_ticket.reset(token)
        await transport.scheduler.finish(t, ok=True)


async def test_tls_wrapping_preserves_identity_and_gating(transport: SafeTransport) -> None:
    stream, _ = _gated(transport, cid="conn-T")
    tls = await stream.start_tls(None)  # type: ignore[arg-type]
    assert isinstance(tls, GatedStream)
    assert (tls.connection_id, tls.origin) == ("conn-T", ("h.test", 80))
    with pytest.raises(UngatedDispatchError):
        await tls.write(b"x")                                   # still gated after TLS
    t = await _admitted(transport)
    token = current_ticket.set(t)
    try:
        await tls.write(b"GET")
        assert t.connection_id == "conn-T" and transport.scheduler.metrics.grants == 1
    finally:
        current_ticket.reset(token)
        await transport.scheduler.finish(t, ok=True)


# ---------------------------------------------------------------- lifecycle via the transport

async def test_ticket_lifecycle_through_stream_and_expiry() -> None:
    async with LocalServer() as srv:
        transport = SafeTransport(settings_for(srv.port), resolver=FakeResolver(
            default=["127.0.0.1"]), policy=allow_loopback)
        url = request_url(srv.url("site.test"))
        timeouts = {"connect": 2.0, "read": 2.0, "write": 2.0, "pool": 2.0}
        captured: list[ExchangeTicket] = []
        try:
            async with transport.stream(url, [], timeouts) as response:
                captured.append(current_ticket.get())             # type: ignore[arg-type]
                async for _ in response.aiter_stream():
                    pass
            assert current_ticket.get() is None                   # ContextVar reset
            t = captured[0]
            assert t.state is TicketState.CLOSED and not t.holds_P and not t.holds_S
            # Reusing the expired ticket fails closed.
            token = current_ticket.set(t)
            try:
                stream, inner = _gated(transport, origin=t.origin)
                with pytest.raises(ExpiredTicketError):
                    await stream.write(b"x")
            finally:
                current_ticket.reset(token)

            # Failure inside the exchange → ABORTED; still reset.
            with pytest.raises(RuntimeError):
                async with transport.stream(url, [], timeouts):
                    captured.append(current_ticket.get())         # type: ignore[arg-type]
                    raise RuntimeError("consumer failed")
            assert captured[1].state is TicketState.ABORTED and current_ticket.get() is None

            # Cancellation → ABORTED.
            async def cancelled_exchange() -> None:
                async with transport.stream(url, [], timeouts):
                    captured.append(current_ticket.get())         # type: ignore[arg-type]
                    await asyncio.sleep(10)

            task = asyncio.ensure_future(cancelled_exchange())
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            assert captured[2].state is TicketState.ABORTED
            assert transport.scheduler.S_free == transport.scheduler.S_cap
            assert transport.scheduler.P_free == transport.scheduler.P_cap
        finally:
            await transport.aclose()


async def test_nested_exchange_is_refused() -> None:
    async with LocalServer() as srv:
        transport = SafeTransport(settings_for(srv.port), resolver=FakeResolver(
            default=["127.0.0.1"]), policy=allow_loopback)
        url = request_url(srv.url("site.test"))
        timeouts = {"connect": 2.0, "read": 2.0, "write": 2.0, "pool": 2.0}
        try:
            async with transport.stream(url, [], timeouts):
                with pytest.raises(NestedExchangeError):
                    async with transport.stream(url, [], timeouts):
                        pass
        finally:
            await transport.aclose()
