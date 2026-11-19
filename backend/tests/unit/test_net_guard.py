"""SSRF guard: IP policy table and the resolve → validate → dial-vetted-IP → verify-peer binding."""

from __future__ import annotations

import asyncio
import ipaddress

import httpcore
import pytest

from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.net_guard import (
    BlockedDestinationError,
    PeerMismatchError,
    SafeNetworkBackend,
    SafeTransport,
    _normalise_peer,
    is_public_address,
)
from proofloom.tools.scheduling import TransportClosedError
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    SpyBackend,
    allow_loopback,
    make_fetcher,
    settings_for,
)

BLOCKED = [
    "127.0.0.1", "127.255.255.254", "10.0.0.1", "172.16.0.1", "172.31.255.255", "192.168.1.1",
    "169.254.169.254", "169.254.0.1", "100.64.0.1", "100.127.255.254", "198.18.0.1",
    "192.0.2.1", "198.51.100.1", "203.0.113.1", "224.0.0.1", "239.255.255.250",
    "255.255.255.255", "0.0.0.0", "0.1.2.3", "240.0.0.1",  # noqa: S104
    "::1", "::", "fc00::1", "fd00::1", "fd00:ec2::254", "fe80::1", "ff02::1", "ff05::2",
    "2001:db8::1",
    "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254", "::ffff:192.168.0.1",
    "64:ff9b::7f00:1", "64:ff9b::a00:1", "64:ff9b::a9fe:a9fe", "64:ff9b:1::1",
    "2002:7f00:1::", "2002:808:808::", "2001::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2",
    "::7f00:1", "::808:808", "fe80::1%3",
]
ALLOWED = ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700::1111", "2a00:1450:4001::200e",
           "::ffff:8.8.8.8", "64:ff9b::808:808"]


@pytest.mark.parametrize("addr", BLOCKED)
def test_policy_blocks(addr: str) -> None:
    assert not is_public_address(ipaddress.ip_address(addr))


@pytest.mark.parametrize("addr", ALLOWED)
def test_policy_allows(addr: str) -> None:
    assert is_public_address(ipaddress.ip_address(addr))


@pytest.mark.parametrize(("peer", "expected"), [
    (("127.0.0.1", 80), "127.0.0.1"),
    (("::ffff:127.0.0.1", 80, 0, 0), "127.0.0.1"),
    (("2606:4700::1111", 443, 0, 0), "2606:4700::1111"),
    (("fe80::1", 80, 0, 3), None),            # scoped peer: fail closed
    (None, None),
    ((), None),
    (("not-an-ip", 1), None),
])
def test_peer_normalisation(peer: object, expected: str | None) -> None:
    got = _normalise_peer(peer)
    assert (str(got) if got is not None else None) == expected


# ---------------------------------------------------------------- binding (local server)

async def _fetch(server: LocalServer, host: str, *, resolver: FakeResolver, policy=allow_loopback,  # noqa: ANN001
                 inner: SpyBackend | None = None, path: str = "/") -> FetchResult | FetchFailure:
    fetcher = make_fetcher(settings_for(server.port), resolver=resolver, policy=policy,
                           inner=inner)
    try:
        return await fetcher.fetch(server.url(host, path))
    finally:
        await fetcher.aclose()


async def test_inner_backend_only_ever_receives_ip_literals() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        r = await _fetch(srv, "site.test", resolver=FakeResolver({"site.test": ["127.0.0.1"]}),
                         inner=spy)
        assert isinstance(r, FetchResult)
        assert spy.dials == [("127.0.0.1", srv.port)]
        for host, _ in spy.dials:
            ipaddress.ip_address(host)  # raises if a hostname ever reached the dialler


async def test_hostname_resolving_to_loopback_blocked_by_default_policy() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        r = await _fetch(srv, "evil.test", resolver=FakeResolver({"evil.test": ["127.0.0.1"]}),
                         policy=is_public_address, inner=spy)
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.BLOCKED_ADDRESS
        assert spy.dials == [] and srv.connections == []


@pytest.mark.parametrize("answers", [
    ["127.0.0.1", "10.0.0.1"],        # one allowed, one private
    ["10.0.0.1", "127.0.0.1"],
    ["127.0.0.1", "169.254.169.254"],
    ["127.0.0.1", "fe80::1%3"],       # scoped answer
    ["127.0.0.1", "::ffff:10.0.0.1"],
])
async def test_mixed_or_scoped_answers_refuse_the_whole_host(answers: list[str]) -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        r = await _fetch(srv, "mixed.test", resolver=FakeResolver({"mixed.test": answers}),
                         inner=spy)
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.BLOCKED_ADDRESS
        assert spy.dials == [] and srv.connections == []


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "[::ffff:127.0.0.1]",
                                  "[64:ff9b::7f00:1]", "169.254.169.254", "[fd00:ec2::254]"])
async def test_ip_literals_blocked_without_resolution(host: str) -> None:
    async with LocalServer() as srv:
        resolver = FakeResolver(default=["8.8.8.8"])
        spy = SpyBackend()
        r = await _fetch(srv, host, resolver=resolver, policy=is_public_address, inner=spy)
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.BLOCKED_ADDRESS
        assert resolver.calls == [] and spy.dials == []


async def test_dns_rebinding_cannot_take_effect() -> None:
    # 1st resolution: allowed loopback; 2nd and later: a blocked address.
    resolver = FakeResolver({"rebind.test": lambda n: ["127.0.0.1"] if n == 0 else ["10.0.0.1"]})
    async with LocalServer() as srv:
        spy = SpyBackend()
        fetcher = make_fetcher(settings_for(srv.port), resolver=resolver, inner=spy)
        try:
            r1 = await fetcher.fetch(srv.url("rebind.test", "/"))
            r2 = await fetcher.fetch(srv.url("rebind.test", "/"))   # keep-alive reuse
            assert isinstance(r1, FetchResult) and isinstance(r2, FetchResult)
            assert resolver.calls == ["rebind.test"]                  # resolved exactly once
            assert spy.dials == [("127.0.0.1", srv.port)]             # dialled the vetted IP
            assert len(srv.connections) == 1 and srv.connections[0].requests == 2
            # A new origin (different port) needs a new connection: resolves again → blocked.
            other = await fetcher.fetch(f"http://rebind.test:{srv.port}/?new")
            assert isinstance(other, FetchResult)                     # same origin: reused
            await fetcher.transport.pool.aclose()                     # drop pooled connections
            r3 = await fetcher.fetch(srv.url("rebind.test", "/"))
            assert isinstance(r3, FetchFailure) and r3.reason is FetchFailureReason.BLOCKED_ADDRESS
            assert resolver.calls == ["rebind.test", "rebind.test"]
            assert spy.dials == [("127.0.0.1", srv.port)]             # the blocked IP never dialled
        finally:
            await fetcher.aclose()


async def test_all_vetted_addresses_fail_no_hostname_fallback() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        spy.fail_hosts = {"127.0.0.1"}
        resolver = FakeResolver({"down.test": ["127.0.0.1"]})
        r = await _fetch(srv, "down.test", resolver=resolver, inner=spy)
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.CONNECT_FAILED
        assert spy.dials == [("127.0.0.1", srv.port)]   # no further attempt, never "down.test"
        assert resolver.calls == ["down.test"]


@pytest.mark.parametrize("peer", [("127.0.0.2", 1), None, ("::1", 1, 0, 0), ("fe80::1", 1, 0, 3)])
async def test_peer_mismatch_refused_and_closed(peer: object) -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        spy.fake_peer = peer  # type: ignore[assignment]
        r = await _fetch(srv, "peer.test", resolver=FakeResolver({"peer.test": ["127.0.0.1"]}),
                         inner=spy)
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.BLOCKED_ADDRESS
        await asyncio.sleep(0.05)
        assert srv.requests == []                       # nothing was sent on that connection


@pytest.mark.parametrize("peer", [("127.0.0.1", 1), ("::ffff:127.0.0.1", 1, 0, 0)])
async def test_equivalent_peer_representations_accepted(peer: object) -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        spy.fake_peer = peer  # type: ignore[assignment]
        r = await _fetch(srv, "peer.test", resolver=FakeResolver({"peer.test": ["127.0.0.1"]}),
                         inner=spy)
        assert isinstance(r, FetchResult)


async def test_retries_cannot_bypass_the_guard() -> None:
    # Even a pool configured with retries goes through connect_tcp (and so the guard) each time.
    transport = SafeTransport(settings_for(80), resolver=FakeResolver(
        {"retry.test": lambda n: ["127.0.0.1"] if n == 0 else ["10.0.0.1"]}), policy=allow_loopback)
    assert transport.pool._retries == 0  # noqa: SLF001 - pool guard (pinned httpcore)
    backend = transport.backend
    spy = SpyBackend()
    spy.fail_hosts = {"127.0.0.1"}
    backend.inner = spy
    with pytest.raises(httpcore.ConnectError):
        await backend.connect_tcp("retry.test", 80, timeout=1)
    with pytest.raises(BlockedDestinationError):   # the "retry" re-resolves and is re-validated
        await backend.connect_tcp("retry.test", 80, timeout=1)
    assert spy.dials == [("127.0.0.1", 80)]
    await transport.aclose()


async def test_port_checked_before_resolution() -> None:
    resolver = FakeResolver(default=["8.8.8.8"])
    transport = SafeTransport(settings_for(443), resolver=resolver)
    with pytest.raises(BlockedDestinationError) as info:
        await transport.backend.connect_tcp("example.test", 8080, timeout=1)
    assert info.value.reason == "port_not_allowed" and resolver.calls == []
    await transport.aclose()


async def test_dns_failure_and_hanging_resolver() -> None:
    async with LocalServer() as srv:
        r = await _fetch(srv, "nx.test", resolver=FakeResolver({}))
        assert isinstance(r, FetchFailure) and r.reason is FetchFailureReason.DNS_FAILURE
        hanging = FakeResolver({"slow.test": ["127.0.0.1"]})
        hanging.gate = asyncio.Event()                  # never set
        fetcher = make_fetcher(settings_for(srv.port, connect_timeout_seconds=0.2),
                               resolver=hanging)
        try:
            started = asyncio.get_running_loop().time()
            r2 = await fetcher.fetch(srv.url("slow.test"))
            assert isinstance(r2, FetchFailure) and r2.reason is FetchFailureReason.TIMEOUT
            assert asyncio.get_running_loop().time() - started < 1.5
        finally:
            await fetcher.aclose()


async def test_unix_sockets_refused() -> None:
    transport = SafeTransport(settings_for(80))
    with pytest.raises(BlockedDestinationError):
        await transport.backend.connect_unix_socket("/tmp/x.sock")  # noqa: S108
    await transport.aclose()


async def test_closing_checked_on_entry_and_after_dial() -> None:
    async with LocalServer() as srv:
        transport = SafeTransport(settings_for(srv.port),
                                  resolver=FakeResolver(default=["127.0.0.1"]),
                                  policy=allow_loopback)
        backend: SafeNetworkBackend = transport.backend
        spy = SpyBackend()
        spy.delays = {0: 0.2}
        backend.inner = spy
        dial = asyncio.ensure_future(backend.connect_tcp("site.test", srv.port, timeout=2))
        await asyncio.sleep(0.05)
        await transport.aclose()                          # shutdown begins during the dial
        with pytest.raises(TransportClosedError):
            await dial
        with pytest.raises(TransportClosedError):          # entry check
            await backend.connect_tcp("site.test", srv.port, timeout=2)


def test_peer_mismatch_is_blocked_destination() -> None:
    assert issubclass(PeerMismatchError, BlockedDestinationError)
    assert issubclass(BlockedDestinationError, httpcore.ConnectError)
