"""SSRF guard: IP policy, a network backend that binds resolution → validation → connection, the
gated stream that enforces dispatch-boundary scheduling, and the owned httpcore pool.

Security boundary (httpx 0.28.1 / httpcore 1.0.9, pinned; see test_safe_transport.py):
* httpcore dials ``network_backend.connect_tcp(host=<origin host>)`` and then calls
  ``start_tls(server_hostname=<origin host>)``. TLS hostname verification therefore always uses the
  URL's hostname, while ``SafeNetworkBackend`` dials only the vetted IP literal.
* Every request byte is written through ``GatedStream.write`` in the requesting task, so the first
  write of each exchange is the dispatch boundary (tools/scheduling.py).
* No httpx client or transport is used: no cookies, auth, environment proxies or redirects.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import ssl
import typing
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager

import certifi
import httpcore
import httpx

from proofloom.core.config import FetchSettings
from proofloom.tools.scheduling import (
    TERMINAL,
    Clock,
    ConcurrentWriteError,
    ExchangeTicket,
    ExpiredTicketError,
    NestedExchangeError,
    Scheduler,
    TicketMismatchError,
    TicketState,
    TicketStateError,
    Timer,
    TransportClosedError,
    UngatedDispatchError,
    current_ticket,
)
from proofloom.tools.urls import effective_port, host_header

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Indirection used by the owner-task check (lets a test simulate a buggy caller without patching
# the asyncio module globally).
_current_task = asyncio.current_task

_NAT64_WKP = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


# ---------------------------------------------------------------------- errors


class BlockedDestinationError(httpcore.ConnectError):
    """Destination refused by policy (blocked address, mixed answers, scope id, port)."""

    def __init__(self, reason: str = "blocked_address") -> None:
        super().__init__(reason)
        self.reason = reason


class ResolutionError(httpcore.ConnectError):
    """DNS resolution failed or returned nothing usable."""


class PeerMismatchError(BlockedDestinationError):
    """The connected peer is not the vetted address."""

    def __init__(self) -> None:
        super().__init__("blocked_address")


# ---------------------------------------------------------------------- IP policy


def _parse_ip(value: str) -> IPAddress:
    return ipaddress.ip_address(value)


def is_public_address(ip: IPAddress) -> bool:
    """True only for globally routable unicast addresses, after unwrapping embedded IPv4."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id:
            return False
        if ip.ipv4_mapped is not None:
            return is_public_address(ip.ipv4_mapped)
        if ip in _NAT64_LOCAL:
            return False
        if ip in _NAT64_WKP:
            return is_public_address(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        if ip in _IPV4_COMPATIBLE:
            # ::/96 (incl. ::, ::1 and deprecated IPv4-compatible ::a.b.c.d) is never global here.
            return False
        if ip.sixtofour is not None or ip.teredo is not None:
            return False
    return ip.is_global and not ip.is_multicast


Policy = Callable[[IPAddress], bool]
Resolver = Callable[[str, int], Awaitable[list[str]]]


async def system_resolver(host: str, port: int) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    out: list[str] = []
    for family, _type, _proto, _canon, sockaddr in infos:
        addr = str(sockaddr[0])
        if family == socket.AF_INET6 and len(sockaddr) >= 4 and sockaddr[3] and "%" not in addr:
            addr = f"{addr}%{sockaddr[3]}"  # keep the scope id visible to the policy
        if addr not in out:
            out.append(addr)
    return out


def _normalise_peer(value: object) -> IPAddress | None:
    """Connected peer address from ``server_addr``; None if unknown or scoped."""
    if not isinstance(value, tuple) or not value:
        return None
    try:
        ip = _parse_ip(str(value[0]))
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id or (len(value) >= 4 and value[3]):
            return None
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
    return ip


def _same_address(a: IPAddress, b: IPAddress) -> bool:
    def unwrap(ip: IPAddress) -> IPAddress:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        return ip

    return unwrap(a) == unwrap(b)


# ---------------------------------------------------------------------- gated stream


class GatedStream(httpcore.AsyncNetworkStream):
    """Network stream whose request writes are gated by an exchange ticket (fail closed)."""

    def __init__(self, inner: httpcore.AsyncNetworkStream, *, transport: SafeTransport,
                 origin: tuple[str, int], connection_id: str) -> None:
        self._inner = inner
        self._transport = transport
        self.origin = origin
        self.connection_id = connection_id

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return await self._inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        t = current_ticket.get()
        if t is None:
            raise UngatedDispatchError("request write without an exchange ticket")
        if t.owner is not self._transport or t.origin != self.origin:
            raise TicketMismatchError("ticket belongs to another transport or origin")
        if t.owner_task is not _current_task():
            raise TicketMismatchError("ticket used outside its owning task")
        if t.state in TERMINAL:
            raise ExpiredTicketError("ticket is no longer valid")
        if t.state in (TicketState.CREATED, TicketState.QUEUED):
            raise TicketStateError("write before admission")
        if t.state in (TicketState.GRANT_PENDING, TicketState.DISPATCHING):
            raise ConcurrentWriteError("first request write already in progress")
        if t.state is TicketState.DISPATCHED:
            if t.connection_id != self.connection_id:
                raise TicketMismatchError("connection rebinding")
            await self._inner.write(buffer, timeout)  # later writes of the same request
            return
        # ADMITTED: first request write — the dispatch boundary.
        await self._transport.scheduler.dispatch(
            t, self.connection_id, lambda: self._inner.write(buffer, timeout))

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def start_tls(self, ssl_context: ssl.SSLContext, server_hostname: str | None = None,
                        timeout: float | None = None) -> httpcore.AsyncNetworkStream:  # noqa: ASYNC109
        inner = await self._inner.start_tls(ssl_context, server_hostname, timeout)
        return GatedStream(inner, transport=self._transport, origin=self.origin,
                           connection_id=self.connection_id)

    def get_extra_info(self, info: str) -> typing.Any:
        return self._inner.get_extra_info(info)


# ---------------------------------------------------------------------- network backend


class SafeNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve once → validate every address → dial only vetted IP literals → verify the peer."""

    def __init__(self, *, transport: SafeTransport, allowed_ports: Iterable[int],
                 resolver: Resolver | None = None, policy: Policy | None = None,
                 inner: httpcore.AsyncNetworkBackend | None = None) -> None:
        self._transport = transport
        self.allowed_ports = frozenset(allowed_ports)
        self.resolver: Resolver = resolver or system_resolver
        self.policy: Policy = policy or is_public_address
        self.inner: httpcore.AsyncNetworkBackend = inner or httpcore.AnyIOBackend()

    async def _resolve(self, host: str, port: int, timeout: float | None) -> list[IPAddress]:  # noqa: ASYNC109
        try:
            return [_parse_ip(host)]                 # IP literal: no resolution at all
        except ValueError:
            pass
        try:
            async with asyncio.timeout(timeout):
                answers = await self.resolver(host, port)
        except TimeoutError as exc:
            raise httpcore.ConnectTimeout("dns_timeout") from exc
        except OSError as exc:
            raise ResolutionError("dns_failure") from exc
        addresses: list[IPAddress] = []
        for answer in answers:
            try:
                addresses.append(_parse_ip(answer))
            except ValueError as exc:
                raise ResolutionError("dns_failure") from exc
        if not addresses:
            raise ResolutionError("dns_failure")
        return addresses

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,  # noqa: ASYNC109
                          local_address: str | None = None,
                          socket_options: typing.Iterable[typing.Any] | None = None,
                          ) -> httpcore.AsyncNetworkStream:
        if self._transport.closing:
            raise TransportClosedError("transport is closing")
        if port not in self.allowed_ports:
            raise BlockedDestinationError("port_not_allowed")
        loop = asyncio.get_running_loop()
        started = loop.time()
        addresses = await self._resolve(host, port, timeout)
        if any(not self.policy(ip) for ip in addresses):   # mixed answers refuse the whole host
            raise BlockedDestinationError("blocked_address")
        last_error: Exception | None = None
        for ip in addresses:
            if self._transport.closing:              # shutdown began while resolving: no dial
                raise TransportClosedError("transport is closing")
            remaining = None if timeout is None else max(0.001, timeout - (loop.time() - started))
            try:
                stream = await self.inner.connect_tcp(
                    host=str(ip), port=port, timeout=remaining, local_address=local_address,
                    socket_options=socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_error = exc
                continue                              # next VETTED address; never the hostname
            peer = _normalise_peer(stream.get_extra_info("server_addr"))
            if peer is None or not _same_address(peer, ip):
                await stream.aclose()
                raise PeerMismatchError()
            if self._transport.closing:              # shutdown began during the dial
                await stream.aclose()
                raise TransportClosedError("transport is closing")
            return GatedStream(stream, transport=self._transport,
                               origin=(host.lower(), port), connection_id=uuid.uuid4().hex)
        if isinstance(last_error, httpcore.ConnectTimeout):
            raise last_error
        raise httpcore.ConnectError("connect_failed") from last_error

    async def connect_unix_socket(self, path: str, timeout: float | None = None,  # noqa: ASYNC109
                                  socket_options: typing.Iterable[typing.Any] | None = None,
                                  ) -> httpcore.AsyncNetworkStream:
        raise BlockedDestinationError("blocked_address")

    async def sleep(self, seconds: float) -> None:
        await self.inner.sleep(seconds)


# ---------------------------------------------------------------------- transport


def default_ssl_context() -> ssl.SSLContext:
    """certifi CAs, hostname checking, CERT_REQUIRED, TLS >= 1.2. Ignores SSL_CERT_FILE/DIR."""
    ctx = ssl.create_default_context(cafile=certifi.where())
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


class SafeTransport:
    """Owns exactly one httpcore pool whose only network path is ``SafeNetworkBackend``."""

    def __init__(self, settings: FetchSettings, *, resolver: Resolver | None = None,
                 policy: Policy | None = None, ssl_context: ssl.SSLContext | None = None,
                 inner_backend: httpcore.AsyncNetworkBackend | None = None,
                 clock: Clock | None = None, timer: Timer | None = None,
                 record: bool = False) -> None:
        self.settings = settings
        self._closing = False
        self._close_task: asyncio.Future[None] | None = None
        concurrency = settings.concurrency
        self.scheduler = Scheduler(
            concurrency=concurrency, delay=settings.per_domain_delay_seconds, clock=clock,
            timer=timer, is_closing=lambda: self._closing, record=record)
        self.backend = SafeNetworkBackend(
            transport=self, allowed_ports=settings.allowed_ports, resolver=resolver,
            policy=policy, inner=inner_backend)
        self.max_connections = concurrency + self.scheduler.P_cap
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context or default_ssl_context(),
            proxy=None,
            max_connections=self.max_connections,
            max_keepalive_connections=concurrency,
            http1=True,
            http2=False,
            retries=0,
            network_backend=self.backend,
        )

    @property
    def closing(self) -> bool:
        return self._closing

    @property
    def pool(self) -> httpcore.AsyncConnectionPool:
        return self._pool

    @asynccontextmanager
    async def stream(self, url: httpx.URL, headers: list[tuple[bytes, bytes]],
                     timeouts: dict[str, float]) -> AsyncIterator[httpcore.Response]:
        if self._closing:                          # checked before the first await
            raise TransportClosedError("transport is closed")
        active = current_ticket.get()
        if active is not None and active.state not in TERMINAL:
            raise NestedExchangeError("an exchange is already active in this context")
        host = url.raw_host.decode("ascii").lower()
        ticket = ExchangeTicket(owner=self, host=host, origin=(host, effective_port(url)),
                                owner_task=asyncio.current_task())
        token = current_ticket.set(ticket)
        ok = False
        try:
            try:
                await self.scheduler.admit(ticket)
                target = httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port,
                                      target=url.raw_path)
                async with self._pool.stream(
                    b"GET", target, headers=[(b"Host", host_header(url)), *headers],
                    extensions={"timeout": timeouts},
                ) as response:
                    yield response
                ok = True
            except (TransportClosedError, asyncio.CancelledError):
                raise
            except Exception as exc:
                if self._closing:
                    raise TransportClosedError("transport closed during the exchange") from exc
                raise
        finally:
            try:
                await self.scheduler.finish(ticket, ok)
            finally:
                current_ticket.reset(token)

    async def aclose(self) -> None:
        self._closing = True                       # synchronous: no new admission/grant/dispatch
        if self._close_task is None:
            self._close_task = asyncio.ensure_future(self._close())
        await asyncio.shield(self._close_task)     # a cancelled caller cannot abort the close

    async def _close(self) -> None:
        await self.scheduler.shutdown()            # wakes every waiter (they raise)
        await self._pool.aclose()
