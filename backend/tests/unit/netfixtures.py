"""Local network fixtures for the outbound-fetch tests. Everything listens on 127.0.0.1 only;
no test ever reaches the internet.

* ``LocalServer``: a small HTTP/1.1 server (keep-alive, optional TLS) that records the RAW request
  target bytes, headers, connection id, ``perf_counter`` arrival time, concurrency, bytes sent and
  client disconnects. The server runs in the test's event loop, so its clock is the client's clock.
* Fake resolvers (static, stateful, gated), a spy/delay inner network backend, a test IP policy.
"""

from __future__ import annotations

import asyncio
import gzip
import ipaddress
import itertools
import socket
import ssl
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpcore

from proofloom.core.config import FetchSettings
from proofloom.tools.fetcher import SafeFetcher
from proofloom.tools.net_guard import SafeTransport, is_public_address

TLS_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "tls"
LOOPBACK = ipaddress.IPv4Address("127.0.0.1")
_UNSET = object()


# ---------------------------------------------------------------------- server


@dataclass
class Reply:
    status: int = 200
    headers: list[tuple[str, str]] = field(
        default_factory=lambda: [("Content-Type", "text/html; charset=utf-8")])
    body: bytes = b"<html><body>ok</body></html>"
    chunks: list[bytes] | None = None        # sent with Transfer-Encoding: chunked
    delay: float = 0.0                       # before the status line
    stall: float = 0.0                       # after the headers, before the body
    chunk_delay: float = 0.0
    content_length: int | None = None        # declared length override
    close: bool = False


@dataclass
class RecordedRequest:
    method: str
    target: bytes
    headers: dict[str, str]
    raw_header_names: list[str]
    connection: int
    arrival: float
    index: int


@dataclass
class ConnInfo:
    id: int
    opened: float
    closed: float | None = None
    requests: int = 0


Handler = Callable[[RecordedRequest], Reply | Awaitable[Reply]]


class LocalServer:
    def __init__(self, handler: Handler | dict[str, Reply | Handler] | None = None, *,
                 tls: bool = False) -> None:
        self._handler = handler if handler is not None else {"/": Reply()}
        self._tls = tls
        self.requests: list[RecordedRequest] = []
        self.connections: list[ConnInfo] = []
        self.bytes_sent: dict[int, int] = {}
        self.client_gone: set[int] = set()
        self.in_flight = 0
        self.peak = 0
        self._ids = itertools.count(1)
        self._server: asyncio.Server | None = None
        self.port = 0

    async def __aenter__(self) -> LocalServer:
        ctx = None
        if self._tls:
            ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ctx.load_cert_chain(TLS_DIR / "good.test.pem", TLS_DIR / "good.test.key")
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0, ssl=ctx)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    def url(self, host: str = "127.0.0.1", path: str = "/") -> str:
        scheme = "https" if self._tls else "http"
        return f"{scheme}://{host}:{self.port}{path}"

    def targets(self) -> list[bytes]:
        return [r.target for r in self.requests]

    async def _resolve_reply(self, req: RecordedRequest) -> Reply:
        handler = self._handler
        if isinstance(handler, dict):
            path = req.target.split(b"?", 1)[0].decode("latin-1")
            handler = handler.get(path, Reply(status=404, body=b"not found"))
        if isinstance(handler, Reply):
            return handler
        result = handler(req)
        return await result if asyncio.iscoroutine(result) else result  # type: ignore[return-value]

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = ConnInfo(next(self._ids), time.perf_counter())
        self.connections.append(conn)
        try:
            while True:
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError,
                        ssl.SSLError):
                    break
                arrival = time.perf_counter()
                lines = head.decode("latin-1").split("\r\n")
                method, target, _version = lines[0].split(" ", 2)
                names: list[str] = []
                headers: dict[str, str] = {}
                for line in lines[1:]:
                    if not line:
                        continue
                    name, _, value = line.partition(":")
                    names.append(name)
                    headers[name.strip().lower()] = value.strip()
                req = RecordedRequest(method, target.encode("latin-1"), headers, names, conn.id,
                                      arrival, len(self.requests))
                self.requests.append(req)
                conn.requests += 1
                self.in_flight += 1
                self.peak = max(self.peak, self.in_flight)
                try:
                    reply = await self._resolve_reply(req)
                    keep = await self._send(writer, req.index, reply)
                finally:
                    self.in_flight -= 1
                if not keep:
                    break
        except (ConnectionError, ssl.SSLError):
            pass
        finally:
            conn.closed = time.perf_counter()
            try:
                writer.close()
            except Exception:  # noqa: S110 - best effort close of a test socket
                pass

    async def _write(self, writer: asyncio.StreamWriter, index: int, data: bytes) -> None:
        writer.write(data)
        await writer.drain()
        self.bytes_sent[index] = self.bytes_sent.get(index, 0) + len(data)

    async def _send(self, writer: asyncio.StreamWriter, index: int, reply: Reply) -> bool:
        if reply.delay:
            await asyncio.sleep(reply.delay)
        head = [f"HTTP/1.1 {reply.status} X"]
        head += [f"{k}: {v}" for k, v in reply.headers]
        if reply.chunks is not None:
            head.append("Transfer-Encoding: chunked")
        else:
            length = len(reply.body) if reply.content_length is None else reply.content_length
            head.append(f"Content-Length: {length}")
        head.append("Connection: close" if reply.close else "Connection: keep-alive")
        try:
            await self._write(writer, index, ("\r\n".join(head) + "\r\n\r\n").encode("latin-1"))
            if reply.stall:
                await asyncio.sleep(reply.stall)
            if reply.chunks is not None:
                for chunk in reply.chunks:
                    if reply.chunk_delay:
                        await asyncio.sleep(reply.chunk_delay)
                    await self._write(writer, index,
                                      f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                await self._write(writer, index, b"0\r\n\r\n")
            else:
                body = reply.body
                step = 64 * 1024
                for i in range(0, len(body), step):
                    await self._write(writer, index, body[i:i + step])
                    if reply.chunk_delay:
                        await asyncio.sleep(reply.chunk_delay)
        except (ConnectionError, ssl.SSLError):
            self.client_gone.add(index)
            return False
        return not reply.close


def gzipped(data: bytes) -> bytes:
    return gzip.compress(data, mtime=0)


# ---------------------------------------------------------------------- resolvers & policy


class FakeResolver:
    """host -> list of answers (or a callable receiving the 0-based call number for that host)."""

    def __init__(self, mapping: dict[str, list[str] | Callable[[int], list[str]]] | None = None,
                 *, default: list[str] | None = None) -> None:
        self.mapping = mapping or {}
        self.default = default
        self.calls: list[str] = []
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def __call__(self, host: str, port: int) -> list[str]:
        n = self.calls.count(host)
        self.calls.append(host)
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        answer = self.mapping.get(host, self.default)
        if answer is None:
            raise socket.gaierror(socket.EAI_NONAME, "name not known")
        return answer(n) if callable(answer) else list(answer)


def allow_loopback(ip: Any) -> bool:
    """Test policy: the real policy, plus exactly 127.0.0.1 (the local test servers)."""
    return is_public_address(ip) or ip == LOOPBACK


# ---------------------------------------------------------------------- spy / delay backend


class SpyBackend(httpcore.AsyncNetworkBackend):
    """Wraps the real AnyIO backend; records every dial and can delay or fake the peer."""

    def __init__(self) -> None:
        self.inner = httpcore.AnyIOBackend()
        self.dials: list[tuple[str, int]] = []
        self.delays: dict[int, float] = {}       # dial number -> seconds to sleep first
        self.fake_peer: Any = _UNSET             # set (even to None) to override server_addr
        self.fail_hosts: set[str] = set()
        self.first_write_delays: dict[int, float] = {}   # dial number -> delay of 1st write

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,  # noqa: ASYNC109
                          local_address: str | None = None,
                          socket_options: Any = None) -> httpcore.AsyncNetworkStream:
        n = len(self.dials)
        self.dials.append((host, port))
        if self.delays.get(n):
            await asyncio.sleep(self.delays[n])
        if host in self.fail_hosts:
            raise httpcore.ConnectError("refused (test)")
        stream = await self.inner.connect_tcp(host, port, timeout, local_address, socket_options)
        if self.fake_peer is not _UNSET:
            return _PeerOverride(stream, self.fake_peer)
        if self.first_write_delays.get(n):
            return _SlowFirstWrite(stream, self.first_write_delays[n])
        return stream

    async def connect_unix_socket(self, path: str, timeout: float | None = None,  # noqa: ASYNC109
                                  socket_options: Any = None) -> httpcore.AsyncNetworkStream:
        raise AssertionError("unix sockets must never be used")

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


class _SlowFirstWrite(httpcore.AsyncNetworkStream):
    """Delays the first write (the request dispatch) by ``delay`` seconds."""

    def __init__(self, inner: httpcore.AsyncNetworkStream, delay: float) -> None:
        self.inner, self.delay, self.done = inner, delay, False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return await self.inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        if not self.done:
            self.done = True
            await asyncio.sleep(self.delay)
        await self.inner.write(buffer, timeout)

    async def aclose(self) -> None:
        await self.inner.aclose()

    async def start_tls(self, *a: Any, **k: Any) -> httpcore.AsyncNetworkStream:
        return await self.inner.start_tls(*a, **k)

    def get_extra_info(self, info: str) -> Any:
        return self.inner.get_extra_info(info)


class _PeerOverride(httpcore.AsyncNetworkStream):
    def __init__(self, inner: httpcore.AsyncNetworkStream, peer: tuple[Any, ...]) -> None:
        self.inner, self.peer, self.closed = inner, peer, False

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109
        return await self.inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109
        await self.inner.write(buffer, timeout)

    async def aclose(self) -> None:
        self.closed = True
        await self.inner.aclose()

    async def start_tls(self, *a: Any, **k: Any) -> httpcore.AsyncNetworkStream:
        return await self.inner.start_tls(*a, **k)

    def get_extra_info(self, info: str) -> Any:
        return self.peer if info == "server_addr" else self.inner.get_extra_info(info)


# ---------------------------------------------------------------------- factories


def settings_for(*ports: int, **overrides: Any) -> FetchSettings:
    base: dict[str, Any] = {
        "allowed_ports": list(ports) or [80, 443], "per_domain_delay_seconds": 0.0,
        "respect_robots": False, "connect_timeout_seconds": 2.0, "read_timeout_seconds": 3.0,
        "total_timeout_seconds": 5.0, "robots_timeout_seconds": 2.0,
    }
    base.update(overrides)
    return FetchSettings(**base)


def make_fetcher(settings: FetchSettings, *, resolver: Any = None, policy: Any = allow_loopback,
                 ssl_context: ssl.SSLContext | None = None, inner: Any = None,
                 record: bool = False) -> SafeFetcher:
    transport = SafeTransport(settings, resolver=resolver or FakeResolver(default=["127.0.0.1"]),
                              policy=policy, ssl_context=ssl_context, inner_backend=inner,
                              record=record)
    fetcher = SafeFetcher(settings, transport=transport)
    fetcher._owns_transport = True  # tests own the fetcher; let aclose() close the transport
    return fetcher


def ca_context() -> ssl.SSLContext:
    """Client context trusting ONLY the test CA (tests/fixtures/tls)."""
    ctx = ssl.create_default_context(cafile=str(TLS_DIR / "ca.pem"))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx
