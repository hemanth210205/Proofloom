"""SafeFetcher end to end against local servers: redirect revalidation, wire preservation, limits,
types, timeouts, cancellation, dispatch-boundary politeness (server timestamps) and log redaction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest

from proofloom.core.logging import JsonFormatter
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.urls import request_url
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    RecordedRequest,
    Reply,
    SpyBackend,
    gzipped,
    make_fetcher,
    settings_for,
)

TOL = 0.010   # loopback latency tolerance for server-observed spacing (documented, L6)
R = FetchFailureReason


def gaps(requests: list[RecordedRequest]) -> list[float]:
    times = [r.arrival for r in requests]
    return [b - a for a, b in zip(times, times[1:], strict=False)]


# ---------------------------------------------------------------- redirect revalidation

def _redirect_server(location: str) -> LocalServer:
    return LocalServer({"/go": Reply(status=302, headers=[("Location", location)], body=b"")})


@pytest.mark.parametrize(("target", "reason"), [
    ("ftp://b.test/x", R.UNSUPPORTED_SCHEME),
    ("http://u:p@b.test:{port}/", R.CREDENTIALS_IN_URL),
    ("http://2130706433:{port}/", R.NONCANONICAL_IP),
    ("http://localhost:{port}/", R.BLOCKED_HOST),
    ("http://b.test:9/", R.PORT_NOT_ALLOWED),
    ("http://10.0.0.1:{port}/", R.BLOCKED_ADDRESS),
    ("http://[::ffff:127.0.0.1]:{port}/", R.BLOCKED_ADDRESS),
    ("http://meta.test:{port}/", R.BLOCKED_ADDRESS),     # resolves to 169.254.169.254
    ("http://mixed.test:{port}/", R.BLOCKED_ADDRESS),    # public + private answers
])
async def test_every_redirect_hop_is_revalidated(target: str, reason: FetchFailureReason) -> None:
    srv = LocalServer({"/go": Reply(status=302, headers=[("Location", "")], body=b"")})
    async with srv:
        location = target.format(port=srv.port)
        srv._handler = {"/go": Reply(status=302, headers=[("Location", location)], body=b"")}  # noqa: SLF001
        spy = SpyBackend()
        resolver = FakeResolver({"a.test": ["127.0.0.1"], "b.test": ["127.0.0.1"],
                                 "meta.test": ["169.254.169.254"],
                                 "mixed.test": ["127.0.0.1", "10.0.0.1"]})
        fetcher = make_fetcher(settings_for(srv.port), resolver=resolver, inner=spy)
        try:
            r = await fetcher.fetch(srv.url("a.test", "/go"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is reason
        assert spy.dials == [("127.0.0.1", srv.port)]          # only the first hop was dialled
        assert srv.targets() == [b"/go"]                        # the target was never requested


async def test_new_origin_on_redirect_resolves_again() -> None:
    async with LocalServer({"/": Reply()}) as b, LocalServer() as a:
        a._handler = {"/go": Reply(status=302, headers=[                     # noqa: SLF001
            ("Location", f"http://b.test:{b.port}/")], body=b"")}
        resolver = FakeResolver({"a.test": ["127.0.0.1"], "b.test": ["127.0.0.1"]})
        fetcher = make_fetcher(settings_for(a.port, b.port), resolver=resolver)
        try:
            r = await fetcher.fetch(a.url("a.test", "/go"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult) and resolver.calls == ["a.test", "b.test"]


async def test_relative_location_limit_loop_and_cookies() -> None:
    routes = {
        "/a/b": Reply(status=301, headers=[("Location", "../c?x=1"),
                                           ("Set-Cookie", "session=SECRET")], body=b""),
        "/c": Reply(),
        "/loop1": Reply(status=302, headers=[("Location", "/loop2")], body=b""),
        "/loop2": Reply(status=302, headers=[("Location", "/loop1")], body=b""),
        **{f"/n{i}": Reply(status=302, headers=[("Location", f"/n{i + 1}")], body=b"")
           for i in range(10)},
    }
    async with LocalServer(routes) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            r = await fetcher.fetch(srv.url("site.test", "/a/b"))
            assert isinstance(r, FetchResult) and r.final_url.endswith("/c?x=1")
            assert "cookie" not in srv.requests[1].headers         # cookies never carried
            loop = await fetcher.fetch(srv.url("site.test", "/loop1"))
            assert isinstance(loop, FetchFailure) and loop.reason is R.TOO_MANY_REDIRECTS
            chain = await fetcher.fetch(srv.url("site.test", "/n0"))
            assert isinstance(chain, FetchFailure) and chain.reason is R.TOO_MANY_REDIRECTS
        finally:
            await fetcher.aclose()


# ---------------------------------------------------------------- wire preservation

@pytest.mark.parametrize(("given", "received"), [
    ("/a%2Fb", b"/a%2Fb"), ("/a%2fb", b"/a%2fb"),
    ("/p?x=%2F", b"/p?x=%2F"), ("/p?x=%2f", b"/p?x=%2f"),
    ("/p?q=a%20b", b"/p?q=a%20b"), ("/p?q=a b", b"/p?q=a%20b"), ("/p?q=a+b", b"/p?q=a+b"),
    ("/p?x=a%26b&y=c", b"/p?x=a%26b&y=c"), ("/p?x=a/b?c", b"/p?x=a/b?c"),
    ("/p?x=é", b"/p?x=%C3%A9"), ("/p?x=%C3%A9", b"/p?x=%C3%A9"),
    ("/p?x=%zz", b"/p?x=%zz"), ("/p?x=%", b"/p?x=%"),
    ("/p?", b"/p?"), ("/p", b"/p"),
    ("/p?a=2&a=1", b"/p?a=2&a=1"), ("/p?a=1&a=2", b"/p?a=1&a=2"),
    ("/p?a&b", b"/p?a&b"), ("/p?a=1&&b", b"/p?a=1&&b"), ("/p?a=&b=", b"/p?a=&b="),
    ("/p?utm_source=x&id=5", b"/p?utm_source=x&id=5"),
    ("/../a/./b", b"/a/b"),
    ("/p?x=1#frag", b"/p?x=1"),
])
async def test_server_receives_exact_request_target(given: str, received: bytes) -> None:
    async with LocalServer(lambda req: Reply()) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            url = f"http://site.test:{srv.port}{given}"
            r = await fetcher.fetch(url)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult)
        assert srv.targets() == [received]
        assert srv.requests[0].headers["host"] == f"site.test:{srv.port}"
        assert r.url == url                                        # the caller's original string
        assert received == request_url(url).raw_path              # never the canonical form


@pytest.mark.parametrize("location", ["/next?z=1&a=2&a=1", "/n%2fx?"])
async def test_redirect_location_preserved_byte_for_byte(location: str) -> None:
    async with LocalServer(lambda req: Reply(status=302, headers=[("Location", location)], body=b"")
                           if req.target == b"/go" else Reply()) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            await fetcher.fetch(srv.url("site.test", "/go"))
        finally:
            await fetcher.aclose()
        assert srv.targets() == [b"/go", location.encode()]


async def test_request_headers_are_minimal() -> None:
    async with LocalServer() as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        names = {n.lower() for n in srv.requests[0].raw_header_names}
        assert names == {"host", "user-agent", "accept", "accept-encoding"}


# ---------------------------------------------------------------- limits, types, status

async def test_declared_length_over_limit_is_not_read() -> None:
    body = b"x" * 4_000_000
    async with LocalServer({"/": Reply(body=body)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, max_bytes=65536))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        await asyncio.sleep(0.2)
        assert isinstance(r, FetchFailure) and r.reason is R.TOO_LARGE
        assert srv.bytes_sent.get(0, 0) < len(body)                 # body was not drained


async def test_chunked_overflow_stops_without_draining() -> None:
    chunks = [b"y" * 65536] * 60                                    # ~3.9 MB
    async with LocalServer({"/": Reply(chunks=chunks)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, max_bytes=65536))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        await asyncio.sleep(0.2)
        assert isinstance(r, FetchFailure) and r.reason is R.TOO_LARGE
        assert srv.bytes_sent.get(0, 0) < sum(map(len, chunks))


async def test_gzip_bomb_over_the_wire_is_bounded() -> None:
    bomb = gzipped(b"\x00" * (50 * 1024 * 1024))
    async with LocalServer({"/": Reply(headers=[("Content-Type", "text/html"),
                                                ("Content-Encoding", "gzip")], body=bomb)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, max_bytes=65536))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is R.TOO_LARGE


async def test_understated_content_length_never_exceeds_cap() -> None:
    async with LocalServer({"/": Reply(body=b"z" * 300_000, content_length=100,
                                       close=True)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, max_bytes=65536))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult) and r.body == b"z" * 100


@pytest.mark.parametrize(("headers", "outcome"), [
    ([("Content-Type", "image/png")], R.UNSUPPORTED_TYPE),
    ([], R.UNSUPPORTED_TYPE),
    ([("Content-Type", "application/json")], R.UNSUPPORTED_TYPE),
    ([("Content-Type", "text/plain")], None),
    ([("Content-Type", "application/xhtml+xml; charset=ISO-8859-1")], None),
    ([("Content-Type", "text/html"), ("Content-Encoding", "br")], R.UNSUPPORTED_ENCODING),
    ([("Content-Type", "text/html"), ("Content-Encoding", "gzip")], R.DECODE_ERROR),
])
async def test_content_types_and_encodings(headers: list[tuple[str, str]],
                                           outcome: FetchFailureReason | None) -> None:
    async with LocalServer({"/": Reply(headers=headers, body=b"plain bytes")}) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        if outcome is None:
            assert isinstance(r, FetchResult) and r.body == b"plain bytes"
            if "charset" in headers[0][1]:
                assert r.charset == "iso-8859-1" and r.content_type == "application/xhtml+xml"
        else:
            assert isinstance(r, FetchFailure) and r.reason is outcome


@pytest.mark.parametrize("status", [404, 500, 429])
async def test_http_errors(status: int) -> None:
    async with LocalServer({"/": Reply(status=status)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            r = await fetcher.fetch(srv.url("site.test"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is R.HTTP_ERROR and r.http_status == status


# ---------------------------------------------------------------- time & cancellation

async def test_stall_after_headers_times_out() -> None:
    async with LocalServer({"/": Reply(stall=5.0)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, read_timeout_seconds=0.3,
                                            total_timeout_seconds=1.0))
        try:
            started = asyncio.get_running_loop().time()
            r = await fetcher.fetch(srv.url("site.test"))
            assert asyncio.get_running_loop().time() - started < 1.5
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is R.TIMEOUT


async def test_redirect_chain_shares_one_total_budget() -> None:
    routes = {f"/h{i}": Reply(status=302, headers=[("Location", f"/h{i + 1}")], body=b"",
                              delay=0.4) for i in range(3)}
    async with LocalServer(routes) as srv:
        fetcher = make_fetcher(settings_for(srv.port, read_timeout_seconds=0.9,
                                            total_timeout_seconds=1.0))
        try:
            started = asyncio.get_running_loop().time()
            r = await fetcher.fetch(srv.url("site.test", "/h0"))
            assert asyncio.get_running_loop().time() - started < 1.5
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is R.TIMEOUT


@pytest.mark.parametrize("phase", ["resolving", "connecting", "body", "politeness"])
async def test_cancellation_propagates_and_releases_everything(phase: str) -> None:
    async with LocalServer({"/": Reply(), "/slow": Reply(chunks=[b"a"] * 20,
                                                         chunk_delay=0.2)}) as srv:
        resolver = FakeResolver(default=["127.0.0.1"])
        spy = SpyBackend()
        delay = 2.0 if phase == "politeness" else 0.0
        fetcher = make_fetcher(settings_for(srv.port, per_domain_delay_seconds=delay),
                               resolver=resolver, inner=spy)
        try:
            path = "/slow" if phase == "body" else "/"
            if phase == "resolving":
                resolver.gate = asyncio.Event()
            if phase == "connecting":
                spy.delays = {0: 5.0}
            if phase == "politeness":
                assert isinstance(await fetcher.fetch(srv.url("site.test")), FetchResult)
            task = asyncio.ensure_future(fetcher.fetch(srv.url("site.test", path)))
            await asyncio.sleep(0.3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.sleep(0.05)
            s = fetcher.transport.scheduler
            assert s.S_free == s.S_cap and s.P_free == s.P_cap and s.waiting_tickets() == 0
            if resolver.gate is not None:
                resolver.gate.set()
            spy.delays = {}
            r = await asyncio.wait_for(fetcher.fetch(srv.url("other.test")), 3)
            assert isinstance(r, FetchResult)
        finally:
            await fetcher.aclose()


# ---------------------------------------------------------------- politeness at dispatch

async def test_delayed_connection_setup_cannot_break_spacing_or_order() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        spy.delays = {0: 0.5}                    # R1's connection setup is slow
        fetcher = make_fetcher(settings_for(srv.port, concurrency=2,
                                            per_domain_delay_seconds=0.3), inner=spy, record=True)
        try:
            r1 = asyncio.ensure_future(fetcher.fetch(srv.url("site.test", "/?r=1")))
            await asyncio.sleep(0)
            r2 = asyncio.ensure_future(fetcher.fetch(srv.url("site.test", "/?r=2")))
            await asyncio.gather(r1, r2)
        finally:
            await fetcher.aclose()
        assert srv.targets() == [b"/?r=1", b"/?r=2"]            # arrival order == grant order
        assert gaps(srv.requests)[0] >= 0.3 - TOL
        log = fetcher.transport.scheduler.log or []
        grants = [t.seq for e, _, t in log if e == "grant"]     # type: ignore[union-attr]
        assert grants == sorted(grants)


async def test_slow_dispatch_write_extends_spacing() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        spy.first_write_delays = {0: 0.4}
        fetcher = make_fetcher(settings_for(srv.port, concurrency=2,
                                            per_domain_delay_seconds=0.3), inner=spy, record=True)
        try:
            await asyncio.gather(*(fetcher.fetch(srv.url("site.test", f"/?r={i}"))
                                   for i in range(2)))
        finally:
            await fetcher.aclose()
        log = fetcher.transport.scheduler.log or []
        write_end = [at for e, at, _ in log if e == "write_end"]
        grant = [at for e, at, _ in log if e == "grant"]
        assert grant[1] >= write_end[0] + 0.3 - 1e-6           # spacing from write COMPLETION
        assert gaps(srv.requests)[0] >= 0.3 - TOL


async def test_reused_keepalive_connection_is_gated() -> None:
    async with LocalServer() as srv:
        fetcher = make_fetcher(settings_for(srv.port, concurrency=2,
                                            per_domain_delay_seconds=0.3))
        try:
            for i in range(2):
                assert isinstance(await fetcher.fetch(srv.url("site.test", f"/?r={i}")),
                                  FetchResult)
            more = await asyncio.gather(*(fetcher.fetch(srv.url("site.test", f"/?m={i}"))
                                          for i in range(3)))
            assert all(isinstance(r, FetchResult) for r in more)
        finally:
            await fetcher.aclose()
        assert srv.requests[0].connection == srv.requests[1].connection   # reused
        assert all(g >= 0.3 - TOL for g in gaps(srv.requests))


async def test_spacing_under_semaphore_contention_with_slow_first_response() -> None:
    async with LocalServer(lambda req: Reply(delay=1.0) if req.target == b"/?r=0"
                           else Reply()) as srv:
        fetcher = make_fetcher(settings_for(srv.port, concurrency=1,
                                            per_domain_delay_seconds=0.3,
                                            total_timeout_seconds=10))
        try:
            await asyncio.gather(*(fetcher.fetch(srv.url("site.test", f"/?r={i}"))
                                   for i in range(4)))
        finally:
            await fetcher.aclose()
        g = gaps(srv.requests)
        assert srv.targets() == [f"/?r={i}".encode() for i in range(4)]
        assert g[0] >= 1.0 - TOL                                 # blocked by the slow response
        assert g[1] >= 0.3 - TOL and g[2] >= 0.3 - TOL           # no burst once S frees
        assert fetcher.transport.scheduler.metrics.gate_politeness_waits == 0


async def test_politeness_wait_holds_no_permit() -> None:
    async with LocalServer() as a, LocalServer() as b:
        fetcher = make_fetcher(settings_for(a.port, b.port, concurrency=1,
                                            per_domain_delay_seconds=0.5))
        try:
            assert isinstance(await fetcher.fetch(a.url("a.test", "/?1")), FetchResult)
            a2 = asyncio.ensure_future(fetcher.fetch(a.url("a.test", "/?2")))
            await asyncio.sleep(0.05)
            assert fetcher.available_permits == 1               # waiting on politeness, no S
            b1 = await fetcher.fetch(b.url("b.test"))
            assert isinstance(b1, FetchResult)
            await a2
        finally:
            await fetcher.aclose()
        assert b.requests[0].arrival < a.requests[1].arrival     # B was not blocked by A's wait


async def test_same_host_backlog_cannot_starve_another_host() -> None:
    async with LocalServer() as a, LocalServer() as b:
        fetcher = make_fetcher(settings_for(a.port, b.port, concurrency=2,
                                            per_domain_delay_seconds=2.0,
                                            total_timeout_seconds=30))
        try:
            backlog = [asyncio.ensure_future(fetcher.fetch(a.url("a.test", f"/?{i}")))
                       for i in range(8)]
            await asyncio.sleep(0.1)
            submitted = time.perf_counter()                       # same clock as the server
            rb = await asyncio.wait_for(fetcher.fetch(b.url("b.test")), 3)
            assert isinstance(rb, FetchResult)
            assert b.requests[0].arrival - submitted < 0.5        # not delayed by A's 2 s spacing
            s = fetcher.transport.scheduler
            admitted_a = sum(1 for hs_name, hs in s.hosts.items()
                             if hs_name == "a.test" and hs.admitted is not None)
            assert admitted_a <= 1
            assert len(fetcher.transport.pool.connections) <= fetcher.transport.max_connections
            await asyncio.sleep(2.2)                              # let a second A dispatch
            assert all(g >= 2.0 - TOL for g in gaps(a.requests))
            assert s.metrics.gate_politeness_waits == 0
            for task in backlog:
                task.cancel()
            await asyncio.gather(*backlog, return_exceptions=True)
        finally:
            await fetcher.aclose()


async def test_many_hosts_each_progress() -> None:
    servers = [LocalServer() for _ in range(5)]
    for srv in servers:
        await srv.__aenter__()
    try:
        fetcher = make_fetcher(settings_for(*(s.port for s in servers), concurrency=2,
                                            per_domain_delay_seconds=0.5,
                                            total_timeout_seconds=20))
        try:
            loop = asyncio.get_running_loop()
            started = loop.time()
            await asyncio.gather(*(fetcher.fetch(srv.url(f"h{i}.test", f"/?{n}"))
                                   for n in range(4) for i, srv in enumerate(servers)))
            elapsed = loop.time() - started
        finally:
            await fetcher.aclose()
        first_arrivals = [srv.requests[0].arrival for srv in servers]
        assert max(first_arrivals) - min(first_arrivals) < 0.5   # no host waits on another
        assert all(all(g >= 0.5 - TOL for g in gaps(srv.requests)) for srv in servers)
        assert elapsed < 4 * 0.5 + 2.0                           # not serialised across hosts
    finally:
        for srv in servers:
            await srv.__aexit__(None, None, None)


# ---------------------------------------------------------------- log redaction

async def test_logs_never_contain_paths_queries_credentials_or_bodies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    body = b"<p>BODY-SECRET-883</p>"
    async with LocalServer({"/secret-path-1": Reply(body=body),
                            "/missing": Reply(status=404, body=body)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        try:
            with caplog.at_level(logging.DEBUG):
                await fetcher.fetch(srv.url("site.test", "/secret-path-1?token=QUERY-SECRET-1"))
                await fetcher.fetch(srv.url("site.test", "/missing?k=QUERY-SECRET-2"))
                await fetcher.fetch(f"http://user:PASS-SECRET@site.test:{srv.port}/x")
        finally:
            await fetcher.aclose()
    lines = [JsonFormatter().format(r) for r in caplog.records]
    text = "\n".join(lines)
    for secret in ("secret-path-1", "QUERY-SECRET", "PASS-SECRET", "BODY-SECRET", "/missing"):
        assert secret not in text, secret
    fetch_logs = [json.loads(line) for line in lines
                  if json.loads(line)["msg"] in ("fetch ok", "fetch failed")]
    assert len(fetch_logs) == 3
    assert all(log["target"] == f"http://site.test:{srv.port}" for log in fetch_logs)
