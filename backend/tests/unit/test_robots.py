"""robots.txt: RFC 9309 outcomes, same guard + politeness gate, no recursion, single flight, cache,
cross-origin redirects, the 512 KiB read stop, and no deadlock with concurrency=1."""

from __future__ import annotations

import asyncio

import pytest

from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.scheduling import current_ticket
from proofloom.tools.urls import request_url
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    Reply,
    SpyBackend,
    make_fetcher,
    settings_for,
)

R = FetchFailureReason
T = 5.0   # every test is bounded: a deadlock fails fast instead of hanging
ROBOTS = Reply(headers=[("Content-Type", "text/plain")],
               body=b"User-agent: *\nDisallow: /private\n")


def robots_requests(srv: LocalServer) -> int:
    return sum(1 for r in srv.requests if r.target == b"/robots.txt")


def _fetcher(*servers: LocalServer, **settings):  # noqa: ANN003, ANN202
    resolver = FakeResolver({f"h{i}.test": ["127.0.0.1"] for i in range(10)}
                            | {"a.test": ["127.0.0.1"], "b.test": ["127.0.0.1"],
                               "meta.test": ["169.254.169.254"]})
    spy = SpyBackend()
    opts = {"respect_robots": True, **settings}
    return make_fetcher(settings_for(*(s.port for s in servers), **opts), resolver=resolver,
                        inner=spy, record=True), spy


async def test_disallowed_path_is_never_requested_and_allowed_is_fetched() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/private/x": Reply(), "/open": Reply()}) as s:
        fetcher, _ = _fetcher(s)
        try:
            denied = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/private/x")), T)
            ok = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/open")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(denied, FetchFailure) and denied.reason is R.ROBOTS_DISALLOWED
        assert isinstance(ok, FetchResult)
        assert s.targets() == [b"/robots.txt", b"/open"]          # cached; /private never hit


@pytest.mark.parametrize(("robots", "expected"), [
    (Reply(status=404, body=b""), None),                         # 4xx → allow everything
    (Reply(status=403, body=b""), None),
    (Reply(status=500, body=b""), R.ROBOTS_UNAVAILABLE),          # 5xx → disallow everything
    (Reply(status=429, body=b""), R.ROBOTS_UNAVAILABLE),
    (Reply(delay=3.0), R.ROBOTS_UNAVAILABLE),                     # timeout
    (Reply(status=302, headers=[("Location", "http://meta.test/robots.txt")], body=b""),
     R.ROBOTS_UNAVAILABLE),                                        # redirect to a blocked IP
])
async def test_robots_outcomes(robots: Reply, expected: FetchFailureReason | None) -> None:
    async with LocalServer({"/robots.txt": robots, "/page": Reply()}) as s:
        fetcher, spy = _fetcher(s, robots_timeout_seconds=0.5)
        try:
            r = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/page")), T)
        finally:
            await fetcher.aclose()
        if expected is None:
            assert isinstance(r, FetchResult)
        else:
            assert isinstance(r, FetchFailure) and r.reason is expected
            assert b"/page" not in s.targets()
        assert all(host == "127.0.0.1" for host, _ in spy.dials)  # meta.test never dialled


async def test_robots_uses_same_guard_and_gate_without_recursion() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/page": Reply()}) as s:
        fetcher, spy = _fetcher(s, per_domain_delay_seconds=0.3)
        try:
            r = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/page")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult)
        assert spy.dials and all(h == "127.0.0.1" for h, _ in spy.dials)   # via SafeNetworkBackend
        assert s.targets() == [b"/robots.txt", b"/page"]                    # no robots-of-robots
        assert s.requests[1].arrival - s.requests[0].arrival >= 0.3 - 0.010  # shared gate
        assert fetcher.robots.fetches == 1


async def test_single_flight_for_concurrent_callers() -> None:
    async with LocalServer({"/robots.txt": Reply(headers=[("Content-Type", "text/plain")],
                                                 body=b"", delay=0.3),
                            "/p": Reply()}) as s:
        fetcher, _ = _fetcher(s, concurrency=2)
        try:
            results = await asyncio.wait_for(asyncio.gather(
                *(fetcher.fetch(s.url("a.test", f"/p?{i}")) for i in range(5))), T)
        finally:
            await fetcher.aclose()
        assert all(isinstance(r, FetchResult) for r in results)
        assert robots_requests(s) == 1 and fetcher.robots.fetches == 1


async def test_cache_expiry_both_ttls() -> None:
    clock = [1000.0]
    async with LocalServer({"/robots.txt": ROBOTS, "/p": Reply()}) as ok_srv, \
            LocalServer({"/robots.txt": Reply(status=503, body=b""), "/p": Reply()}) as bad:
        fetcher, _ = _fetcher(ok_srv, bad)
        fetcher.robots.clock = lambda: clock[0]
        try:
            for _ in range(2):
                await fetcher.fetch(ok_srv.url("a.test", "/p"))
                await fetcher.fetch(bad.url("b.test", "/p"))
            assert (robots_requests(ok_srv), robots_requests(bad)) == (1, 1)
            clock[0] += 601                                   # unavailable TTL (10 min) passed
            await fetcher.fetch(ok_srv.url("a.test", "/p"))
            await fetcher.fetch(bad.url("b.test", "/p"))
            assert (robots_requests(ok_srv), robots_requests(bad)) == (1, 2)
            clock[0] += 3000                                  # 1 h TTL passed
            await fetcher.fetch(ok_srv.url("a.test", "/p"))
            assert robots_requests(ok_srv) == 2
        finally:
            await fetcher.aclose()


async def test_cross_origin_redirect_enforces_new_origins_robots() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/private": Reply()}) as b, \
            LocalServer({"/robots.txt": Reply(status=404, body=b"")}) as a:
        a._handler = {"/robots.txt": Reply(status=404, body=b""),  # noqa: SLF001
                      "/go": Reply(status=302, headers=[
                          ("Location", f"http://b.test:{b.port}/private")], body=b"")}
        fetcher, _ = _fetcher(a, b)
        try:
            r = await asyncio.wait_for(fetcher.fetch(a.url("a.test", "/go")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchFailure) and r.reason is R.ROBOTS_DISALLOWED
        assert b.targets() == [b"/robots.txt"]                     # B's page never requested


async def test_robots_read_stops_at_512_kib() -> None:
    big = b"User-agent: *\nDisallow: /private\n" + b"# padding\n" * 500_000   # ~5 MB
    async with LocalServer({"/robots.txt": Reply(headers=[("Content-Type", "text/plain")],
                                                 chunks=[big[i:i + 65536]
                                                         for i in range(0, len(big), 65536)],
                                                 chunk_delay=0.005),
                            "/private": Reply(), "/open": Reply()}) as s:
        fetcher, _ = _fetcher(s, robots_timeout_seconds=4.0)
        try:
            denied = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/private")), T)
            ok = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/open")), T)
        finally:
            await fetcher.aclose()
        await asyncio.sleep(0.2)
        assert isinstance(denied, FetchFailure) and denied.reason is R.ROBOTS_DISALLOWED
        assert isinstance(ok, FetchResult)
        assert s.bytes_sent.get(0, 0) < len(big) // 2              # stopped early
        assert 0 in s.client_gone or s.bytes_sent.get(0, 0) < len(big)


async def test_respect_robots_false_never_requests_robots() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/private": Reply()}) as s:
        fetcher, _ = _fetcher(s, respect_robots=False)
        try:
            r = await fetcher.fetch(s.url("a.test", "/private"))
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult) and s.targets() == [b"/private"]


# ---------------------------------------------------------------- no deadlock, no leaks

async def test_concurrency_1_uncached_robots_completes() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/p": Reply()}) as s:
        fetcher, _ = _fetcher(s, concurrency=1)
        try:
            r = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/p")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult) and s.targets() == [b"/robots.txt", b"/p"]


async def test_concurrency_1_cross_origin_redirect_with_both_robots_uncached() -> None:
    async with LocalServer({"/robots.txt": ROBOTS, "/end": Reply()}) as b, LocalServer() as a:
        a._handler = {"/robots.txt": ROBOTS,  # noqa: SLF001
                      "/go": Reply(status=302, headers=[
                          ("Location", f"http://b.test:{b.port}/end")], body=b"")}
        fetcher, _ = _fetcher(a, b, concurrency=1)
        try:
            r = await asyncio.wait_for(fetcher.fetch(a.url("a.test", "/go")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult)
        order = sorted(a.requests + b.requests, key=lambda q: q.arrival)
        assert [q.target for q in order] == [b"/robots.txt", b"/go", b"/robots.txt", b"/end"]


async def test_concurrency_1_robots_redirect_across_origins_not_robots_checked() -> None:
    async with LocalServer({"/robots.txt": ROBOTS}) as b, LocalServer() as a:
        a._handler = {"/robots.txt": Reply(status=301, headers=[  # noqa: SLF001
                          ("Location", f"http://b.test:{b.port}/robots.txt")], body=b""),
                      "/p": Reply()}
        fetcher, _ = _fetcher(a, b, concurrency=1)
        try:
            r = await asyncio.wait_for(fetcher.fetch(a.url("a.test", "/p")), T)
        finally:
            await fetcher.aclose()
        assert isinstance(r, FetchResult)
        assert robots_requests(b) == 1                     # B's robots.txt fetched once, as data
        assert fetcher.robots.fetches == 1                  # no robots lookup for B's robots.txt


async def test_robots_check_refuses_to_run_inside_an_exchange() -> None:
    async with LocalServer() as s:
        fetcher, _ = _fetcher(s)
        u = request_url(s.url("a.test", "/p"))
        timeouts = {"connect": 2.0, "read": 2.0, "write": 2.0, "pool": 2.0}
        try:
            async with fetcher.transport.stream(u, [], timeouts):
                assert current_ticket.get() is not None
                with pytest.raises(RuntimeError, match="permit"):
                    await fetcher.robots.check(u)
        finally:
            await fetcher.aclose()


@pytest.mark.parametrize("concurrency", [1, 2])
async def test_parallel_fetches_across_origins_with_uncached_robots(concurrency: int) -> None:
    servers = [LocalServer({"/robots.txt": ROBOTS, "/p": Reply()}) for _ in range(3)]
    for srv in servers:
        await srv.__aenter__()
    try:
        fetcher, _ = _fetcher(*servers, concurrency=concurrency)
        try:
            results = await asyncio.wait_for(asyncio.gather(
                *(fetcher.fetch(srv.url(f"h{i}.test", f"/p?{n}"))
                  for n in range(2) for i, srv in enumerate(servers))), T)
        finally:
            await fetcher.aclose()
        assert all(isinstance(r, FetchResult) for r in results)
        assert all(robots_requests(srv) == 1 for srv in servers)
        assert max(srv.peak for srv in servers) <= concurrency
    finally:
        for srv in servers:
            await srv.__aexit__(None, None, None)


async def test_slow_robots_lock_of_one_origin_does_not_block_another() -> None:
    # concurrency=2: A's robots exchange holds one S permit while its server stalls; A's robots
    # LOCK must not block B, which completes before A's robots.txt has even answered.
    async with LocalServer({"/robots.txt": Reply(delay=1.5), "/p": Reply()}) as slow, \
            LocalServer({"/robots.txt": ROBOTS, "/p": Reply()}) as fast:
        fetcher, _ = _fetcher(slow, fast, concurrency=2, robots_timeout_seconds=3.0)
        try:
            a = asyncio.ensure_future(fetcher.fetch(slow.url("a.test", "/p")))
            await asyncio.sleep(0.1)
            b = await asyncio.wait_for(fetcher.fetch(fast.url("b.test", "/p")), 1.2)
            assert isinstance(b, FetchResult) and not a.done()
            assert isinstance(await asyncio.wait_for(a, T), FetchResult)
        finally:
            await fetcher.aclose()


async def test_slow_robots_with_concurrency_1_delays_only_via_S() -> None:
    # concurrency=1: A's robots exchange is the one active exchange, so B waits for the global
    # S permit (not for A's robots lock) and completes right after it — no deadlock.
    async with LocalServer({"/robots.txt": Reply(delay=1.0), "/p": Reply()}) as slow, \
            LocalServer({"/robots.txt": ROBOTS, "/p": Reply()}) as fast:
        fetcher, _ = _fetcher(slow, fast, concurrency=1, robots_timeout_seconds=3.0)
        try:
            a = asyncio.ensure_future(fetcher.fetch(slow.url("a.test", "/p")))
            await asyncio.sleep(0.1)
            b = await asyncio.wait_for(fetcher.fetch(fast.url("b.test", "/p")), T)
            assert isinstance(b, FetchResult)
            robots_answered = slow.requests[0].arrival + 1.0
            assert fast.requests[0].arrival >= robots_answered - 0.05   # waited only for S
            assert isinstance(await asyncio.wait_for(a, T), FetchResult)
        finally:
            await fetcher.aclose()


async def test_no_permit_leak_after_any_failure() -> None:
    routes = {"/robots.txt": ROBOTS, "/private": Reply(), "/500": Reply(status=500),
              "/png": Reply(headers=[("Content-Type", "image/png")]),
              "/gz": Reply(headers=[("Content-Type", "text/html"), ("Content-Encoding", "gzip")]),
              "/big": Reply(body=b"x" * 200_000), "/stall": Reply(stall=3)}
    async with LocalServer(routes) as s, LocalServer({"/robots.txt": Reply(status=500)}) as bad:
        fetcher, _ = _fetcher(s, bad, max_bytes=65536, read_timeout_seconds=0.3,
                              total_timeout_seconds=1.0)
        try:
            for url in [s.url("a.test", p) for p in
                        ("/private", "/500", "/png", "/gz", "/big", "/stall")] + [
                    s.url("10.0.0.1", "/"), bad.url("b.test", "/x")]:
                r = await asyncio.wait_for(fetcher.fetch(url), T)
                assert isinstance(r, FetchFailure)
            sched = fetcher.transport.scheduler
            assert fetcher.available_permits == sched.S_cap and sched.P_free == sched.P_cap
            assert sched.waiting_tickets() == 0
            ok = await asyncio.wait_for(fetcher.fetch(s.url("a.test", "/robots.txt")), 1)
            assert isinstance(ok, FetchResult)
        finally:
            await fetcher.aclose()
