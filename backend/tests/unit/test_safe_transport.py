"""SafeTransport: version/pool guards, the network path proof, no bypass, lifecycle and shutdown."""

from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import httpcore
import httpx
import pytest

from proofloom.tools.fetcher import FetchResult, SafeFetcher
from proofloom.tools.net_guard import SafeNetworkBackend, SafeTransport
from proofloom.tools.scheduling import TransportClosedError
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    Reply,
    SpyBackend,
    ca_context,
    make_fetcher,
    settings_for,
)

TOOLS_DIR = Path(__file__).resolve().parents[2] / "proofloom" / "tools"


# ---------------------------------------------------------------- guards

def test_version_guard() -> None:
    assert httpx.__version__ == "0.28.1", "re-review the SSRF boundary before upgrading httpx"
    assert httpcore.__version__ == "1.0.9", "re-review the SSRF boundary before upgrading httpcore"


async def test_pool_guard() -> None:
    t = SafeTransport(settings_for(80, concurrency=2))
    try:
        pool = t.pool
        assert type(pool) is httpcore.AsyncConnectionPool              # not a proxy class
        assert isinstance(pool._network_backend, SafeNetworkBackend)   # noqa: SLF001
        assert pool._retries == 0 and pool._http2 is False             # noqa: SLF001
        assert pool._max_connections == 4                              # concurrency + P
    finally:
        await t.aclose()


def test_no_bypass_in_tools_source() -> None:
    forbidden = [r"AsyncClient\(", r"httpx\.Client\(", r"httpx\.(get|post|request|stream)\(",
                 r"AsyncHTTPTransport\(", r"trust_env", r"AsyncHTTPProxy\(",
                 r"AsyncSOCKSProxy\("]
    for path in TOOLS_DIR.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            assert not re.search(pattern, text), f"{path.name}: {pattern}"
        if path.name != "net_guard.py":
            assert "AsyncConnectionPool(" not in text, path.name


# ---------------------------------------------------------------- Stage 3d package-wide audit

PACKAGE_DIR = TOOLS_DIR.parent

# Network-capable modules and the ONLY production files allowed to import them (and why).
NETWORK_MODULES = ("socket", "ssl", "httpx", "httpcore", "urllib.request", "urllib3",
                   "http.client", "requests", "aiohttp", "websockets", "ftplib", "smtplib",
                   "telnetlib", "asyncio.streams", "trafilatura.downloads", "trafilatura.spider",
                   "trafilatura.sitemaps", "trafilatura.feeds", "courlan", "htmldate")
ALLOWED_IMPORTS = {
    "tools/net_guard.py": {"socket", "ssl", "httpx", "httpcore"},  # the SSRF-safe transport
    "tools/fetcher.py": {"ssl", "httpx", "httpcore"},              # drives SafeTransport only
    "tools/robots.py": {"httpx"},                                  # httpx.URL type only
    "tools/urls.py": {"httpx"},                                    # URL parsing only
    "llm/ollama.py": {"httpx"},                                    # local LLM endpoint
    "llm/gemini.py": {"httpx"},                                    # Gemini API endpoint
    # Stage 4: the operator-configured SearXNG endpoint only (fixed URL, trust_env=False, no
    # redirects, byte cap). Never fetches result pages; see tests/unit/test_search_boundaries.py.
    "search/searxng.py": {"httpx"},
}


def _imports(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names)
    return names


def _matches(name: str, module: str) -> bool:
    return name == module or name.startswith(module + ".")


def test_package_network_imports_are_allowlisted() -> None:
    seen: dict[str, set[str]] = {}
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(PACKAGE_DIR).as_posix()
        names = _imports(ast.parse(path.read_text(encoding="utf-8")))
        hits = {m for m in NETWORK_MODULES if any(_matches(n, m) for n in names)}
        if hits:
            seen[rel] = hits
        assert hits <= ALLOWED_IMPORTS.get(rel, set()), f"{rel}: {sorted(hits)}"
    assert set(seen) == set(ALLOWED_IMPORTS)            # allowlist has no stale entries


def test_trafilatura_used_only_for_extraction() -> None:
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(PACKAGE_DIR).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = _imports(tree)
        if not any(_matches(n, "trafilatura") for n in names):
            continue
        assert rel == "tools/extract.py", rel
        assert names & {n for n in names if _matches(n, "trafilatura")} == {"trafilatura"}
        used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == "trafilatura"}
        assert used == {"extract", "__version__"}, used  # never fetch_url / downloads / spider


def test_no_raw_fetch_helpers_anywhere() -> None:
    forbidden = [r"\burlopen\(", r"\.set_url\(", r"fetch_url\(", r"fetch_response\(",
                 r"open_connection\(", r"create_connection\(", r"\bload_html\("]
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            assert not re.search(pattern, text), f"{path.name}: {pattern}"


def test_only_http_client_is_the_local_llm_client() -> None:
    clients = []
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(PACKAGE_DIR).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("AsyncClient", "Client")):
                kwargs = {k.arg: k.value for k in node.keywords}
                trust = kwargs.get("trust_env")
                assert isinstance(trust, ast.Constant) and trust.value is False, rel
                clients.append(rel)
    # Both are operator-configured endpoints; neither ever receives an untrusted URL.
    assert clients == ["llm/gemini.py", "llm/ollama.py", "search/searxng.py"]


def test_only_safe_transport_accepted() -> None:
    with pytest.raises(TypeError):
        SafeFetcher(settings_for(80), transport=httpx.AsyncHTTPTransport())  # type: ignore[arg-type]


async def test_exactly_one_pool_per_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    count = 0
    original = httpcore.AsyncConnectionPool.__init__

    def counting(self, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        nonlocal count
        count += 1
        original(self, *a, **k)

    monkeypatch.setattr(httpcore.AsyncConnectionPool, "__init__", counting)
    fetcher = SafeFetcher(settings_for(80))
    assert count == 1
    await fetcher.aclose()


# ---------------------------------------------------------------- path proof

async def test_http_https_and_redirects_all_use_the_safe_backend() -> None:
    async with LocalServer({"/": Reply()}) as plain, LocalServer(tls=True) as tls:
        async with LocalServer({"/start": Reply(status=302, headers=[
                ("Location", f"http://b.test:{plain.port}/")], body=b"")}) as hop:
            spy = SpyBackend()
            fetcher = make_fetcher(
                settings_for(plain.port, tls.port, hop.port),
                resolver=FakeResolver({"a.test": ["127.0.0.1"], "b.test": ["127.0.0.1"],
                                       "good.test": ["127.0.0.1"]}),
                ssl_context=ca_context(), inner=spy)
            try:
                assert isinstance(await fetcher.fetch(plain.url("a.test")), FetchResult)
                assert isinstance(await fetcher.fetch(tls.url("good.test")), FetchResult)
                r = await fetcher.fetch(hop.url("a.test", "/start"))
                assert isinstance(r, FetchResult) and len(r.redirects) == 1
            finally:
                await fetcher.aclose()
            ports = [port for _, port in spy.dials]
            assert ports.count(tls.port) == 1 and ports.count(hop.port) == 1
            assert ports.count(plain.port) >= 1     # a.test then b.test (new origin) re-dialled
            assert all(host == "127.0.0.1" for host, _ in spy.dials)
            served = len(plain.requests) + len(tls.requests) + len(hop.requests)
            assert served == 4


async def test_proxy_environment_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    async with LocalServer() as target, LocalServer() as proxy:
        proxy_url = proxy.url("127.0.0.1")
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                    "all_proxy"):
            monkeypatch.setenv(var, proxy_url)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("SSL_CERT_FILE", "C:/nonexistent.pem")
        fetcher = make_fetcher(settings_for(target.port, proxy.port),
                               resolver=FakeResolver({"site.test": ["127.0.0.1"]}))
        try:
            assert isinstance(await fetcher.fetch(target.url("site.test")), FetchResult)
        finally:
            await fetcher.aclose()
        assert len(target.requests) == 1 and proxy.connections == []


# ---------------------------------------------------------------- lifecycle

async def test_aclose_closes_idle_connections_and_blocks_reuse() -> None:
    async with LocalServer() as srv:
        fetcher = make_fetcher(settings_for(srv.port))
        assert isinstance(await fetcher.fetch(srv.url("site.test")), FetchResult)
        assert srv.connections[0].closed is None              # keep-alive idle connection
        await fetcher.aclose()
        await asyncio.sleep(0.1)
        assert srv.connections[0].closed is not None           # server saw EOF
        assert fetcher.transport.pool.connections == []
        with pytest.raises(TransportClosedError):
            await fetcher.fetch(srv.url("site.test"))
        assert len(srv.connections) == 1                       # no new connection
        await fetcher.aclose()                                  # idempotent


async def test_injected_transport_ownership() -> None:
    transport = SafeTransport(settings_for(80))
    fetcher = SafeFetcher(settings_for(80), transport=transport)
    await fetcher.aclose()
    assert not transport.closing                               # caller owns it
    async with SafeFetcher(settings_for(80)) as own:
        pass
    assert own.transport.closing                               # self-built: closed on exit
    await transport.aclose()


# ---------------------------------------------------------------- shutdown

def _count_pool_closes(transport: SafeTransport) -> list[int]:
    calls: list[int] = []
    original = transport.pool.aclose

    async def counting() -> None:
        calls.append(1)
        await original()

    transport.pool.aclose = counting  # type: ignore[method-assign]
    return calls


async def test_aclose_blocks_dispatch_on_existing_pooled_connection() -> None:
    async with LocalServer({"/": Reply(), "/slow": Reply(delay=2.0)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, concurrency=1))
        try:
            assert isinstance(await fetcher.fetch(srv.url("a.test")), FetchResult)
            idle_conn = srv.connections[0].id
            # Hold the only S permit with a slow request to another host.
            slow = asyncio.ensure_future(fetcher.fetch(srv.url("b.test", "/slow")))
            await asyncio.sleep(0.2)
            # Admitted, takes the pooled a.test connection, waits for S at its first write.
            blocked = asyncio.ensure_future(fetcher.fetch(srv.url("a.test")))
            await asyncio.sleep(0.2)
            assert fetcher.transport.scheduler.awaiting_S
            await fetcher.aclose()
            with pytest.raises(TransportClosedError):
                await asyncio.wait_for(blocked, 3)
            with pytest.raises(TransportClosedError):
                await asyncio.wait_for(slow, 3)
            await asyncio.sleep(0.1)
            on_idle_conn = [r for r in srv.requests if r.connection == idle_conn]
            assert len(on_idle_conn) == 1                       # only the earlier request line
        finally:
            await fetcher.aclose()


async def test_aclose_racing_requests_in_dns_creates_no_connection() -> None:
    async with LocalServer() as srv:
        resolver = FakeResolver(default=["127.0.0.1"])
        resolver.gate = asyncio.Event()
        fetcher = make_fetcher(settings_for(srv.port), resolver=resolver)
        tasks = [asyncio.ensure_future(fetcher.fetch(srv.url(f"h{i}.test"))) for i in range(3)]
        await asyncio.sleep(0.1)
        assert len(resolver.calls) >= 1
        close = asyncio.ensure_future(fetcher.aclose())
        await asyncio.sleep(0)
        resolver.gate.set()
        await close
        for task in tasks:
            with pytest.raises(TransportClosedError):
                await asyncio.wait_for(task, 3)
        await asyncio.sleep(0.2)
        assert srv.connections == []                             # nothing ever connected


async def test_fetch_after_close_begins_is_refused() -> None:
    async with LocalServer() as srv:
        spy = SpyBackend()
        fetcher = make_fetcher(settings_for(srv.port), inner=spy)
        close = asyncio.ensure_future(fetcher.aclose())
        for _ in range(5):
            with pytest.raises(TransportClosedError):
                await fetcher.fetch(srv.url("site.test"))
        await close
        assert spy.dials == [] and srv.connections == []


async def test_aclose_terminates_active_streams() -> None:
    body = b"x" * (512 * 1024)
    async with LocalServer({"/": Reply(body=body, chunk_delay=0.3)}) as srv:
        fetcher = make_fetcher(settings_for(srv.port, concurrency=2))
        tasks = [asyncio.ensure_future(fetcher.fetch(srv.url(h))) for h in ("a.test", "b.test")]
        await asyncio.sleep(0.4)                                  # both mid-body
        await fetcher.aclose()
        for task in tasks:
            with pytest.raises(TransportClosedError):
                await asyncio.wait_for(task, 3)
        # The server notices the closed sockets on its next write (after its chunk delay).
        for _ in range(60):
            if all(c.closed is not None for c in srv.connections):
                break
            await asyncio.sleep(0.05)
        assert srv.connections and all(c.closed is not None for c in srv.connections)
        assert all(len(r.target) > 0 for r in srv.requests)
        assert sum(srv.bytes_sent.values()) < 2 * len(body)      # bodies cut short, not drained
        s = fetcher.transport.scheduler
        assert s.S_free == s.S_cap and s.P_free == s.P_cap


async def test_pool_closed_exactly_once_and_cancelled_caller() -> None:
    transport = SafeTransport(settings_for(80))
    calls = _count_pool_closes(transport)
    first = asyncio.ensure_future(transport.aclose())
    others = [asyncio.ensure_future(transport.aclose()) for _ in range(9)]
    first.cancel()                                                # a cancelled caller...
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.gather(*others)
    await transport.aclose()
    assert calls == [1]                                           # ...cannot abort or repeat it
    assert transport.closing
