"""SearXNG adapter: fixed endpoint, request shape, status/content checks, byte cap, strict JSON,
no redirects, no proxies, no cookies. ``httpx.MockTransport`` for the matrix; one real loopback
socket test against ``LocalServer`` (no internet)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from proofloom.core.config import SearchSettings
from proofloom.search.errors import (
    SearchClosedError,
    SearchConfigError,
    SearchError,
    SearchProviderError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.factory import build_search_provider
from proofloom.search.searxng import SearxngProvider
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from tests.unit.netfixtures import LocalServer, Reply
from tests.unit.search_fakes import no_external_dns  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("no_external_dns")

FIXTURE = (Path(__file__).resolve().parents[1] / "fixtures" / "search" /
           "searxng_results.json").read_bytes()
JSON = {"content-type": "application/json; charset=utf-8"}
BASE = "http://searxng.test:8888"


def settings(**overrides: Any) -> SearchSettings:
    base: dict[str, Any] = {"provider": "searxng", "searxng_url": BASE, "timeout_seconds": 2.0,
                            "min_interval_seconds": 0.0, "max_retries": 0}
    base.update(overrides)
    return SearchSettings(**base)


class Recorder:
    def __init__(self, reply: Callable[[httpx.Request], httpx.Response]) -> None:
        self.reply = reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)


async def _stream(body: bytes) -> AsyncIterator[bytes]:
    yield body


def response(status: int, headers: dict[str, str] | None = None,
             body: bytes = b"") -> Callable[[httpx.Request], httpx.Response]:
    """A fresh STREAMED response per request (``content=bytes`` would be pre-read by httpx,
    unlike a real network response)."""
    return lambda _r: httpx.Response(status, headers=headers, content=_stream(body))


def provider_with(reply: Callable[[httpx.Request], httpx.Response],
                  **overrides: Any) -> tuple[SearxngProvider, Recorder]:
    recorder = Recorder(reply)
    provider = SearxngProvider(settings(**overrides), user_agent="ProofLoom-test",
                               transport=httpx.MockTransport(recorder))
    return provider, recorder


def ok(body: bytes = FIXTURE,
       headers: dict[str, str] | None = None) -> Callable[[httpx.Request], httpx.Response]:
    return response(200, headers or JSON, body)


# ---------------------------------------------------------------- request shape


@pytest.mark.parametrize(("safesearch", "level"), [("off", "0"), ("moderate", "1"), ("on", "2")])
async def test_request_shape(safesearch: str, level: str) -> None:
    provider, rec = provider_with(ok(), safesearch=safesearch)
    await provider.search("solar panels", max_results=5)
    (req,) = rec.requests
    assert req.method == "GET"
    assert (req.url.scheme, req.url.host, req.url.port, req.url.path) == (
        "http", "searxng.test", 8888, "/search")
    assert dict(req.url.params) == {"q": "solar panels", "format": "json", "pageno": "1",
                                    "categories": "general", "safesearch": level}
    assert req.headers["accept"] == "application/json"
    assert req.headers["accept-encoding"] == "identity"
    assert req.headers["user-agent"] == "ProofLoom-test"
    assert "cookie" not in req.headers and "authorization" not in req.headers
    await provider.aclose()


async def test_path_prefix_and_language() -> None:
    provider, rec = provider_with(ok(), searxng_url="https://search.example.org/searx/",
                                  searxng_language="en-US")
    await provider.search("q", max_results=5)
    assert str(rec.requests[0].url).startswith("https://search.example.org/searx/search?")
    assert rec.requests[0].url.params["language"] == "en-US"


async def test_endpoint_never_derived_from_results() -> None:
    body = json.dumps({"results": [{"url": "https://elsewhere.example/search?q=x"},
                                   {"url": f"{BASE}/search?q=pivot"}]}).encode()
    provider, rec = provider_with(ok(body))
    for _ in range(3):
        await provider.search("q", max_results=5)
    assert {(r.url.host, r.url.path) for r in rec.requests} == {("searxng.test", "/search")}


async def test_cookies_are_not_carried_between_requests() -> None:
    provider, rec = provider_with(ok(headers={**JSON, "set-cookie": "sid=abc; Path=/"}))
    await provider.search("q", max_results=5)
    await provider.search("q", max_results=5)
    assert all("cookie" not in r.headers for r in rec.requests)


# ---------------------------------------------------------------- parsing


async def test_fixture_parsed_into_untrusted_raw_hits() -> None:
    provider, _ = provider_with(ok())
    raw = await provider.search("q", max_results=10)
    assert len(raw) == 9
    assert raw[0] == RawHit(url="https://www.energy-research.example/solar/efficiency-2026",
                            title="Solar panel efficiency in 2026",
                            snippet="Commercial modules passed 24 percent average efficiency.",
                            engine="duckduckgo")
    assert raw[4].url is None and raw[5] == RawHit(url=None)
    assert raw[8].title == 42                      # types are validated later, not here


async def test_fixture_through_service_end_to_end() -> None:
    provider, _ = provider_with(ok())
    service = SearchService(provider, settings(), allowed_ports=[80, 443])
    response = await service.search("solar panel efficiency 2026")
    assert [(h.rank, h.provider_rank, h.url) for h in response.hits] == [
        (1, 1, "https://www.energy-research.example/solar/efficiency-2026"),
        (2, 8, "https://docs.pv-standards.example/en/modules/efficiency"),
        (3, 9, "https://news.example/2026/solar-record"),
    ]
    assert [(r.provider_rank, r.reason) for r in response.rejected] == [
        (2, "duplicate"), (3, "blocked_address"), (4, "unsupported_scheme"),
        (5, "malformed_hit"), (6, "malformed_hit"), (7, "port_not_allowed")]
    docs = response.hits[1]
    assert (docs.title, docs.snippet) == ("Module efficiency standards",
                                          "IEC test conditions and rating.")
    news = response.hits[2]
    assert (news.title, news.snippet, news.engine) == (None, None, "bing news")
    assert {h.provider for h in response.hits} == {"searxng"}
    await service.aclose()


async def test_results_on_the_instance_host_are_internal() -> None:
    body = json.dumps({"results": [{"url": "http://searxng.test/preferences"},
                                   {"url": "https://a.example/"}]}).encode()
    provider, _ = provider_with(ok(body))
    response = await SearchService(provider, settings(), allowed_ports=[80, 443]).search("q")
    assert [r.reason for r in response.rejected] == ["provider_internal"]
    assert [h.url for h in response.hits] == ["https://a.example/"]


@pytest.mark.parametrize("body", [
    b"",
    b"not json",
    b"\xff\xfe{}",                                       # not UTF-8
    b"[]",
    b'{"results": {"url": "x"}}',
    b'{"no_results": []}',
    b"[" * 200_000 + b"]" * 200_000,                     # recursion bomb
    b'{"results": [' + b"9" * 5000 + b"]}",              # int-parsing limit
])
async def test_malformed_payload(body: bytes) -> None:
    provider, _ = provider_with(ok(body), max_response_bytes=1_000_000)
    with pytest.raises(SearchProviderError) as info:
        await provider.search("q", max_results=5)
    assert info.value.reason == "invalid_payload" and not info.value.retryable


async def test_raw_items_are_capped() -> None:
    body = json.dumps({"results": [{"url": f"https://a{i}.example/"}
                                   for i in range(500)]}).encode()
    provider, _ = provider_with(ok(body))
    assert len(await provider.search("q", max_results=5)) == 100


# ---------------------------------------------------------------- status, type, size


@pytest.mark.parametrize(("status", "cls", "reason", "retryable"), [
    (301, SearchProviderError, "redirect", False),
    (302, SearchProviderError, "redirect", False),
    (307, SearchProviderError, "redirect", False),
    (403, SearchConfigError, "json_format_disabled", False),
    (404, SearchProviderError, "http_error", False),
    (204, SearchProviderError, "http_error", False),
    (429, SearchRateLimitedError, "rate_limited", True),
    (500, SearchProviderError, "http_5xx", True),
    (503, SearchProviderError, "http_5xx", True),
])
async def test_status_mapping(status: int, cls: type[SearchError], reason: str,
                              retryable: bool) -> None:
    headers = {**JSON, "location": "http://169.254.169.254/"}
    provider, rec = provider_with(response(status, headers, b"{}"))
    with pytest.raises(cls) as info:
        await provider.search("q", max_results=5)
    assert (info.value.reason, info.value.status, info.value.retryable) == (
        reason, status, retryable)
    assert len(rec.requests) == 1                          # never followed


@pytest.mark.parametrize("ctype", ["text/html", "application/javascript", "", "text/json"])
async def test_content_type_must_be_json(ctype: str) -> None:
    headers = {"content-type": ctype} if ctype else {}
    provider, _ = provider_with(response(200, headers, FIXTURE))
    with pytest.raises(SearchProviderError, match="invalid_content_type"):
        await provider.search("q", max_results=5)


@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "x-unknown"])
async def test_encoded_responses_refused(encoding: str) -> None:
    headers = {**JSON, "content-encoding": encoding}
    provider, _ = provider_with(response(200, headers, b"\x1f\x8b"))
    with pytest.raises(SearchProviderError, match="unsupported_encoding"):
        await provider.search("q", max_results=5)


async def test_declared_length_over_cap_is_refused_unread() -> None:
    pulled: list[int] = []

    async def body() -> AsyncIterator[bytes]:
        for i in range(100):
            pulled.append(i)
            yield b" " * 1024

    headers = {**JSON, "content-length": str(10_000_000)}
    provider, _ = provider_with(lambda _r: httpx.Response(200, headers=headers, content=body()),
                                max_response_bytes=64 * 1024)
    with pytest.raises(SearchProviderError, match="too_large"):
        await provider.search("q", max_results=5)
    assert pulled == []


async def test_streamed_body_over_cap_stops_early() -> None:
    pulled: list[int] = []

    async def body() -> AsyncIterator[bytes]:
        for i in range(10_000):
            pulled.append(i)
            yield b" " * 1024

    provider, _ = provider_with(lambda _r: httpx.Response(200, headers=JSON, content=body()),
                                max_response_bytes=64 * 1024)
    with pytest.raises(SearchProviderError, match="too_large"):
        await provider.search("q", max_results=5)
    assert len(pulled) <= 66


async def test_invalid_declared_length() -> None:
    headers = {**JSON, "content-length": "abc"}
    provider, _ = provider_with(response(200, headers, b"{}"))
    with pytest.raises(SearchProviderError, match="invalid_payload"):
        await provider.search("q", max_results=5)


# ---------------------------------------------------------------- transport errors


@pytest.mark.parametrize(("exc", "cls", "reason", "retryable"), [
    (httpx.ConnectError("refused"), SearchUnavailableError, "connect_failed", True),
    (httpx.ConnectTimeout("slow"), SearchTimeoutError, "timeout", True),
    (httpx.ReadTimeout("slow"), SearchTimeoutError, "timeout", True),
    (httpx.RemoteProtocolError("bad"), SearchProviderError, "transport_error", True),
    (httpx.ReadError("reset"), SearchProviderError, "transport_error", True),
    (httpx.UnsupportedProtocol("x"), SearchProviderError, "transport_error", True),
])
async def test_transport_errors_are_mapped_and_sanitised(
    exc: Exception, cls: type[SearchError], reason: str, retryable: bool
) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise type(exc)(f"failure for {request.url}")

    provider, _ = provider_with(boom)
    with pytest.raises(cls) as info:
        await provider.search("secret query", max_results=5)
    err = info.value
    assert (err.reason, err.retryable) == (reason, retryable)
    assert "secret" not in str(err) and err.__cause__ is None and err.__suppress_context__


# ---------------------------------------------------------------- configuration, lifecycle


async def test_missing_url_is_a_config_error() -> None:
    with pytest.raises(SearchConfigError, match="searxng_url_missing"):
        SearxngProvider(SearchSettings(), user_agent="x")


async def test_factory_builds_searxng_with_locked_down_client() -> None:
    provider = build_search_provider(settings(), user_agent="ua")
    assert isinstance(provider, SearxngProvider)
    client = provider._client
    assert client._trust_env is False
    assert client.follow_redirects is False
    assert client._mounts == {}                            # no proxy mounts
    await provider.aclose()


async def test_closed_provider_refuses() -> None:
    provider, rec = provider_with(ok())
    await provider.aclose()
    with pytest.raises(SearchClosedError):
        await provider.search("q", max_results=5)
    assert rec.requests == []


# ---------------------------------------------------------------- real loopback socket


async def test_real_socket_against_local_server_ignores_proxy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A proxy that would black-hole the request if it were honoured.
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    reply = Reply(headers=[("Content-Type", "application/json")], body=FIXTURE)
    async with LocalServer({"/search": reply}) as server:
        provider = SearxngProvider(settings(searxng_url=server.url()), user_agent="ProofLoom-t")
        service = SearchService(provider, settings(searxng_url=server.url()),
                                allowed_ports=[80, 443])
        response = await service.search("solar panel efficiency 2026")
        await service.aclose()
    assert len(response.hits) == 3
    (req,) = server.requests
    assert req.method == "GET" and req.target.startswith(b"/search?q=solar+panel")
    assert b"format=json" in req.target
    assert req.headers.get("accept-encoding") == "identity"


async def test_real_socket_redirect_not_followed() -> None:
    redirect = Reply(status=302, headers=[("Location", "/elsewhere"),
                                          ("Content-Type", "application/json")], body=b"{}")
    async with LocalServer({"/search": redirect, "/elsewhere": Reply()}) as server:
        provider = SearxngProvider(settings(searxng_url=server.url()), user_agent="ua")
        with pytest.raises(SearchProviderError, match="redirect"):
            await provider.search("q", max_results=5)
        await provider.aclose()
    assert [r.target.split(b"?")[0] for r in server.requests] == [b"/search"]

