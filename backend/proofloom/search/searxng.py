"""SearXNG adapter (JSON API) over httpx.

The endpoint is fixed at construction from the operator-configured ``searxng_url`` and is never
derived from a result. Like the Ollama client this is a trusted, operator-chosen service (usually
``http://127.0.0.1:8888``), so it does not go through SafeTransport, whose SSRF policy is for
untrusted page URLs and would correctly refuse loopback. Instead the client is locked down:

* ``trust_env=False``: no HTTP(S)_PROXY/ALL_PROXY, netrc or env certificates;
* ``follow_redirects=False``: any 3xx is an error (also stops SearXNG "external bang" redirects);
* cookies are cleared after every response (no cross-request state);
* ``Accept-Encoding: identity``, and any encoded response is refused, so the byte cap counts the
  exact bytes received (no decompression bomb);
* the body is capped at ``max_response_bytes`` (declared length checked first, then streamed);
* ``application/json`` only, strict UTF-8, top-level shape checked; malformed items become
  ``RawHit(url=None)`` and are rejected individually by the normaliser.

Requires ``search.formats: [html, json]`` in the instance's settings.yml (403 otherwise).
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx

from proofloom.core.config import SearchSettings
from proofloom.search.errors import (
    SearchClosedError,
    SearchConfigError,
    SearchProviderError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.normalize import MAX_RAW_HITS
from proofloom.search.types import RawHit

_SAFESEARCH = {"off": "0", "moderate": "1", "on": "2"}
_MAX_CONNECT_SECONDS = 5.0


def _media_type(value: str | None) -> str:
    return (value or "").split(";", 1)[0].strip().lower()


class SearxngProvider:
    name = "searxng"
    timeouts_retryable = True

    def __init__(self, settings: SearchSettings, *, user_agent: str,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not settings.searxng_url:
            raise SearchConfigError("searxng_url_missing")
        self.settings = settings
        base = httpx.URL(settings.searxng_url)
        self.endpoint = base.copy_with(path=base.path.rstrip("/") + "/search", query=None,
                                       fragment=None)
        self.internal_hosts = frozenset({base.host.lower()})
        timeout = settings.timeout_seconds
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, _MAX_CONNECT_SECONDS)),
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            headers={"User-Agent": user_agent, "Accept": "application/json",
                     "Accept-Encoding": "identity"},
        )
        self._closed = False

    async def aclose(self) -> None:
        self._closed = True
        await self._client.aclose()

    def _params(self, query: str) -> dict[str, str]:
        params = {"q": query, "format": "json", "pageno": "1", "categories": "general",
                  "safesearch": _SAFESEARCH[self.settings.safesearch]}
        if self.settings.searxng_language:
            params["language"] = self.settings.searxng_language
        return params

    async def search(self, query: str, *, max_results: int) -> Sequence[RawHit]:
        if self._closed:
            raise SearchClosedError("closed")
        cap = self.settings.max_response_bytes
        try:
            async with self._client.stream("GET", self.endpoint,
                                           params=self._params(query)) as response:
                self._client.cookies.clear()
                self._check_response(response, cap)
                body = bytearray()
                async for chunk in response.aiter_raw():
                    body += chunk
                    if len(body) > cap:
                        raise SearchProviderError("too_large")   # leaving the block closes it
        except httpx.TimeoutException:
            raise SearchTimeoutError("timeout") from None
        except httpx.ConnectError:
            raise SearchUnavailableError("connect_failed") from None
        except httpx.TransportError:
            raise SearchProviderError("transport_error", retryable=True) from None
        except httpx.HTTPError:
            raise SearchProviderError("transport_error") from None
        # No truncation to max_results here: the normaliser stops after max_results ACCEPTED
        # hits, so rejected items never use up slots. MAX_RAW_HITS bounds the work.
        return self._parse(bytes(body))

    @staticmethod
    def _check_response(response: httpx.Response, cap: int) -> None:
        status = response.status_code
        if 300 <= status < 400:
            raise SearchProviderError("redirect", status=status)
        if status == 403:
            raise SearchConfigError("json_format_disabled", status=status)
        if status == 429:
            raise SearchRateLimitedError("rate_limited", status=status)
        if status >= 500:
            raise SearchProviderError("http_5xx", status=status, retryable=True)
        if status != 200:
            raise SearchProviderError("http_error", status=status)
        if _media_type(response.headers.get("content-type")) != "application/json":
            raise SearchProviderError("invalid_content_type", status=status)
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise SearchProviderError("unsupported_encoding", status=status)
        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                too_large = int(declared) > cap
            except ValueError:
                raise SearchProviderError("invalid_payload", status=status) from None
            if too_large:
                raise SearchProviderError("too_large", status=status)

    @staticmethod
    def _parse(body: bytes) -> list[RawHit]:
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise SearchProviderError("invalid_payload") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise SearchProviderError("invalid_payload")
        raw: list[RawHit] = []
        for item in payload["results"][:MAX_RAW_HITS]:
            if isinstance(item, dict):
                raw.append(RawHit(url=item.get("url"), title=item.get("title"),
                                  snippet=item.get("content"), engine=item.get("engine")))
            else:
                raw.append(RawHit(url=None))
        return raw
