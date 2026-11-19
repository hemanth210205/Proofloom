"""SafeFetcher: one fetch = a guarded redirect chain with strict type, size and time limits.

``fetch()`` returns ``FetchResult`` or ``FetchFailure`` and never raises for network or policy
problems. It raises only for programming/shutdown errors (``TransportClosedError``, ticket errors)
and propagates ``asyncio.CancelledError``.

Per hop: URL rules (``parse_fetchable``) → robots for that hop's origin (no ticket, no permit held)
→ the exchange through ``SafeTransport`` (DNS/IP/peer guard, dispatch-boundary politeness).
Logs carry only ``redact_url`` (scheme://host[:port]), reason codes and HTTP status.
"""

from __future__ import annotations

import asyncio
import logging
import ssl
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import httpcore
import httpx

from proofloom.core.config import FetchSettings
from proofloom.tools.decoding import (
    BoundedDecoder,
    DecodeError,
    ResponseTooLarge,
    UnsupportedEncoding,
)
from proofloom.tools.net_guard import (
    BlockedDestinationError,
    ResolutionError,
    SafeTransport,
)
from proofloom.tools.scheduling import TicketError, TransportClosedError
from proofloom.tools.urls import UnsafeURLError, parse_fetchable, redact_url, resolve_reference

logger = logging.getLogger(__name__)

PAGE_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_WRITE_TIMEOUT_SECONDS = 10.0


class FetchFailureReason(StrEnum):
    INVALID_URL = "invalid_url"
    UNSUPPORTED_SCHEME = "unsupported_scheme"
    CREDENTIALS_IN_URL = "credentials_in_url"
    NONCANONICAL_IP = "noncanonical_ip"
    BLOCKED_HOST = "blocked_host"
    PORT_NOT_ALLOWED = "port_not_allowed"
    BLOCKED_ADDRESS = "blocked_address"
    DNS_FAILURE = "dns_failure"
    CONNECT_FAILED = "connect_failed"
    TLS_ERROR = "tls_error"
    TIMEOUT = "timeout"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    ROBOTS_DISALLOWED = "robots_disallowed"
    ROBOTS_UNAVAILABLE = "robots_unavailable"
    HTTP_ERROR = "http_error"
    UNSUPPORTED_TYPE = "unsupported_type"
    UNSUPPORTED_ENCODING = "unsupported_encoding"
    DECODE_ERROR = "decode_error"
    TOO_LARGE = "too_large"
    TRANSPORT_ERROR = "transport_error"


@dataclass(frozen=True, slots=True)
class FetchResult:
    url: str                      # the caller's ORIGINAL url (never a canonical form)
    final_url: str                # after redirects (request form)
    status: int
    content_type: str
    charset: str | None
    body: bytes
    redirects: tuple[str, ...] = ()
    elapsed_s: float = 0.0
    truncated: bool = False       # only in truncate mode (robots)


@dataclass(frozen=True, slots=True)
class FetchFailure:
    url: str
    reason: FetchFailureReason
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class _Redirect:
    location: str


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes | None:
    lname = name.lower()
    for key, value in headers:
        if key.lower() == lname:
            return value
    return None


def _content_type(raw: bytes | None) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    parts = [p.strip() for p in raw.decode("latin-1").split(";")]
    ctype = parts[0].lower() or None
    charset = None
    for param in parts[1:]:
        key, _, value = param.partition("=")
        if key.strip().lower() == "charset" and value.strip():
            charset = value.strip().strip('"').lower()
    return ctype, charset


def _has_ssl_cause(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        if isinstance(cur, ssl.SSLError):
            return True
        seen.add(id(cur))
        cur = cur.__cause__ or cur.__context__
    return False


class SafeFetcher:
    def __init__(self, settings: FetchSettings, *, transport: SafeTransport | None = None,
                 robots: object | None = None) -> None:
        if transport is not None and not isinstance(transport, SafeTransport):
            raise TypeError("SafeFetcher only accepts a SafeTransport")
        from proofloom.tools.robots import RobotsPolicy

        self.settings = settings
        self._owns_transport = transport is None
        self.transport = transport if transport is not None else SafeTransport(settings)
        self.robots = robots if robots is not None else RobotsPolicy(self)
        self.allowed_ports = frozenset(settings.allowed_ports)

    async def __aenter__(self) -> SafeFetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_transport:
            await self.transport.aclose()

    @property
    def available_permits(self) -> int:
        return self.transport.scheduler.S_free

    # ------------------------------------------------------------ public

    async def fetch(self, url: str) -> FetchResult | FetchFailure:
        if self.transport.closing:
            raise TransportClosedError("fetcher is closed")
        started = time.perf_counter()
        try:
            async with asyncio.timeout(self.settings.total_timeout_seconds):
                outcome = await self.fetch_chain(
                    url, check_robots=self.settings.respect_robots,
                    max_bytes=self.settings.max_bytes, on_limit="fail",
                    content_types=PAGE_CONTENT_TYPES)
        except TimeoutError:
            outcome = FetchFailure(url, FetchFailureReason.TIMEOUT)
        if isinstance(outcome, FetchFailure):
            logger.info("fetch failed", extra={
                "target": redact_url(url), "reason": outcome.reason.value,
                "http_status": outcome.http_status})
            return outcome
        logger.info("fetch ok", extra={
            "target": redact_url(outcome.final_url), "http_status": outcome.status,
            "bytes": len(outcome.body), "redirect_count": len(outcome.redirects),
            "elapsed_s": round(time.perf_counter() - started, 3)})
        return outcome

    # ------------------------------------------------------------ chain (also used by robots)

    async def fetch_chain(
        self, url: str, *, check_robots: bool, max_bytes: int,
        on_limit: Literal["fail", "truncate"], content_types: frozenset[str] | None,
    ) -> FetchResult | FetchFailure:
        started = time.perf_counter()
        current = url
        redirects: list[str] = []
        seen: set[str] = set()
        for _hop in range(self.settings.max_redirects + 1):
            try:
                u = parse_fetchable(current, self.allowed_ports)
            except UnsafeURLError as exc:
                return FetchFailure(url, FetchFailureReason(exc.reason))
            key = str(u)
            if key in seen:
                return FetchFailure(url, FetchFailureReason.TOO_MANY_REDIRECTS)
            seen.add(key)
            if check_robots:
                verdict = await self.robots.check(u)      # type: ignore[attr-defined]
                if verdict is not None:
                    return FetchFailure(url, verdict)
            outcome = await self._exchange(u, max_bytes=max_bytes, on_limit=on_limit,
                                           content_types=content_types)
            if isinstance(outcome, _Redirect):
                try:
                    current = resolve_reference(u, outcome.location)
                except (httpx.InvalidURL, TypeError, ValueError):
                    return FetchFailure(url, FetchFailureReason.INVALID_URL)
                redirects.append(current)
                continue
            if isinstance(outcome, FetchFailure):
                return FetchFailure(url, outcome.reason, outcome.http_status)
            status, ctype, charset, body, truncated = outcome
            return FetchResult(url=url, final_url=str(u), status=status, content_type=ctype,
                               charset=charset, body=body, redirects=tuple(redirects),
                               elapsed_s=round(time.perf_counter() - started, 3),
                               truncated=truncated)
        return FetchFailure(url, FetchFailureReason.TOO_MANY_REDIRECTS)

    # ------------------------------------------------------------ one exchange

    async def _exchange(
        self, u: httpx.URL, *, max_bytes: int, on_limit: Literal["fail", "truncate"],
        content_types: frozenset[str] | None,
    ) -> tuple[int, str, str | None, bytes, bool] | _Redirect | FetchFailure:
        s = self.settings
        headers = [
            (b"User-Agent", s.user_agent.encode("ascii", "replace")),
            (b"Accept", b"text/html, application/xhtml+xml, text/plain;q=0.9"),
            (b"Accept-Encoding", b"gzip, deflate"),
        ]
        timeouts = {"connect": s.connect_timeout_seconds, "read": s.read_timeout_seconds,
                    "write": _WRITE_TIMEOUT_SECONDS, "pool": s.connect_timeout_seconds}
        fail = lambda reason, status=None: FetchFailure(str(u), reason, status)  # noqa: E731
        try:
            async with self.transport.stream(u, headers, timeouts) as response:
                status = response.status
                rh = response.headers
                if status in REDIRECT_STATUSES:
                    location = _header(rh, b"location")
                    if not location:
                        return fail(FetchFailureReason.HTTP_ERROR, status)
                    return _Redirect(location.decode("latin-1"))
                if not 200 <= status < 300:
                    return fail(FetchFailureReason.HTTP_ERROR, status)
                ctype, charset = _content_type(_header(rh, b"content-type"))
                if content_types is not None and ctype not in content_types:
                    return fail(FetchFailureReason.UNSUPPORTED_TYPE)
                declared = _header(rh, b"content-length")
                if declared is not None and on_limit == "fail":
                    try:
                        if int(declared) > max_bytes:
                            return fail(FetchFailureReason.TOO_LARGE)  # body never read
                    except ValueError:
                        return fail(FetchFailureReason.TRANSPORT_ERROR)
                encoding = _header(rh, b"content-encoding")
                decoder = BoundedDecoder(
                    encoding.decode("latin-1") if encoding else None, max_decoded=max_bytes,
                    max_compressed=max_bytes, on_limit=on_limit)
                body = bytearray()
                async for chunk in response.aiter_stream():
                    body += decoder.feed(chunk)
                    if decoder.limit_reached:
                        break                         # leaving the block closes, never drains
                else:
                    body += decoder.finish()
                return status, ctype or "", charset, bytes(body), decoder.limit_reached
        except (TransportClosedError, TicketError):
            raise
        except UnsupportedEncoding:
            return fail(FetchFailureReason.UNSUPPORTED_ENCODING)
        except ResponseTooLarge:
            return fail(FetchFailureReason.TOO_LARGE)
        except DecodeError:
            return fail(FetchFailureReason.DECODE_ERROR)
        except BlockedDestinationError as exc:
            return fail(FetchFailureReason(exc.reason))
        except ResolutionError:
            return fail(FetchFailureReason.DNS_FAILURE)
        except httpcore.TimeoutException:
            return fail(FetchFailureReason.TIMEOUT)
        except httpcore.ConnectError as exc:
            return fail(FetchFailureReason.TLS_ERROR if _has_ssl_cause(exc)
                        else FetchFailureReason.CONNECT_FAILED)
        except (httpcore.NetworkError, httpcore.ProtocolError, httpcore.UnsupportedProtocol,
                ssl.SSLError) as exc:
            return fail(FetchFailureReason.TLS_ERROR if _has_ssl_cause(exc)
                        else FetchFailureReason.TRANSPORT_ERROR)
