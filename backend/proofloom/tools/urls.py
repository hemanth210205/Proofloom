"""URL validation, the request URL vs. the canonical URL, hashing and log redaction.

Two representations that must never be confused:

* ``request_url`` — the ONLY form ever sent. Validation plus changes that are equivalent by
  RFC 3986/9110 (scheme/host case, IDNA, explicit default port, fragment). Path and query are left
  exactly as httpx encodes them: never sorted, deduplicated or stripped of parameters. httpx's own
  encoder percent-encodes characters that are invalid in a URL (space, ``<>"``, non-ASCII) and
  removes dot segments; that is the only rewriting of path/query.
* ``canonical_url`` — DEDUPLICATION AND HASHING ONLY (``sources.normalized_url``, ``url_hash``).
  Additionally drops tracking parameters, stably sorts the query by key, upper-cases escape hex
  and decodes escaped unreserved characters (RFC 3986 §6.2.2). It can map distinct request URLs to
  one hash; that only affects duplicate detection, never what is fetched.
"""

from __future__ import annotations

import hashlib
import ipaddress
import re

import httpx

MAX_URL_LENGTH = 2048
DEFAULT_PORTS = {"http": 80, "https": 443}

# Exact names and suffixes that never identify a public web host.
_BLOCKED_NAMES = frozenset({"localhost"})
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
# A label that is purely decimal digits or a 0x-hex number: hosts made only of such labels are
# numeric IPv4 spellings (2130706433, 0x7f.1, 127.1, 017700000001) unless canonical dotted-quad.
_NUMERIC_LABEL = re.compile(r"^(0x[0-9a-f]*|[0-9]+)$", re.IGNORECASE)

TRACKING_PARAMS = frozenset({
    "gclid", "fbclid", "msclkid", "dclid", "yclid", "mc_cid", "mc_eid", "igshid", "_ga",
})
TRACKING_PREFIXES = ("utm_",)

_ESCAPE = re.compile(rb"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)


class UnsafeURLError(ValueError):
    """A URL that must not be fetched. ``reason`` is a FetchFailureReason value. The message never
    contains the URL itself."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _parse(url: str | httpx.URL) -> httpx.URL:
    if isinstance(url, httpx.URL):
        return url
    if not isinstance(url, str) or len(url) > MAX_URL_LENGTH:
        raise UnsafeURLError("invalid_url")
    try:
        return httpx.URL(url)
    except (httpx.InvalidURL, TypeError, ValueError) as exc:
        raise UnsafeURLError("invalid_url") from exc


def request_url(url: str | httpx.URL) -> httpx.URL:
    """The form that is sent. Raises ``UnsafeURLError`` for structurally unusable URLs."""
    u = _parse(url)
    if len(str(u)) > MAX_URL_LENGTH:
        raise UnsafeURLError("invalid_url")
    if u.scheme not in DEFAULT_PORTS:
        raise UnsafeURLError("unsupported_scheme")
    if u.userinfo:
        raise UnsafeURLError("credentials_in_url")
    if not u.raw_host:
        raise UnsafeURLError("invalid_url")
    if u.fragment:
        u = u.copy_with(fragment=None)
    if u.port is not None and u.port == DEFAULT_PORTS[u.scheme]:
        u = u.copy_with(port=None)  # httpx keeps ":443" when the input scheme was upper-case
    return u


def resolve_reference(base: httpx.URL, reference: str) -> str:
    """Resolve a redirect ``Location`` against ``base`` (RFC 3986 §5).

    httpx (like urllib's urljoin) drops an EMPTY query: ``/p?`` becomes ``/p``. RFC 3986 §5.3
    keeps a defined-but-empty query, and ``/p?`` is a distinct request target, so it is restored.
    The fragment is dropped (never sent)."""
    joined = base.join(reference).copy_with(fragment=None)
    out = str(joined)
    ref = reference.split("#", 1)[0]
    if "?" in ref and ref.split("?", 1)[1] == "" and "?" not in out:
        out += "?"
    return out


def effective_port(u: httpx.URL) -> int:
    return u.port if u.port is not None else DEFAULT_PORTS[u.scheme]


def host_of(url: str | httpx.URL) -> str:
    """Lower-case ASCII (IDNA) host, without brackets or port."""
    return request_url(url).raw_host.decode("ascii").lower()


def parse_fetchable(url: str | httpx.URL, allowed_ports: list[int] | frozenset[int]) -> httpx.URL:
    """``request_url`` plus every rejection rule. Canonical IP literals pass; they are judged by
    the IP policy at connect time (tools/net_guard.py)."""
    u = request_url(url)
    host = u.raw_host.decode("ascii").lower()
    if "%" in host:  # IPv6 zone id (fe80::1%25eth0)
        raise UnsafeURLError("invalid_url")
    try:
        ipaddress.ip_address(host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False
    if not is_ip_literal:
        name = host[:-1] if host.endswith(".") else host
        labels = name.split(".")
        if not name or any(not label for label in labels):
            raise UnsafeURLError("invalid_url")
        if all(_NUMERIC_LABEL.match(label) for label in labels):
            raise UnsafeURLError("noncanonical_ip")
        if name in _BLOCKED_NAMES or name.endswith(_BLOCKED_SUFFIXES) or len(labels) < 2:
            raise UnsafeURLError("blocked_host")
    if effective_port(u) not in allowed_ports:
        raise UnsafeURLError("port_not_allowed")
    return u


def _normalise_escapes(data: bytes) -> bytes:
    def repl(match: re.Match[bytes]) -> bytes:
        byte = int(match.group(1), 16)
        return bytes([byte]) if byte in _UNRESERVED else b"%" + match.group(1).upper()

    return _ESCAPE.sub(repl, data)


def _is_tracking(segment: bytes) -> bool:
    key = segment.split(b"=", 1)[0].lower()
    try:
        name = key.decode("ascii")
    except UnicodeDecodeError:
        return False
    return name in TRACKING_PARAMS or name.startswith(TRACKING_PREFIXES)


def canonical_url(url: str | httpx.URL) -> str:
    """Canonical form for deduplication/hashing ONLY. Never fetch this."""
    u = request_url(url)
    raw = u.raw_path
    path, sep, query = raw.partition(b"?")
    path = _normalise_escapes(path) or b"/"
    out = u.raw_scheme + b"://" + _host_for_url(u) + _port_suffix(u) + path
    if sep:
        segments = [_normalise_escapes(s) for s in query.split(b"&")] if query else []
        kept = [s for s in segments if not _is_tracking(s)]
        if kept:
            kept.sort(key=lambda s: s.split(b"=", 1)[0])  # stable: duplicates keep their order
            out += b"?" + b"&".join(kept)
        elif not segments:
            out += b"?"  # "?" with an empty query stays distinct from no query
        # a query of only tracking parameters is equivalent to no query
    return out.decode("ascii")


def url_hash(url: str | httpx.URL) -> str:
    return hashlib.sha256(canonical_url(url).encode("ascii")).hexdigest()


def _host_for_url(u: httpx.URL) -> bytes:
    host = u.raw_host.lower()
    return b"[" + host + b"]" if b":" in host else host


def _port_suffix(u: httpx.URL) -> bytes:
    return b"" if u.port is None else b":" + str(u.port).encode("ascii")


def host_header(u: httpx.URL) -> bytes:
    """Value for the ``Host`` request header (httpcore does not add one)."""
    return _host_for_url(u) + _port_suffix(u)


def redact_url(url: str | httpx.URL) -> str:
    """``scheme://host[:port]`` only — the ONLY form of a URL that may appear in logs."""
    try:
        u = _parse(url)
        scheme = u.scheme if u.scheme in DEFAULT_PORTS else "other"
        return f"{scheme}://{_host_for_url(u).decode('ascii')}{_port_suffix(u).decode('ascii')}"
    except (UnsafeURLError, UnicodeDecodeError, AttributeError):
        return "<unparseable-url>"
