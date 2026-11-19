"""Query and result normalisation: pure, deterministic, no I/O and no DNS.

Every result URL goes through the Stage 2 rules (``tools/urls.parse_fetchable`` with the fetch
``allowed_ports``) before it can become a ``SearchHit``. This is a pre-filter only: DNS and IP
policy are still enforced at connect time by SafeFetcher, which re-validates every redirect hop.
Deduplication uses the existing ``url_hash`` (canonical form); the hit keeps the request form.

Determinism: the same raw provider output always produces the same hits, ranks and rejections.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import re
from collections.abc import Iterable, Sequence
from typing import Any

from proofloom.search.errors import SearchQueryError
from proofloom.search.types import RawHit, RejectedHit, SearchHit, SearchResponse
from proofloom.tools.net_guard import is_public_address
from proofloom.tools.text import normalise_inline
from proofloom.tools.urls import (
    MAX_URL_LENGTH,
    UnsafeURLError,
    parse_fetchable,
    request_url,
    url_hash,
)

MAX_RAW_HITS = 100          # raw items examined per provider response
MAX_TITLE_CHARS = 300
MAX_SNIPPET_CHARS = 1_000
MAX_ENGINE_CHARS = 64

# Control characters other than tab/newline/CR make a query invalid (they are never typed).
_QUERY_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]")
# Bidirectional overrides/isolates and marks: invisible, and used to disguise text.
_BIDI = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069]")
# Anything below 0x21 (incl. space), DEL and C1 cannot appear in a result URL we accept.
_URL_FORBIDDEN = re.compile(r"[\u0000- \u007f-\u009f\u200E\u200F\u202A-\u202E\u2066-\u2069]")
# Engine directives: DuckDuckGo/SearXNG bangs (!w, !!g = external redirect) and SearXNG
# language selectors (:en, :de-CH). Neutralised so a query cannot redirect off-engine.
_LANG_DIRECTIVE = re.compile(r"^:[A-Za-z]{2,3}(-[A-Za-z]{2,4})?$")
_ENGINE_NAME = re.compile(r"^[\w .\-]+$")

# DuckDuckGo's click-tracking wrapper ``https://duckduckgo.com/l/?uddg=<target>``.
_DDG_HOSTS = frozenset({"duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com",
                        "lite.duckduckgo.com"})


def normalize_query(text: object, *, max_chars: int) -> str:
    """The query exactly as it will be sent. Raises ``SearchQueryError``."""
    if not isinstance(text, str):
        raise SearchQueryError("invalid_query")
    if _QUERY_CONTROL.search(text):
        raise SearchQueryError("invalid_query")
    text = normalise_inline(_BIDI.sub("", text))
    tokens = [t for t in text.split(" ")
              if t and not t.startswith("!") and not _LANG_DIRECTIVE.match(t)]
    query = " ".join(tokens).lstrip("\\").strip()   # leading "\" = DuckDuckGo "go to first hit"
    if not query:
        raise SearchQueryError("empty_query")
    if len(query) > max_chars:
        raise SearchQueryError("query_too_long")
    return query


def clean_text(value: object, limit: int) -> str | None:
    """Display text: NFC, controls/invisibles/bidi removed, single spaces, capped. None if empty
    or not a string (a malformed optional field never rejects the hit)."""
    if not isinstance(value, str):
        return None
    value = normalise_inline(_BIDI.sub("", value[: limit * 4]))
    if len(value) > limit:
        value = value[:limit].rstrip()
    return value or None


def _clean_engine(value: object) -> str | None:
    name = clean_text(value, MAX_ENGINE_CHARS)
    return name if name is not None and _ENGINE_NAME.match(name) else None


def _printable_url(value: str) -> str | None:
    if not value or len(value) > MAX_URL_LENGTH or _URL_FORBIDDEN.search(value):
        return None
    return value


def _unwrap_ddg(url: str) -> str:
    """One level of ``duckduckgo.com/l/?uddg=`` unwrapping; anything else is returned as is.
    DuckDuckGo's HTML endpoint emits the wrapper scheme-relative (``//duckduckgo.com/l/?...``);
    only for those exact hosts is ``https:`` assumed."""
    candidate = "https:" + url if url.startswith("//") else url
    try:
        u = request_url(candidate)
    except UnsafeURLError:
        return url
    if u.host.lower() not in _DDG_HOSTS:
        return url
    if u.path not in ("/l/", "/l"):
        return url
    targets = u.params.get_list("uddg")
    return targets[0] if len(targets) == 1 and targets[0] else url


def _is_internal(host: str, internal_hosts: frozenset[str]) -> bool:
    host = host.rstrip(".")
    return any(host == h or host.endswith("." + h) for h in internal_hosts)


def validate_hit_url(value: object, *, allowed_ports: frozenset[int],
                     internal_hosts: frozenset[str] = frozenset()) -> tuple[Any, str]:
    """``(url, "")`` for an acceptable result URL (the ``httpx.URL`` from
    ``tools.urls.parse_fetchable``), else ``(None, reason)``."""
    if not isinstance(value, str):
        return None, "malformed_hit"
    raw = value.strip(" \t\r\n")
    if not raw:
        return None, "malformed_hit"
    if _printable_url(raw) is None:
        return None, "invalid_url"
    target = _unwrap_ddg(raw)
    if target is not raw and _printable_url(target) is None:
        return None, "invalid_url"
    try:
        u = parse_fetchable(target, allowed_ports)
    except UnsafeURLError as exc:
        return None, exc.reason
    host = u.raw_host.decode("ascii").lower()
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and not is_public_address(literal):
        return None, "blocked_address"   # early, same policy; the fetcher enforces it anyway
    if _is_internal(host, internal_hosts):
        return None, "provider_internal"
    return u, ""


def normalize_hits(raw_hits: Sequence[RawHit], *, provider: str, max_results: int,
                   allowed_ports: Iterable[int],
                   internal_hosts: frozenset[str] = frozenset(),
                   ) -> tuple[tuple[SearchHit, ...], tuple[RejectedHit, ...]]:
    """Validate, deduplicate (first occurrence wins) and rank 1..n in provider order.

    Processing stops once ``max_results`` hits are accepted; later raw items are not examined
    and not reported. Rejections before that point are reported with their reason."""
    ports = frozenset(allowed_ports)
    hits: list[SearchHit] = []
    rejected: list[RejectedHit] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_hits[:MAX_RAW_HITS], start=1):
        if len(hits) >= max_results:
            break
        if not isinstance(item, RawHit):
            rejected.append(RejectedHit(index, "malformed_hit"))
            continue
        raw_url = item.url.strip(" \t\r\n") if isinstance(item.url, str) else None
        shown = _printable_url(raw_url) if raw_url else None
        u, reason = validate_hit_url(item.url, allowed_ports=ports, internal_hosts=internal_hosts)
        if u is None:
            rejected.append(RejectedHit(index, reason, shown))
            continue
        digest = url_hash(u)
        if digest in seen:
            rejected.append(RejectedHit(index, "duplicate", shown))
            continue
        seen.add(digest)
        hits.append(SearchHit(
            url=str(u), url_hash=digest, rank=len(hits) + 1, provider_rank=index,
            provider=provider, title=clean_text(item.title, MAX_TITLE_CHARS),
            snippet=clean_text(item.snippet, MAX_SNIPPET_CHARS),
            engine=_clean_engine(item.engine)))
    return tuple(hits), tuple(rejected)


def merge_responses(responses: Sequence[SearchResponse], *,
                    max_results: int) -> tuple[SearchHit, ...]:
    """Merge several queries' hits: interleave by (rank, query position), drop repeated
    ``url_hash`` (first wins), re-rank 1..n. Deterministic for identical inputs."""
    ordered = sorted(
        ((hit.rank, qi, hit) for qi, response in enumerate(responses) for hit in response.hits),
        key=lambda t: (t[0], t[1]))
    merged: list[SearchHit] = []
    seen: set[str] = set()
    for _rank, _qi, hit in ordered:
        if hit.url_hash in seen:
            continue
        seen.add(hit.url_hash)
        merged.append(dataclasses.replace(hit, rank=len(merged) + 1))
        if len(merged) >= max_results:
            break
    return tuple(merged)
