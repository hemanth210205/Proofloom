"""Search data types.

* ``RawHit``: what a provider adapter extracted from its payload. Every field is UNTRUSTED and
  of unknown type; only ``normalize.normalize_hits`` turns it into a ``SearchHit``.
* ``SearchHit``: a validated candidate URL plus display metadata. Discovery metadata only: the
  title/snippet are never evidence (evidence comes only from pages fetched by SafeFetcher).
* Field names line up with ``task_sources`` (url, url_hash, provider, search_query, search_rank,
  reason) so Stage 5 can persist them without translation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RawHit:
    url: object
    title: object = None
    snippet: object = None
    engine: object = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    url: str               # request form (tools/urls.request_url): what SafeFetcher receives
    url_hash: str          # tools/urls.url_hash of the canonical form (= task_sources.url_hash)
    rank: int              # 1..n after validation and deduplication (= task_sources.search_rank)
    provider_rank: int     # 1-based position in the provider's raw list
    provider: str          # = task_sources.provider
    title: str | None = None
    snippet: str | None = None
    engine: str | None = None


@dataclass(frozen=True, slots=True)
class RejectedHit:
    provider_rank: int
    reason: str            # FetchFailureReason value, or duplicate / malformed_hit / ...
    url: str | None = None  # the raw string when it is printable and within MAX_URL_LENGTH


@dataclass(frozen=True, slots=True)
class SearchResponse:
    query: str             # the normalised query actually sent (= task_sources.search_query)
    provider: str
    hits: tuple[SearchHit, ...]
    rejected: tuple[RejectedHit, ...] = ()
    attempts: int = 1
    elapsed_s: float = 0.0
