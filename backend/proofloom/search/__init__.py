"""Search providers (Phase 3 Stage 4): URL DISCOVERY ONLY.

A provider turns a query into untrusted candidate URLs plus display metadata. Nothing here
fetches a result page: every page is fetched, if at all, by ``tools.fetcher.SafeFetcher``.
Provider modules (``searxng``, ``ddgs_provider``) are imported lazily by ``factory``.
"""

from proofloom.search.base import SearchProvider
from proofloom.search.errors import (
    SearchBusyError,
    SearchClosedError,
    SearchConfigError,
    SearchError,
    SearchProviderError,
    SearchQueryError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.factory import build_search_provider, build_search_service
from proofloom.search.normalize import merge_responses, normalize_hits, normalize_query
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit, RejectedHit, SearchHit, SearchResponse

__all__ = [
    "RawHit",
    "RejectedHit",
    "SearchBusyError",
    "SearchClosedError",
    "SearchConfigError",
    "SearchError",
    "SearchHit",
    "SearchProvider",
    "SearchProviderError",
    "SearchQueryError",
    "SearchRateLimitedError",
    "SearchResponse",
    "SearchService",
    "SearchTimeoutError",
    "SearchUnavailableError",
    "build_search_provider",
    "build_search_service",
    "merge_responses",
    "normalize_hits",
    "normalize_query",
]
