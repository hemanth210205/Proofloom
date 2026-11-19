"""Build the configured search provider/service. Imports of provider modules are lazy, so the
``ddgs`` package is never imported unless that provider is selected."""

from __future__ import annotations

from proofloom.core.config import SearchSettings, Settings
from proofloom.search.base import SearchProvider
from proofloom.search.errors import SearchConfigError
from proofloom.search.service import SearchService


def build_search_provider(search: SearchSettings, *, user_agent: str) -> SearchProvider:
    if search.provider == "searxng":
        from proofloom.search.searxng import SearxngProvider

        return SearxngProvider(search, user_agent=user_agent)
    if search.provider == "ddgs":
        from proofloom.search.ddgs_provider import DdgsProvider

        return DdgsProvider(search)
    raise SearchConfigError("unknown_provider")


def build_search_service(settings: Settings) -> SearchService:
    provider = build_search_provider(settings.search, user_agent=settings.fetch.user_agent)
    return SearchService(provider, settings.search, allowed_ports=settings.fetch.allowed_ports)
