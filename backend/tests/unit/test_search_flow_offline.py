"""Offline search → SafeFetcher → Stage 3 pipeline.

The search side is a real ``SearchService`` over a real ``SearxngProvider`` talking to a local
SearXNG stand-in (loopback, JSON). Its results are untrusted: hostile ones (metadata IP,
``file:``, loopback, the instance itself) are rejected before any fetch. Accepted hits are then
fetched ONLY through ``SafeFetcher`` with Stage 2's test-only resolver/loopback injection
(tests/unit/netfixtures.py) and go through extract → select_evidence → quality. Nothing touches
the internet; production defaults still refuse loopback.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from proofloom.core.config import EvidenceSettings, SearchSettings
from proofloom.database.models.enums import SourceType, TaskSourceStatus
from proofloom.search import SearchService, merge_responses
from proofloom.search.searxng import SearxngProvider
from proofloom.tools.evidence import select_evidence
from proofloom.tools.extract import ExtractedDocument, extract_async
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult, SafeFetcher
from proofloom.tools.quality import assess_quality
from tests.unit.netfixtures import FakeResolver, LocalServer, Reply, make_fetcher, settings_for
from tests.unit.search_fakes import no_external_dns  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("no_external_dns")

HTML_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "html"
HTML = [("Content-Type", "text/html; charset=utf-8")]
QUESTION = "How did solar panel efficiency change in 2026?"


def page(name: str) -> Reply:
    return Reply(headers=HTML, body=(HTML_DIR / f"{name}.html").read_bytes())


def searx_payload(page_port: int, searx_port: int) -> bytes:
    def site(host: str, path: str) -> str:
        return f"http://{host}:{page_port}{path}"

    return json.dumps({"results": [
        {"url": site("site-a.test", "/solar"), "title": "Solar", "content": "efficiency"},
        {"url": "http://169.254.169.254/latest/meta-data/", "title": "metadata"},
        {"url": site("site-a.test", "/solar?utm_source=x#top"), "title": "dup"},
        {"url": "file:///etc/passwd"},
        {"url": f"http://127.0.0.1:{page_port}/solar", "title": "loopback literal"},
        {"url": f"http://127.0.0.1:{searx_port}/preferences", "title": "instance itself"},
        {"url": site("site-b.test", "/cache"), "title": "Docs"},
    ]}).encode()


async def test_search_hits_are_fetched_only_through_safe_fetcher() -> None:
    async with LocalServer({"/solar": page("article_full"),
                            "/cache": page("docs_page")}) as pages:
        async with LocalServer() as searx:
            searx._handler = {"/search": Reply(
                headers=[("Content-Type", "application/json")],
                body=searx_payload(pages.port, searx.port))}
            ss = SearchSettings(provider="searxng", searxng_url=searx.url(),
                                min_interval_seconds=0.0)
            fetch_settings = settings_for(pages.port)
            service = SearchService(SearxngProvider(ss, user_agent="t"), ss,
                                    allowed_ports=fetch_settings.allowed_ports)
            response = await service.search("solar panel efficiency")
            await service.aclose()

            # the search side never contacted a result host
            assert pages.requests == [] and len(searx.requests) == 1
            assert [h.url for h in response.hits] == [
                f"http://site-a.test:{pages.port}/solar", f"http://site-b.test:{pages.port}/cache"]
            # only the page server's port is allowed here, so the port rule fires first for the
            # metadata IP (port 80) and the instance itself
            assert [r.reason for r in response.rejected] == [
                "port_not_allowed", "duplicate", "unsupported_scheme", "blocked_address",
                "port_not_allowed"]

            resolver = FakeResolver({"site-a.test": ["127.0.0.1"], "site-b.test": ["127.0.0.1"]})
            async with make_fetcher(fetch_settings, resolver=resolver) as fetcher:
                results = [await fetcher.fetch(h.url) for h in response.hits]

    assert sorted(set(resolver.calls)) == ["site-a.test", "site-b.test"]
    assert pages.targets() == [b"/solar", b"/cache"]
    fetched = [r for r in results if isinstance(r, FetchResult)]
    assert len(fetched) == 2
    docs = []
    for r in fetched:
        d = await extract_async(r, max_chars=fetch_settings.max_text_chars)
        assert isinstance(d, ExtractedDocument)
        docs.append(d)
    selection = select_evidence(docs, question=QUESTION, search_query=response.query,
                                settings=EvidenceSettings())
    assert [o.status for o in selection.outcomes] == [TaskSourceStatus.FETCHED,
                                                      TaskSourceStatus.FETCHED]
    assert selection.candidates and selection.candidates[0].source_position == 0
    fetched_at = datetime(2026, 11, 6, tzinfo=UTC)
    for d, r in zip(docs, fetched, strict=True):
        assert assess_quality(d, r, fetched_at=fetched_at).source_type in set(SourceType)
    # snippets are never evidence: every passage comes from fetched page text
    for c in selection.candidates:
        assert c.passage == docs[c.source_position].text[c.char_start:c.char_end]
        assert c.passage not in {h.snippet for h in response.hits}


async def test_hit_urls_still_blocked_by_production_fetcher_defaults() -> None:
    """A search hit whose name resolves to loopback is still refused at connect time by the
    production policy: search validation is a pre-filter, not a replacement."""
    async with LocalServer({"/": page("article_full")}) as server:
        settings = settings_for(server.port)
        async with SafeFetcher(settings) as fetcher:
            result = await fetcher.fetch(server.url("127.0.0.1", "/"))
    assert isinstance(result, FetchFailure)
    assert result.reason is FetchFailureReason.BLOCKED_ADDRESS
    assert server.requests == []


async def test_multi_query_merge_feeds_unique_ordered_candidates() -> None:
    async with LocalServer() as searx:
        bodies = iter([
            json.dumps({"results": [{"url": "https://a.example/1"},
                                    {"url": "https://b.example/2"}]}).encode(),
            json.dumps({"results": [{"url": "https://b.example/2"},
                                    {"url": "https://c.example/3"}]}).encode(),
        ])
        searx._handler = lambda _req: Reply(headers=[("Content-Type", "application/json")],
                                            body=next(bodies))
        ss = SearchSettings(provider="searxng", searxng_url=searx.url(),
                            min_interval_seconds=0.0)
        async with SearchService(SearxngProvider(ss, user_agent="t"), ss,
                                 allowed_ports=[80, 443]) as service:
            first = await service.search("solar efficiency")
            second = await service.search("photovoltaic record")
    merged = merge_responses([first, second], max_results=10)
    assert [(h.rank, h.url) for h in merged] == [
        (1, "https://a.example/1"), (2, "https://b.example/2"), (3, "https://c.example/3")]
