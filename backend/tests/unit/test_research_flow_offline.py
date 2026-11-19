"""Offline end-to-end: real SafeFetcher path → extract → chunk → BM25 → select_evidence → quality.

Network seam: ONLY Stage 2's test-only constructor injection via tests/unit/netfixtures.py
(``FakeResolver`` maps the test hostnames to 127.0.0.1; ``allow_loopback`` is the production
``is_public_address`` plus exactly 127.0.0.1). Every request still goes through the real
SafeNetworkBackend (resolve → validate → dial vetted IP literal → peer check), GatedStream, the
scheduler, BoundedDecoder and redirect revalidation. No production code or setting is changed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from proofloom.core.config import EvidenceSettings
from proofloom.database.models.enums import SourceType, TaskSourceStatus
from proofloom.tools.evidence import select_evidence
from proofloom.tools.extract import ExtractedDocument, extract_async
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult, SafeFetcher
from proofloom.tools.net_guard import is_public_address, system_resolver
from proofloom.tools.quality import assess_quality
from tests.unit.netfixtures import (
    FakeResolver,
    LocalServer,
    Reply,
    make_fetcher,
    settings_for,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "html"
HTML = [("Content-Type", "text/html; charset=utf-8")]
QUESTION = "How did solar panel efficiency change in 2026?"


def page(name: str) -> Reply:
    return Reply(headers=HTML, body=(FIXTURES / f"{name}.html").read_bytes())


async def run_flow() -> tuple[list[FetchResult], list[ExtractedDocument], object, LocalServer,
                              FakeResolver]:
    routes = {"/solar": page("article_full"), "/cache": page("docs_page"),
              "/mirror": page("article_full")}                      # byte-identical duplicate
    async with LocalServer(routes) as server:
        resolver = FakeResolver({"site-a.test": ["127.0.0.1"], "site-b.test": ["127.0.0.1"],
                                 "site-c.test": ["127.0.0.1"]})
        settings = settings_for(server.port)
        urls = [server.url("site-a.test", "/solar"), server.url("site-b.test", "/cache"),
                server.url("site-c.test", "/mirror")]
        async with make_fetcher(settings, resolver=resolver) as fetcher:
            results = [await fetcher.fetch(u) for u in urls]
    fetched: list[FetchResult] = []
    for r in results:
        assert isinstance(r, FetchResult), r
        fetched.append(r)
    docs: list[ExtractedDocument] = []
    for r in fetched:
        d = await extract_async(r, max_chars=settings.max_text_chars)
        assert isinstance(d, ExtractedDocument), d
        docs.append(d)
    selection = select_evidence(docs, question=QUESTION, search_query="solar panel efficiency",
                                settings=EvidenceSettings())
    return fetched, docs, selection, server, resolver


async def test_offline_research_flow() -> None:
    fetched, docs, selection, server, resolver = await run_flow()
    # every request went through the injected resolver and reached the local server
    assert sorted(set(resolver.calls)) == ["site-a.test", "site-b.test", "site-c.test"]
    assert server.targets() == [b"/solar", b"/cache", b"/mirror"]
    assert [r.final_url for r in fetched] == [r.url for r in fetched]

    sel = selection
    assert [o.status for o in sel.outcomes] == [TaskSourceStatus.FETCHED,
                                                TaskSourceStatus.FETCHED,
                                                TaskSourceStatus.DUPLICATE]
    assert sel.outcomes[2].duplicate_of == 0 and sel.outcomes[2].reason == "duplicate_content"
    assert sel.candidates and all(c.source_position in (0, 1) for c in sel.candidates)
    assert sel.candidates[0].source_position == 0                     # the solar article wins
    assert sel.candidates[0].relevance_score == 1.0
    for c in sel.candidates:
        assert c.passage == docs[c.source_position].text[c.char_start:c.char_end]
        json.dumps(c.extraction_metadata)                              # persistable as JSONB
    assert [o.evidence_count for o in sel.outcomes] == [
        sum(1 for c in sel.candidates if c.source_position == p) for p in range(3)]

    # quality signals: query-independent, existing enum only, JSON-serialisable
    fetched_at = datetime(2026, 11, 5, tzinfo=UTC)
    qualities = [assess_quality(d, r, fetched_at=fetched_at) for d, r in zip(docs, fetched,
                                                                             strict=True)]
    assert qualities[0].source_type is SourceType.ARTICLE              # dated, unlisted host
    assert all(q.source_type in set(SourceType) for q in qualities)
    for q in qualities:
        json.dumps(q.as_metadata())
    assert qualities[0].signals["https"] is False                       # local test server


async def test_offline_flow_is_deterministic() -> None:
    first = (await run_flow())[2]
    second = (await run_flow())[2]
    assert first == second


async def test_production_defaults_unchanged_and_block_loopback() -> None:
    async with LocalServer({"/": page("article_full")}) as server:
        settings = settings_for(server.port)
        async with SafeFetcher(settings) as fetcher:
            assert fetcher.transport.backend.policy is is_public_address
            assert fetcher.transport.backend.resolver is system_resolver
            result = await fetcher.fetch(server.url("127.0.0.1", "/"))
        assert isinstance(result, FetchFailure)
        assert result.reason is FetchFailureReason.BLOCKED_ADDRESS
        assert server.connections == [] and server.requests == []      # never connected
