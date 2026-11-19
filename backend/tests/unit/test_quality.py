"""Source quality: SourceType mapping (existing enum only), factual signals, no score."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from proofloom.database.models.enums import SourceType
from proofloom.tools.extract import ExtractedDocument, extract
from proofloom.tools.fetcher import FetchResult
from proofloom.tools.quality import QUALITY_VERSION, assess_quality, classify_source

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "html"
FETCHED_AT = datetime(2026, 11, 5, 12, 0, tzinfo=UTC)


@pytest.mark.parametrize(("host", "expected", "rule"), [
    ("www.cdc.gov", SourceType.GOVERNMENT, "government_suffix"),
    ("army.mil", SourceType.GOVERNMENT, "government_suffix"),
    ("gov.uk", SourceType.GOVERNMENT, "government_suffix"),
    ("www.data.gov.in", SourceType.GOVERNMENT, "government_suffix"),
    ("pubmed.ncbi.nlm.nih.gov", SourceType.GOVERNMENT, "government_suffix"),
    ("mit.edu", SourceType.ACADEMIC, "academic_suffix"),
    ("www.ox.ac.uk", SourceType.ACADEMIC, "academic_suffix"),
    ("u-tokyo.ac.jp", SourceType.ACADEMIC, "academic_suffix"),
    ("arxiv.org", SourceType.ACADEMIC, "academic_domain"),
    ("link.springer.com", SourceType.ACADEMIC, "academic_domain"),
    ("dl.acm.org", SourceType.ACADEMIC, "academic_domain"),
    ("docs.python.org", SourceType.DOCUMENTATION, "documentation_label"),
    ("developer.android.com", SourceType.DOCUMENTATION, "documentation_label"),
    ("docs.evil.com", SourceType.DOCUMENTATION, "documentation_label"),   # kind, not trust
    ("requests.readthedocs.io", SourceType.DOCUMENTATION, "documentation_domain"),
    ("learn.microsoft.com", SourceType.DOCUMENTATION, "documentation_domain"),
    ("www.reuters.com", SourceType.NEWS, "news_domain"),
    ("bbc.co.uk", SourceType.NEWS, "news_domain"),
    ("someone.substack.com", SourceType.BLOG, "blog_domain"),
    ("dev.to", SourceType.BLOG, "blog_domain"),
    ("www.reddit.com", SourceType.FORUM, "forum_domain"),
    ("news.ycombinator.com", SourceType.FORUM, "forum_domain"),
    ("example.com", SourceType.OTHER, "fallback"),
])
def test_mapping_table(host: str, expected: SourceType, rule: str) -> None:
    assert classify_source(host, has_publication_date=False) == (expected, rule)


@pytest.mark.parametrize("host", [
    "gov.evil.com", "notreddit.com", "evilarxiv.org", "reddit.com.evil.net", "edu.example.com",
    "ac.example.com", "mygov.com", "docs.com", "fakebbc.co.uk", "127.0.0.1", "::1", "",
])
def test_look_alikes_do_not_match_named_rules(host: str) -> None:
    kind, rule = classify_source(host, has_publication_date=False)
    assert rule == "fallback" and kind is SourceType.OTHER, host


def test_dated_fallback_is_article() -> None:
    assert classify_source("example.com", has_publication_date=True) == (
        SourceType.ARTICLE, "dated_page")
    assert classify_source("www.cdc.gov", has_publication_date=True)[0] is SourceType.GOVERNMENT


def test_every_result_is_an_existing_enum_member() -> None:
    hosts = ["a.gov", "b.edu", "arxiv.org", "docs.x.io", "reuters.com", "medium.com",
             "reddit.com", "x.com", "1.2.3.4"]
    members = set(SourceType)
    for host in hosts:
        for dated in (True, False):
            kind, _ = classify_source(host, has_publication_date=dated)
            assert kind in members
    assert {m.value for m in SourceType} == {"article", "news", "academic", "government",
                                             "documentation", "blog", "forum", "other"}


def doc_and_result(name: str, url: str = "https://news.example.test/solar",
                   ) -> tuple[ExtractedDocument, FetchResult]:
    body = (FIXTURES / f"{name}.html").read_bytes()
    result = FetchResult(url=url, final_url=url, status=200, content_type="text/html",
                         charset="utf-8", body=body, redirects=("http://news.example.test/s",))
    doc = extract(result, max_chars=100_000)
    assert isinstance(doc, ExtractedDocument)
    return doc, result


def test_signals_are_facts_only() -> None:
    doc, result = doc_and_result("article_full")
    q = assess_quality(doc, result, fetched_at=FETCHED_AT)
    s = q.signals
    assert q.source_type is SourceType.ARTICLE and s["matched_rule"] == "dated_page"
    assert s["host"] == "news.example.test" and s["https"] is True
    assert s["has_publication_date"] and s["publication_date"] == "2026-10-14"
    assert s["age_days"] == (date(2026, 11, 5) - date(2026, 10, 14)).days == 22
    assert s["text_chars"] == len(doc.text) and s["block_count"] == len(doc.blocks)
    assert s["heading_count"] == 4 and s["language"] == "en" and s["title_present"]
    assert s["extraction_ratio"] == round(len(doc.text) / len(result.body), 4)
    assert s["extraction_truncated"] is False and s["body_truncated"] is False
    assert s["redirect_count"] == 1


def test_no_score_and_no_task_relative_fields() -> None:
    doc, result = doc_and_result("article_full")
    meta = assess_quality(doc, result, fetched_at=FETCHED_AT).as_metadata()
    assert meta["version"] == QUALITY_VERSION and meta["source_type"] == "article"
    flat = json.dumps(meta)                                     # JSON-serialisable
    for forbidden in ("score", "duplicate", "relevance", "rank", "trust", "weight"):
        assert forbidden not in flat, forbidden


def test_undated_http_page() -> None:
    doc, result = doc_and_result("docs_page", url="http://docs.example.test/cache")
    q = assess_quality(doc, result, fetched_at=FETCHED_AT)
    assert q.signals["https"] is False and q.source_type is SourceType.DOCUMENTATION
    if not q.signals["has_publication_date"]:
        assert q.signals["age_days"] is None and q.signals["publication_date"] is None


def test_quality_independent_of_query_and_task() -> None:
    # assess_quality takes no query or task; the same source always yields the same metadata.
    doc, result = doc_and_result("article_full")
    a = assess_quality(doc, result, fetched_at=FETCHED_AT).as_metadata()
    b = assess_quality(doc, result, fetched_at=FETCHED_AT).as_metadata()
    assert a == b
    import inspect
    params = set(inspect.signature(assess_quality).parameters)
    assert params == {"doc", "result", "fetched_at"}


def test_ranking_and_selection_never_read_quality_signals() -> None:
    tools = Path(__file__).resolve().parents[2] / "proofloom" / "tools"
    for name in ("ranking.py", "evidence.py", "chunking.py"):
        text = (tools / name).read_text(encoding="utf-8")
        assert "quality" not in text.lower(), name
