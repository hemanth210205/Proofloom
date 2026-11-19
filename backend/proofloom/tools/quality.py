"""Query-independent source quality SIGNALS (Phase 3 Stage 3d). No aggregate score.

* ``source_type`` describes what KIND of site a host is (government, academic, documentation,
  news, blog, forum, article, other), using only the existing ``SourceType`` enum. It is a
  heuristic label, not a trust rating: ``docs.evil.com`` is "documentation" by design.
* ``signals`` are facts about the fetched and extracted document (https, publication date and age,
  sizes, extraction ratio, language, truncation, matched rule). They are identical for every task
  and query, and contain nothing task-relative (duplication is a per-task outcome, see
  tools/evidence.py).
* There is deliberately NO combined score and NO threshold: no evaluation data exists that would
  justify any weighting. Quality (sources.source_quality_metadata) is kept separate from relevance
  (task_sources.relevance_raw, evidence.ranking_score / relevance_score).

Host matching is label-aware: a domain rule matches the domain itself or a true subdomain
(``www.reddit.com`` yes, ``notreddit.com`` no); suffix rules look at whole trailing labels
(``www.cdc.gov`` yes, ``gov.evil.com`` no). IP-literal hosts never match a named rule.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from proofloom.database.models.enums import SourceType
from proofloom.tools.extract import ExtractedDocument
from proofloom.tools.fetcher import FetchResult
from proofloom.tools.urls import host_of

QUALITY_VERSION = "quality-v1"

# (ncbi.nlm.nih.gov / pubmed are *.gov, so the government rule, checked first, applies to them.)
ACADEMIC_DOMAINS = (
    "arxiv.org", "doi.org", "scholar.archive.org", "nature.com",
    "science.org", "sciencedirect.com", "springer.com", "dl.acm.org", "ieeexplore.ieee.org",
    "jstor.org", "semanticscholar.org",
)
DOCUMENTATION_DOMAINS = (
    "readthedocs.io", "readthedocs.org", "docs.python.org", "developer.mozilla.org",
    "learn.microsoft.com",
)
NEWS_DOMAINS = (
    "reuters.com", "apnews.com", "bbc.co.uk", "bbc.com", "nytimes.com", "theguardian.com",
    "washingtonpost.com", "npr.org", "aljazeera.com",
)
BLOG_DOMAINS = (
    "medium.com", "substack.com", "wordpress.com", "blogspot.com", "ghost.io", "dev.to",
    "hashnode.dev",
)
FORUM_DOMAINS = (
    "reddit.com", "stackoverflow.com", "stackexchange.com", "news.ycombinator.com", "quora.com",
    "discourse.org",
)


@dataclass(frozen=True, slots=True)
class QualityAssessment:
    source_type: SourceType
    signals: dict[str, Any]

    def as_metadata(self) -> dict[str, Any]:
        """JSON-serialisable value for ``sources.source_quality_metadata``."""
        return {"version": QUALITY_VERSION, "source_type": self.source_type.value,
                "signals": dict(self.signals)}


def _under(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def classify_source(host: str, *, has_publication_date: bool) -> tuple[SourceType, str]:
    """(SourceType, matched_rule) for a lower-case host; rules checked top to bottom."""
    host = host.lower().rstrip(".")
    labels = host.split(".") if host and not _is_ip(host) else []
    last = labels[-1] if labels else ""
    second = labels[-2] if len(labels) >= 2 else ""
    country = len(last) == 2 and last.isalpha()
    if labels:
        if last in ("gov", "mil") or (second in ("gov", "mil") and country):
            return SourceType.GOVERNMENT, "government_suffix"
        if last == "edu" or (second == "ac" and country):
            return SourceType.ACADEMIC, "academic_suffix"
        if _under(host, ACADEMIC_DOMAINS):
            return SourceType.ACADEMIC, "academic_domain"
        if len(labels) >= 3 and labels[0] in ("docs", "developer"):
            return SourceType.DOCUMENTATION, "documentation_label"
        if _under(host, DOCUMENTATION_DOMAINS):
            return SourceType.DOCUMENTATION, "documentation_domain"
        if _under(host, NEWS_DOMAINS):
            return SourceType.NEWS, "news_domain"
        if _under(host, BLOG_DOMAINS):
            return SourceType.BLOG, "blog_domain"
        if _under(host, FORUM_DOMAINS):
            return SourceType.FORUM, "forum_domain"
    if has_publication_date:
        return SourceType.ARTICLE, "dated_page"
    return SourceType.OTHER, "fallback"


def assess_quality(doc: ExtractedDocument, result: FetchResult, *,
                   fetched_at: datetime) -> QualityAssessment:
    """Signals for one fetched + extracted source. ``fetched_at`` is the fetch time (UTC)."""
    host = host_of(result.final_url)
    published = doc.published
    source_type, rule = classify_source(host, has_publication_date=published is not None)
    input_bytes = len(result.body)
    signals: dict[str, Any] = {
        "host": host,
        "https": result.final_url.lower().startswith("https://"),
        "has_publication_date": published is not None,
        "publication_date": published.isoformat() if published else None,
        # Negative when the page claims a future date; reported as-is, not corrected.
        "age_days": (fetched_at.date() - published).days if published else None,
        "text_chars": len(doc.text),
        "block_count": len(doc.blocks),
        "heading_count": sum(1 for b in doc.blocks if b.kind == "heading"),
        "extraction_ratio": round(len(doc.text) / input_bytes, 4) if input_bytes else None,
        "language": doc.language,
        "title_present": bool(doc.title),
        "extraction_truncated": bool(doc.diagnostics.get("truncated", False)),
        "body_truncated": result.truncated,
        "redirect_count": len(result.redirects),
        "matched_rule": rule,
    }
    return QualityAssessment(source_type, signals)
