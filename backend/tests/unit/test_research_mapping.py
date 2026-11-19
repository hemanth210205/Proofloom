"""Pure mapping: fetch-failure table, block-layout round trip (identical re-chunking), source and
evidence rows."""

from __future__ import annotations

import dataclasses
import json
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from proofloom.core.config import EvidenceSettings
from proofloom.database.models.enums import SourceType, TaskSourceStatus
from proofloom.research.mapping import (
    FETCH_OUTCOMES,
    encode_layout,
    evidence_row,
    extraction_failure_outcome,
    fetch_failure_outcome,
    rebuild_document,
    source_row,
)
from proofloom.research.types import StoredSource
from proofloom.tools.chunking import chunk_document
from proofloom.tools.evidence import select_evidence
from proofloom.tools.extract import ExtractedDocument, ExtractionFailure, extract
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.quality import assess_quality
from proofloom.tools.urls import url_hash

HTML_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "html"
NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)
URL = "https://www.energy-research.example/solar?utm_source=x"


def fetched(name: str = "article_full", final: str = URL) -> FetchResult:
    return FetchResult(url=URL, final_url=final, status=200, content_type="text/html",
                       charset="utf-8", body=(HTML_DIR / f"{name}.html").read_bytes(),
                       redirects=(), elapsed_s=0.1)


def doc_for(name: str) -> tuple[FetchResult, ExtractedDocument]:
    result = fetched(name)
    doc = extract(result, max_chars=100_000)
    assert isinstance(doc, ExtractedDocument), doc
    return result, doc


def stored_from(row_text: str, chash: str, meta: dict, **kw: object) -> StoredSource:
    base = {"id": uuid.uuid4(), "url_hash": "h", "retrieved_at": NOW, "content_text": row_text,
            "content_hash": chash, "title": "T", "publication_date": None,
            "fetch_metadata": meta}
    base.update(kw)
    return StoredSource(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------- D3 table


def test_every_fetch_failure_reason_is_mapped() -> None:
    assert set(FETCH_OUTCOMES) == set(FetchFailureReason)
    assert set(FETCH_OUTCOMES.values()) == {TaskSourceStatus.REJECTED, TaskSourceStatus.FAILED}


@pytest.mark.parametrize(("reason", "status"), [
    (FetchFailureReason.BLOCKED_ADDRESS, TaskSourceStatus.REJECTED),
    (FetchFailureReason.ROBOTS_DISALLOWED, TaskSourceStatus.REJECTED),
    (FetchFailureReason.TOO_LARGE, TaskSourceStatus.REJECTED),
    (FetchFailureReason.UNSUPPORTED_TYPE, TaskSourceStatus.REJECTED),
    (FetchFailureReason.TIMEOUT, TaskSourceStatus.FAILED),
    (FetchFailureReason.ROBOTS_UNAVAILABLE, TaskSourceStatus.FAILED),
    (FetchFailureReason.DNS_FAILURE, TaskSourceStatus.FAILED),
])
def test_policy_vs_technical(reason: FetchFailureReason, status: TaskSourceStatus) -> None:
    assert fetch_failure_outcome(FetchFailure(URL, reason)) == (status, reason.value)


def test_http_error_keeps_status_code_and_fits_column() -> None:
    assert fetch_failure_outcome(FetchFailure(URL, FetchFailureReason.HTTP_ERROR, 404)) == (
        TaskSourceStatus.FAILED, "http_404")
    assert fetch_failure_outcome(FetchFailure(URL, FetchFailureReason.HTTP_ERROR)) == (
        TaskSourceStatus.FAILED, "http_error")
    assert all(len(r.value) <= 64 for r in FetchFailureReason)


def test_extraction_failure_is_failed() -> None:
    assert extraction_failure_outcome(ExtractionFailure("extraction_empty")) == (
        TaskSourceStatus.FAILED, "extraction_empty")


# ---------------------------------------------------------------- layout round trip


@pytest.mark.parametrize("name", ["article_full", "docs_page", "forum_thread", "unicode_mixed",
                                  "latin1"])
def test_cached_source_rechunks_identically(name: str) -> None:
    result, doc = doc_for(name)
    q = assess_quality(doc, result, fetched_at=NOW)
    row = source_row(url=URL, url_hash=url_hash(URL), result=result, doc=doc, quality=q,
                     retrieved_at=NOW)
    meta = json.loads(json.dumps(row.fetch_metadata))           # through JSONB
    rebuilt = rebuild_document(stored_from(row.content_text, row.content_hash, meta,
                                           title=row.title, publication_date=row.publication_date))
    assert rebuilt is not None
    assert rebuilt.blocks == doc.blocks and rebuilt.text == doc.text
    s = EvidenceSettings()
    first = chunk_document(doc, chunk_chars=s.chunk_chars, chunk_overlap=s.chunk_overlap)
    again = chunk_document(rebuilt, chunk_chars=s.chunk_chars, chunk_overlap=s.chunk_overlap)
    assert first == again
    q_text = "solar panel efficiency 2026"
    assert (select_evidence([doc], question=q_text, settings=s)
            == select_evidence([rebuilt], question=q_text, settings=s))


def _valid() -> tuple[str, str, dict]:
    _, doc = doc_for("docs_page")
    return doc.text, doc.content_hash, {"block_layout": encode_layout(doc.blocks),
                                         "extraction": dict(doc.diagnostics)}


@pytest.mark.parametrize("breakage", [
    "purged", "no_layout", "wrong_version", "hash_mismatch", "empty_rows", "bad_kind",
    "gap", "overlap", "past_end", "short_end", "bool_offset", "bad_level", "not_list",
])
def test_corrupt_or_missing_layout_is_not_cache_eligible(breakage: str) -> None:
    text, chash, meta = _valid()
    meta = json.loads(json.dumps(meta))
    rows = meta["block_layout"]["blocks"]
    kw: dict = {}
    if breakage == "purged":
        text = None  # type: ignore[assignment]
    elif breakage == "no_layout":
        del meta["block_layout"]
    elif breakage == "wrong_version":
        meta["block_layout"]["v"] = 99
    elif breakage == "hash_mismatch":
        kw["content_hash"] = "0" * 64
    elif breakage == "empty_rows":
        meta["block_layout"]["blocks"] = []
    elif breakage == "bad_kind":
        rows[0][0] = "x"
    elif breakage == "gap":
        rows[1][2] += 1
    elif breakage == "overlap":
        rows[1][2] -= 3
    elif breakage == "past_end":
        rows[-1][3] = len(text) + 5
    elif breakage == "short_end":
        rows[-1][3] -= 1
    elif breakage == "bool_offset":
        rows[0][2] = False
    elif breakage == "bad_level":
        rows[0][1] = 9
    elif breakage == "not_list":
        rows[0] = {"k": "p"}
    stored = stored_from(text, chash, meta)
    if kw:
        stored = dataclasses.replace(stored, **kw)
    assert rebuild_document(stored) is None


# ---------------------------------------------------------------- rows


def test_source_row_identity_is_the_requested_url() -> None:
    result, doc = doc_for("article_full")
    result = dataclasses.replace(result, final_url="https://cdn.other.example/a",
                                 redirects=("https://cdn.other.example/a",))
    q = assess_quality(doc, result, fetched_at=NOW)
    row = source_row(url=URL, url_hash=url_hash(URL), result=result, doc=doc, quality=q,
                     retrieved_at=NOW)
    assert (row.url, row.url_hash) == (URL, url_hash(URL))
    assert row.normalized_url == "https://www.energy-research.example/solar"
    assert row.domain == "cdn.other.example"                       # where the text came from
    assert row.fetch_metadata["final_url"] == "https://cdn.other.example/a"
    assert row.fetch_metadata["redirect_count"] == 1
    assert row.source_type in set(SourceType)
    json.dumps(row.fetch_metadata)
    json.dumps(row.source_quality_metadata)
    assert row.content_text == doc.text and len(row.content_text) <= 500_000


def test_evidence_row_keeps_metadata_and_offsets() -> None:
    _, doc = doc_for("article_full")
    sel = select_evidence([doc], question="solar panel efficiency", settings=EvidenceSettings())
    assert sel.candidates
    for cand in sel.candidates:
        row = evidence_row(cand, task_source_url_hash="th", source_content_hash=doc.content_hash)
        meta = row.extraction_metadata
        assert meta["source_content_hash"] == doc.content_hash
        assert doc.text[meta["char_start"]:meta["char_end"]] == row.passage
        for s, e in meta.get("repeat_spans", []):
            assert doc.text[s:e] == row.passage
        assert cand.extraction_metadata.get("source_content_hash") is None   # not mutated
        json.dumps(meta)
        assert 0 <= row.relevance_score <= 1


def test_rebuilt_document_uses_stored_dates() -> None:
    text, chash, meta = _valid()
    d = rebuild_document(stored_from(text, chash, meta, publication_date=date(2026, 3, 1)))
    assert d is not None and d.published == date(2026, 3, 1)
