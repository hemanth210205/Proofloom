"""Pure conversions between Stage 2–4 outputs and persisted rows (no I/O).

* ``FETCH_OUTCOMES``: every ``FetchFailureReason`` → ``task_sources`` status (D3). Policy
  decisions are REJECTED, technical failures FAILED. ``http_error`` keeps its status code.
* Block layout (defect fix): ``chunk_document`` needs block kinds/levels/offsets, which
  ``content_text`` alone does not carry. The layout is stored compactly in
  ``sources.fetch_metadata["block_layout"]`` so a cached source re-chunks IDENTICALLY.
* Evidence rows record ``source_content_hash``: offsets are only verifiable against the stored
  text while ``sources.content_hash`` still equals it (a later refetch may replace the text).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from proofloom.database.models.enums import TaskSourceStatus
from proofloom.research.types import EvidenceRow, SourceRow, StoredSource
from proofloom.tools.evidence import EvidenceCandidate
from proofloom.tools.extract import ExtractedDocument, ExtractionFailure
from proofloom.tools.fetcher import FetchFailure, FetchFailureReason, FetchResult
from proofloom.tools.quality import QualityAssessment
from proofloom.tools.text import BLOCK_SEPARATOR, Block, content_hash
from proofloom.tools.urls import canonical_url, host_of

LAYOUT_VERSION = 1
SOURCE_LIMIT = "source_limit"          # fetched beyond max_sources_per_task (D4)
TASK_DEADLINE = "task_deadline"        # cut off by max_task_seconds (D5)

_R, _F = TaskSourceStatus.REJECTED, TaskSourceStatus.FAILED
FETCH_OUTCOMES: dict[FetchFailureReason, TaskSourceStatus] = {
    FetchFailureReason.INVALID_URL: _R,
    FetchFailureReason.UNSUPPORTED_SCHEME: _R,
    FetchFailureReason.CREDENTIALS_IN_URL: _R,
    FetchFailureReason.NONCANONICAL_IP: _R,
    FetchFailureReason.BLOCKED_HOST: _R,
    FetchFailureReason.PORT_NOT_ALLOWED: _R,
    FetchFailureReason.BLOCKED_ADDRESS: _R,
    FetchFailureReason.ROBOTS_DISALLOWED: _R,
    FetchFailureReason.UNSUPPORTED_TYPE: _R,
    FetchFailureReason.TOO_LARGE: _R,
    FetchFailureReason.DNS_FAILURE: _F,
    FetchFailureReason.CONNECT_FAILED: _F,
    FetchFailureReason.TLS_ERROR: _F,
    FetchFailureReason.TIMEOUT: _F,
    FetchFailureReason.TOO_MANY_REDIRECTS: _F,
    FetchFailureReason.ROBOTS_UNAVAILABLE: _F,
    FetchFailureReason.HTTP_ERROR: _F,
    FetchFailureReason.UNSUPPORTED_ENCODING: _F,
    FetchFailureReason.DECODE_ERROR: _F,
    FetchFailureReason.TRANSPORT_ERROR: _F,
}

_KIND_CODES = {"heading": "h", "paragraph": "p", "list_item": "l", "table_row": "t"}
_CODE_KINDS = {v: k for k, v in _KIND_CODES.items()}


def fetch_failure_outcome(failure: FetchFailure) -> tuple[TaskSourceStatus, str]:
    reason = failure.reason
    text = reason.value
    if reason is FetchFailureReason.HTTP_ERROR and failure.http_status is not None:
        text = f"http_{failure.http_status}"
    return FETCH_OUTCOMES[reason], text


def extraction_failure_outcome(failure: ExtractionFailure) -> tuple[TaskSourceStatus, str]:
    return TaskSourceStatus.FAILED, failure.reason


# ---------------------------------------------------------------------- block layout


def encode_layout(blocks: Sequence[Block]) -> dict[str, Any]:
    return {"v": LAYOUT_VERSION,
            "blocks": [[_KIND_CODES[b.kind], b.level, b.start, b.end] for b in blocks]}


def rebuild_document(stored: StoredSource) -> ExtractedDocument | None:
    """An ``ExtractedDocument`` equivalent to the one first stored, or None when the source is
    not cache-eligible (purged text, missing/foreign layout, hash mismatch, bad offsets)."""
    text = stored.content_text
    meta = stored.fetch_metadata or {}
    layout = meta.get("block_layout")
    if not text or not isinstance(layout, dict) or layout.get("v") != LAYOUT_VERSION:
        return None
    if stored.content_hash != content_hash(text):
        return None
    rows = layout.get("blocks")
    if not isinstance(rows, list) or not rows:
        return None
    # build_document's invariant: blocks are contiguous, joined by BLOCK_SEPARATOR, start at 0
    # and end at len(text). Anything else is not the layout of this text.
    blocks: list[Block] = []
    expected_start = 0
    for row in rows:
        if (not isinstance(row, list) or len(row) != 4 or row[0] not in _CODE_KINDS
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in row[1:])):
            return None
        _code, level, start, end = row
        if start != expected_start or not start < end <= len(text) or not 0 <= level <= 6:
            return None
        blocks.append(Block(_CODE_KINDS[row[0]], text[start:end], level, start, end))
        expected_start = end + len(BLOCK_SEPARATOR)
    if blocks[-1].end != len(text):
        return None
    extraction = meta.get("extraction") if isinstance(meta.get("extraction"), dict) else {}
    return ExtractedDocument(
        text=text, blocks=tuple(blocks), content_hash=stored.content_hash, title=stored.title,
        published=stored.publication_date, language=extraction.get("language"),
        canonical_url=None, diagnostics=dict(extraction))


# ---------------------------------------------------------------------- rows


def source_row(*, url: str, url_hash: str, result: FetchResult, doc: ExtractedDocument,
               quality: QualityAssessment, retrieved_at: datetime) -> SourceRow:
    """``url``/``url_hash`` are the search hit's (D1: identity = the REQUESTED url)."""
    extraction = dict(doc.diagnostics)
    if doc.language and "language" not in extraction:
        extraction["language"] = doc.language
    return SourceRow(
        url=url, normalized_url=canonical_url(url), url_hash=url_hash, title=doc.title,
        domain=host_of(result.final_url)[:255], publication_date=doc.published,
        retrieved_at=retrieved_at, content_hash=doc.content_hash,
        source_type=quality.source_type, source_quality_metadata=quality.as_metadata(),
        content_text=doc.text,
        fetch_metadata={
            "final_url": result.final_url, "http_status": result.status,
            "content_type": result.content_type, "charset": result.charset,
            "bytes": len(result.body), "redirect_count": len(result.redirects),
            "elapsed_s": result.elapsed_s, "body_truncated": result.truncated,
            "extraction": extraction, "block_layout": encode_layout(doc.blocks),
        })


def evidence_row(candidate: EvidenceCandidate, *, task_source_url_hash: str,
                 source_content_hash: str) -> EvidenceRow:
    metadata = dict(candidate.extraction_metadata)
    metadata["source_content_hash"] = source_content_hash
    return EvidenceRow(
        task_source_url_hash=task_source_url_hash, passage=candidate.passage,
        passage_hash=candidate.passage_hash, relevance_score=candidate.relevance_score,
        ranking_score=candidate.ranking_score, ranking_method=candidate.ranking_method,
        extraction_metadata=metadata)
