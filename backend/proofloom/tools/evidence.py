"""Evidence selection for ONE research task (Phase 3 Stage 3c). Pure: no I/O, no database.

Input: the task's accepted extracted sources, in the task's order (``position`` = index in that
sequence), plus the question/search query and ``EvidenceSettings``.

1. **Task-level duplicates.** Sources are grouped by ``content_hash`` in order; the first keeps
   ``status=fetched``, each later twin becomes ``status=duplicate, reason="duplicate_content"`` with
   ``duplicate_of`` = the kept position. Duplicates are excluded from the BM25 corpus (no chunks, no
   effect on df/avgdl) and produce no evidence. Duplication is a property of the task's source set,
   never of the global ``Source`` row.
2. **Chunk + index** every kept source (tools/chunking.py, tools/ranking.py).
3. **Rank** with BM25; candidates are chunks with raw score > 0, in (-raw, position, chunk index)
   order.
4. **Select greedily** in that order:
   * at most ``max_passages_per_source`` per source;
   * no character-range overlap with a passage already selected from the same source;
   * no passage whose ``passage_hash`` (sha256 of the exact passage) was already selected in this
     task (cross-source or repeated boilerplate);
   * stop at ``max_evidence_per_task``;
   * ``min_relative_score`` (unvalidated, off by default) drops candidates with raw/best below it.

Scores: ``ranking_score`` is the raw BM25 score (unbounded, not a probability); ``relevance_score``
= raw / best raw in this task, in [0, 1] (a within-task rank, not a probability). They are kept
separate. Stage 5 maps a candidate's ``source_position`` to the task's ``task_sources`` row; the
DB's composite foreign keys then enforce task/job ownership.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from proofloom.core.config import EvidenceSettings
from proofloom.database.models.enums import TaskSourceStatus
from proofloom.tools.chunking import Chunk, ChunkableDocument, chunk_document, chunker_name
from proofloom.tools.ranking import RANKING_METHOD, BM25Index, index_tokens, query_terms

DUPLICATE_CONTENT = "duplicate_content"


class SourceDocument(ChunkableDocument, Protocol):
    @property
    def diagnostics(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class EvidenceCandidate:
    rank: int                         # 1-based order of selection within the task
    source_position: int              # index into the task's source sequence
    chunk_index: int
    chunk_id: str
    passage: str                      # == source.text[char_start:char_end]
    passage_hash: str
    char_start: int
    char_end: int
    heading_path: tuple[str, ...]
    ranking_score: float              # raw BM25
    relevance_score: float            # raw / best raw in task, [0, 1]
    ranking_method: str
    matched_terms: tuple[str, ...]
    extraction_metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TaskSourceOutcome:
    position: int
    status: TaskSourceStatus          # FETCHED or DUPLICATE
    reason: str | None                # None or "duplicate_content"
    duplicate_of: int | None
    relevance_raw: float | None       # best raw score among the source's chunks (None: no match)
    evidence_count: int
    chunk_count: int
    chunks_truncated: bool


@dataclass(frozen=True, slots=True)
class EvidenceSelection:
    candidates: tuple[EvidenceCandidate, ...]
    outcomes: tuple[TaskSourceOutcome, ...]
    query_terms: tuple[str, ...]
    best_raw: float | None
    chunker: str
    ranking_method: str


def passage_hash(passage: str) -> str:
    return hashlib.sha256(passage.encode("utf-8")).hexdigest()


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def select_evidence(sources: Sequence[SourceDocument], *, question: str,
                    search_query: str | None = None,
                    settings: EvidenceSettings) -> EvidenceSelection:
    terms = query_terms(question, search_query)
    chunker = chunker_name(settings.chunk_chars, settings.chunk_overlap)

    # 1. task-level duplicate detection (first occurrence wins)
    kept_by_hash: dict[str, int] = {}
    duplicate_of: dict[int, int] = {}
    for pos, src in enumerate(sources):
        first = kept_by_hash.setdefault(src.content_hash, pos)
        if first != pos:
            duplicate_of[pos] = first

    # 2. chunk and index kept sources only
    chunks: dict[int, tuple[Chunk, ...]] = {}
    truncated: dict[int, bool] = {}
    entries: list[tuple[tuple[int, int], list[str]]] = []
    for pos, src in enumerate(sources):
        if pos in duplicate_of:
            continue
        chunked = chunk_document(src, chunk_chars=settings.chunk_chars,
                                 chunk_overlap=settings.chunk_overlap)
        chunks[pos], truncated[pos] = chunked.chunks, chunked.truncated
        entries.extend(((pos, c.index), index_tokens(c)) for c in chunked.chunks)
    index = BM25Index(entries)

    # 3. rank
    hits = index.search(terms)
    best = hits[0].score if hits else None
    relevance_raw: dict[int, float] = {}
    for hit in hits:                                    # ordered: first hit per source is best
        relevance_raw.setdefault(hit.key[0], hit.score)

    # 4. greedy selection
    selected: list[EvidenceCandidate] = []
    per_source: dict[int, list[tuple[int, int]]] = {}
    seen_hashes: set[str] = set()
    for hit in hits:
        if len(selected) >= settings.max_evidence_per_task or best is None:
            break
        relative = hit.score / best
        if settings.min_relative_score is not None and relative < settings.min_relative_score:
            break                                       # hits are sorted: the rest are lower
        pos, chunk_index = hit.key
        chunk = chunks[pos][chunk_index]
        taken = per_source.setdefault(pos, [])
        if len(taken) >= settings.max_passages_per_source:
            continue
        span = (chunk.start, chunk.end)
        if any(_overlaps(span, other) for other in taken):
            continue
        digest = passage_hash(chunk.text)
        if digest in seen_hashes:
            continue
        taken.append(span)
        seen_hashes.add(digest)
        metadata: dict[str, Any] = {
            "chunk_index": chunk.index, "chunk_id": chunk.chunk_id,
            "char_start": chunk.start, "char_end": chunk.end,
            "heading_path": list(chunk.heading_path), "chunker": chunker,
            "matched_terms": list(hit.matched_terms),
            "extractor": sources[pos].diagnostics.get("extractor"),
        }
        if chunk.repeat_count:
            metadata["repeat_count"] = chunk.repeat_count
            metadata["repeat_spans"] = [list(s) for s in chunk.repeat_spans]
        selected.append(EvidenceCandidate(
            rank=len(selected) + 1, source_position=pos, chunk_index=chunk.index,
            chunk_id=chunk.chunk_id, passage=chunk.text, passage_hash=digest,
            char_start=chunk.start, char_end=chunk.end, heading_path=chunk.heading_path,
            ranking_score=hit.score, relevance_score=min(1.0, relative),
            ranking_method=RANKING_METHOD, matched_terms=hit.matched_terms,
            extraction_metadata=metadata))

    outcomes = []
    for pos in range(len(sources)):
        if pos in duplicate_of:
            outcomes.append(TaskSourceOutcome(
                pos, TaskSourceStatus.DUPLICATE, DUPLICATE_CONTENT, duplicate_of[pos],
                None, 0, 0, False))
        else:
            outcomes.append(TaskSourceOutcome(
                pos, TaskSourceStatus.FETCHED, None, None, relevance_raw.get(pos),
                len(per_source.get(pos, ())), len(chunks[pos]), truncated[pos]))
    return EvidenceSelection(tuple(selected), tuple(outcomes), terms, best, chunker,
                             RANKING_METHOD)
