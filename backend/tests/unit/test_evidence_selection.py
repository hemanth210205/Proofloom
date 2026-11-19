"""Evidence selection for one task: duplicates, caps, overlap, passage dedup, scores, links."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from proofloom.core.config import EvidenceSettings
from proofloom.database.models.enums import TaskSourceStatus
from proofloom.tools.evidence import (
    DUPLICATE_CONTENT,
    EvidenceSelection,
    passage_hash,
    select_evidence,
)
from proofloom.tools.ranking import RANKING_METHOD
from proofloom.tools.text import Block, BlockKind, build_document, content_hash


@dataclass(frozen=True)
class Src:
    text: str
    blocks: tuple[Block, ...]
    content_hash: str
    diagnostics: dict[str, Any] = field(default_factory=lambda: {"extractor": "test-x"})


def src(*paras: str | tuple[BlockKind, int, str]) -> Src:
    raw = [p if isinstance(p, tuple) else ("paragraph", 0, p) for p in paras]
    text, blocks, _ = build_document(raw, max_chars=10**6)
    return Src(text, blocks, content_hash(text))


def settings(**kw: Any) -> EvidenceSettings:
    base: dict[str, Any] = {"chunk_chars": 200, "chunk_overlap": 0,
                            "max_passages_per_source": 3, "max_evidence_per_task": 10}
    return EvidenceSettings(**(base | kw))


def run(sources: list[Src], question: str = "solar panel efficiency", **kw: Any,
        ) -> EvidenceSelection:
    return select_evidence(sources, question=question, settings=settings(**kw))


def para(topic: str, n: int, filler: str = "") -> str:
    """A distinct ~150-char paragraph (one chunk at chunk_chars=200)."""
    return (f"Paragraph {n} on {topic}: measured results {filler}vary by site, season and "
            f"installation angle according to the published field reports number {n}.")


A = src(para("solar panel efficiency", 1), para("wind", 2), para("solar output", 3))
B = src(para("solar efficiency records", 4), para("grid storage", 5))
C = src(para("hydro dams", 6), para("geothermal", 7))


def check_links(sources: list[Src], sel: EvidenceSelection) -> None:
    for c in sel.candidates:
        s = sources[c.source_position]
        assert c.passage == s.text[c.char_start:c.char_end]              # verbatim slice
        assert c.passage_hash == passage_hash(c.passage)
        m = c.extraction_metadata
        assert (m["char_start"], m["char_end"], m["chunk_index"]) == (
            c.char_start, c.char_end, c.chunk_index)
        assert m["chunk_id"] == c.chunk_id == f"{s.content_hash[:16]}:{c.chunk_index}"
        assert m["chunker"] == sel.chunker and m["extractor"] == "test-x"
        assert m["heading_path"] == list(c.heading_path)
        assert m["matched_terms"] == list(c.matched_terms) and c.matched_terms


# ---------------------------------------------------------------- task-level duplicates

def test_duplicate_source_in_task() -> None:
    twin = Src(A.text, A.blocks, A.content_hash, {"extractor": "other"})
    sources = [A, B, twin, C]
    sel = run(sources)
    dup = sel.outcomes[2]
    assert dup.status is TaskSourceStatus.DUPLICATE and dup.reason == DUPLICATE_CONTENT
    assert dup.duplicate_of == 0 and dup.evidence_count == 0 and dup.relevance_raw is None
    assert dup.chunk_count == 0
    assert all(c.source_position != 2 for c in sel.candidates)
    assert [o.status for o in sel.outcomes] == [TaskSourceStatus.FETCHED, TaskSourceStatus.FETCHED,
                                                TaskSourceStatus.DUPLICATE,
                                                TaskSourceStatus.FETCHED]
    # excluded from the corpus: scores identical to a task without the twin
    without = run([A, B, C])
    assert [(c.passage, c.ranking_score) for c in sel.candidates] == [
        (c.passage, c.ranking_score) for c in without.candidates]


def test_duplication_is_task_relative() -> None:
    twin = Src(A.text, A.blocks, A.content_hash)
    alone = run([twin, B])                                    # no earlier twin in this task
    assert alone.outcomes[0].status is TaskSourceStatus.FETCHED and alone.outcomes[0].reason is None
    assert alone.outcomes[0].evidence_count > 0
    triple = run([A, twin, twin])
    assert [o.duplicate_of for o in triple.outcomes] == [None, 0, 0]


# ---------------------------------------------------------------- caps

def test_per_source_and_per_task_caps() -> None:
    many = [src(*(para(f"solar panel efficiency case {s}", s * 10 + i) for i in range(6)))
            for s in range(4)]
    sel = run(many, max_passages_per_source=2, max_evidence_per_task=5)
    assert len(sel.candidates) == 5
    per = [sum(1 for c in sel.candidates if c.source_position == p) for p in range(4)]
    assert max(per) <= 2 and per == [o.evidence_count for o in sel.outcomes]
    assert [c.rank for c in sel.candidates] == [1, 2, 3, 4, 5]
    one = run(many, max_passages_per_source=1, max_evidence_per_task=50)
    assert len(one.candidates) == 4


# ---------------------------------------------------------------- overlap and passage dedup

def test_no_overlapping_passages_from_one_source() -> None:
    long = " ".join(f"Sentence {i} reports solar panel efficiency gains." for i in range(40))
    s = src(long)
    sel = run([s], chunk_overlap=150, max_passages_per_source=10)
    spans = [(c.char_start, c.char_end) for c in sel.candidates]
    assert len(spans) >= 2
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            assert a[1] <= b[0] or b[1] <= a[0]
    # the chunker did produce overlapping chunks, so the rule was exercised
    from proofloom.tools.chunking import chunk_document
    cs = chunk_document(s, chunk_chars=200, chunk_overlap=150).chunks
    assert any(b.start < a.end for a, b in zip(cs, cs[1:], strict=False))
    assert len(sel.candidates) < len(cs)


def test_cross_source_duplicate_passage_selected_once() -> None:
    shared = "Shared syndicated paragraph: solar panel efficiency hit 26 percent in 2026 tests."
    x = src(para("wind", 1), shared, para("solar panel", 2))
    y = src(para("hydro", 3), shared, para("solar efficiency", 4))
    sel = run([x, y])
    assert [c.passage for c in sel.candidates].count(shared) == 1
    assert len({c.passage_hash for c in sel.candidates}) == len(sel.candidates)


def test_repeated_boilerplate_does_not_flood() -> None:
    promo = "Subscribe for solar panel efficiency news and solar deals every week."
    s = src(promo, para("wind", 1), promo, para("hydro", 2), promo, para("solar panel", 3),
            promo)
    sel = run([s], max_passages_per_source=10)
    assert [c.passage for c in sel.candidates].count(promo) == 1


def test_consecutive_repeats_keep_their_offsets() -> None:
    promo = "Solar panel efficiency newsletter: subscribe now to get weekly solar efficiency news."
    s = src(promo + " " + promo[:60], promo + " " + promo[:60], promo + " " + promo[:60],
            para("wind", 1))
    sel = run([s])
    (c,) = [c for c in sel.candidates if c.passage.startswith("Solar panel")]
    m = c.extraction_metadata
    assert m["repeat_count"] == 2 and len(m["repeat_spans"]) == 2
    for start, end in m["repeat_spans"]:
        assert s.text[start:end] == c.passage and start > c.char_start


# ---------------------------------------------------------------- scores

def test_raw_and_relative_scores_are_separate() -> None:
    sel = run([A, B, C])
    assert sel.candidates and sel.best_raw is not None
    assert sel.candidates[0].relevance_score == 1.0
    assert sel.candidates[0].ranking_score == sel.best_raw
    for c in sel.candidates:
        assert 0.0 < c.relevance_score <= 1.0
        assert c.relevance_score == pytest.approx(c.ranking_score / sel.best_raw)
        assert c.ranking_method == RANKING_METHOD == sel.ranking_method == "bm25-v1"
    raws = [c.ranking_score for c in sel.candidates]
    assert raws == sorted(raws, reverse=True)
    assert sel.candidates[0].ranking_score != sel.candidates[0].relevance_score


def test_min_relative_score() -> None:
    off = run([A, B, C])
    on = run([A, B, C], min_relative_score=0.9)
    assert 1 <= len(on.candidates) < len(off.candidates)
    assert all(c.relevance_score >= 0.9 for c in on.candidates)


def test_per_source_relevance_raw_and_counts() -> None:
    sources = [A, B, C]
    sel = run(sources)
    for o in sel.outcomes:
        mine = [c for c in sel.candidates if c.source_position == o.position]
        assert o.evidence_count == len(mine)
        if mine:
            assert o.relevance_raw == max(c.ranking_score for c in mine)
    assert sel.outcomes[2].relevance_raw is None and sel.outcomes[2].evidence_count == 0
    assert sel.outcomes[2].status is TaskSourceStatus.FETCHED       # no match is not duplicate
    assert all(o.chunk_count > 0 and not o.chunks_truncated for o in sel.outcomes)
    check_links(sources, sel)


def test_nothing_matches() -> None:
    sel = run([A, B], question="volcanic eruptions")
    assert sel.candidates == () and sel.best_raw is None
    assert all(o.relevance_raw is None and o.evidence_count == 0 for o in sel.outcomes)
    assert run([], question="solar").outcomes == ()


def test_search_query_terms_used() -> None:
    sel = select_evidence([A, B, C], question="dams", search_query="geothermal",
                          settings=settings())
    assert sel.query_terms == ("dams", "geothermal")
    assert {c.source_position for c in sel.candidates} == {2}


def test_heading_terms_retrieve_section_chunks() -> None:
    s = src(("heading", 2, "Photovoltaic efficiency"), para("measurements", 1),
            para("more measurements", 2), ("heading", 2, "Other"), para("misc", 3))
    sel = run([s], question="photovoltaic")
    assert {c.heading_path for c in sel.candidates} == {("Photovoltaic efficiency",)}
    assert len(sel.candidates) == 2


# ---------------------------------------------------------------- determinism

def test_deterministic_and_tie_break_by_position() -> None:
    p = src("Solar alpha measurements were stable across the test sites.")
    q = src("Solar bravo measurements were stable across the test sites.")
    first = run([p, q], question="solar")
    assert first == run([p, q], question="solar")
    assert first.candidates[0].ranking_score == first.candidates[1].ranking_score
    assert [c.source_position for c in first.candidates] == [0, 1]
    swapped = run([q, p], question="solar")
    assert swapped.candidates[0].passage == q.text                     # position decides ties
