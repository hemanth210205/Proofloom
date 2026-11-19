"""BM25 ranking: tokeniser, exact hand-computed scores, heading weighting, determinism."""

from __future__ import annotations

import math

import pytest

from proofloom.tools.chunking import Chunk, chunk_document
from proofloom.tools.ranking import (
    K1,
    B,
    BM25Index,
    heading_context,
    index_tokens,
    query_terms,
    tokenize,
)
from proofloom.tools.text import build_document, content_hash


def chunk(text: str, path: tuple[str, ...] = (), *, heads: bool = False, index: int = 0) -> Chunk:
    return Chunk(index, 0, len(text), text, path, f"h:{index}", heading_in_text=heads)


# ---------------------------------------------------------------- tokeniser

def test_tokenize_folds_for_matching_only() -> None:
    lig, fw_a, fw_b = chr(0xFB01), chr(0xFF21), chr(0xFF22)
    text = f"The Solar-Panels, 2026 a I x 7 {lig}le {fw_a}{fw_b} Ünïcode STRASSE straße"
    assert tokenize(text) == ["solar", "panels", "2026", "7", "file", "ab",
                              "ünïcode", "strasse", "strasse"]
    assert lig in text                                                  # input untouched


def test_stopwords_and_single_letters_dropped() -> None:
    assert tokenize("What is the role of a grid in it?") == ["role", "grid"]
    assert tokenize("x y z 1 2") == ["1", "2"]


def test_query_terms_deduplicated_and_sorted() -> None:
    assert query_terms("Solar energy and SOLAR panels", None, "energy storage") == (
        "energy", "panels", "solar", "storage")
    assert query_terms(None, "") == ()


# ---------------------------------------------------------------- hand-computed BM25

def hand_index() -> tuple[BM25Index, list[Chunk]]:
    chunks = [
        chunk("solar panels solar", ("Energy",)),                     # + path "Energy"   → dl 4
        chunk("Energy\n\nwind turbines", ("Energy",), heads=True),    # heading in text   → dl 3
        chunk("grid storage", ("Grid", "Storage")),                   # + path tokens     → dl 4
    ]
    return BM25Index(((0, i), index_tokens(c)) for i, c in enumerate(chunks)), chunks


def test_bm25_matches_hand_computed_example() -> None:
    index, _ = hand_index()
    # N = 3, |d| = 4, 3, 4, avgdl = 11/3; df(solar) = 1, df(energy) = 2
    assert index.n == 3 and index.avgdl == pytest.approx(11 / 3)
    assert [index.doc_length((0, i)) for i in range(3)] == [4, 3, 4]
    idf_solar = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))                # 0.98082925...
    idf_energy = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))               # 0.47000362...
    assert index.idf("solar") == pytest.approx(0.9808292530117263, rel=1e-12)
    assert index.idf("energy") == pytest.approx(0.47000362924573563, rel=1e-12)
    assert index.idf("solar") == pytest.approx(idf_solar, rel=1e-15)
    assert index.idf("energy") == pytest.approx(idf_energy, rel=1e-15)

    def term(idf: float, tf: int, dl: int) -> float:
        return idf * tf * (1.2 + 1) / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / (11 / 3)))

    hits = index.search(query_terms("solar energy"))
    assert [h.key for h in hits] == [(0, 0), (0, 1)]                    # d3 has no match
    assert hits[0].score == pytest.approx(term(idf_solar, 2, 4) + term(idf_energy, 1, 4),
                                          rel=1e-12)
    assert hits[0].score == pytest.approx(1.768168522928149, rel=1e-12)
    assert hits[1].score == pytest.approx(term(idf_energy, 1, 3), rel=1e-12)
    assert hits[1].score == pytest.approx(0.5077717780244109, rel=1e-12)
    assert hits[0].matched_terms == ("energy", "solar") and hits[1].matched_terms == ("energy",)
    assert (K1, B) == (1.2, 0.75)


def test_heading_counted_once_in_tf_and_length() -> None:
    _, chunks = hand_index()
    assert index_tokens(chunks[1]) == ["energy", "wind", "turbines"]    # not energy twice
    assert heading_context(chunks[1]) == ()
    assert index_tokens(chunks[0]) == ["solar", "panels", "solar", "energy"]
    assert index_tokens(chunks[2]) == ["grid", "storage", "grid", "storage"]
    # Had the heading been double-counted, d2 would have tf=2, |d|=4, avgdl=4 → 0.64625...
    index, _ = hand_index()
    assert index.search(["energy"])[1].score != pytest.approx(0.6462549902128865, rel=1e-6)


def test_heading_context_from_real_chunker() -> None:
    text, blocks, _ = build_document(
        [("heading", 1, "Energy"), ("heading", 2, "Wind power"),
         ("paragraph", 0, "Turbines convert kinetic energy. " * 12)], max_chars=10_000)
    doc = type("D", (), {"text": text, "blocks": blocks, "content_hash": content_hash(text)})()
    cs = chunk_document(doc, chunk_chars=200, chunk_overlap=0).chunks
    assert cs[0].heading_in_text and cs[0].heading_path == ("Energy", "Wind power")
    assert cs[0].text.startswith("Wind power\n\n")
    assert heading_context(cs[0]) == ("Energy",)
    assert all(not c.heading_in_text and heading_context(c) == c.heading_path for c in cs[1:])
    for c in cs:
        toks = index_tokens(c)
        assert toks.count("wind") == 1 and toks.count("power") == 1     # each heading once


# ---------------------------------------------------------------- behaviour

def test_term_frequency_and_length_normalisation() -> None:
    index = BM25Index([((0,), ["solar", "grid", "wind"]), ((1,), ["solar", "solar", "wind"]),
                       ((2,), ["solar"] + ["filler"] * 20), ((3,), ["other"])])
    scores = {h.key: h.score for h in index.search(["solar"])}
    assert scores[(1,)] > scores[(0,)]                                  # more tf → higher
    assert scores[(0,)] > scores[(2,)]                                  # longer doc → lower
    assert (3,) not in scores                                           # no overlap → no hit


def test_idf_never_negative() -> None:
    index = BM25Index([((i,), ["common"]) for i in range(5)])
    assert index.idf("common") > 0
    assert index.idf("absent") == pytest.approx(math.log(1 + 5.5 / 0.5))
    assert all(h.score > 0 for h in index.search(["common"]))


def test_raw_scores_not_clamped() -> None:
    index, _ = hand_index()
    assert index.search(["solar", "energy"])[0].score > 1.0


def test_deterministic_tie_break_and_query_order() -> None:
    docs = [((1, 0), ["solar", "x1"]), ((0, 3), ["solar", "x2"]), ((0, 1), ["solar", "x3"])]
    index = BM25Index(docs)
    hits = index.search(["solar"])
    assert len({h.score for h in hits}) == 1
    assert [h.key for h in hits] == [(0, 1), (0, 3), (1, 0)]
    index2, _ = hand_index()
    assert index2.search(["energy", "solar"]) == index2.search(["solar", "energy", "solar"])


def test_top_k_empty_and_errors() -> None:
    index, _ = hand_index()
    assert len(index.search(["energy"], top_k=1)) == 1
    assert index.search([]) == [] and index.search(query_terms("the of and")) == []
    assert BM25Index([]).search(["solar"]) == []
    assert BM25Index([((0,), [])]).search(["solar"]) == []
    with pytest.raises(ValueError):
        BM25Index([((0,), ["a"]), ((0,), ["b"])])
