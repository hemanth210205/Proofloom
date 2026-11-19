"""Chunking: verbatim spans, bounds, sentence boundaries, overlap, heading paths, Unicode, ids."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import pytest

from proofloom.core.config import EvidenceSettings
from proofloom.tools.chunking import (
    MAX_CHUNKS_PER_SOURCE,
    Chunk,
    ChunkedDocument,
    _is_extender,
    chunk_document,
)
from proofloom.tools.extract import ExtractedDocument, extract
from proofloom.tools.fetcher import FetchResult
from proofloom.tools.text import Block, BlockKind, build_document, content_hash

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "html"


@dataclass(frozen=True)
class Doc:
    text: str
    blocks: tuple[Block, ...]
    content_hash: str


def make(raw: list[tuple[BlockKind, int, str]]) -> Doc:
    text, blocks, _ = build_document(raw, max_chars=10**7)
    return Doc(text, blocks, content_hash(text))


def para(text: str) -> tuple[BlockKind, int, str]:
    return ("paragraph", 0, text)


def head(level: int, text: str) -> tuple[BlockKind, int, str]:
    return ("heading", level, text)


def sentences(n: int, prefix: str = "S") -> str:
    return " ".join(f"{prefix}{i} states that panel output rises with irradiance."
                    for i in range(n))


def chunks(doc: Doc, cc: int = 200, ov: int = 50, **kw: int) -> ChunkedDocument:
    return chunk_document(doc, chunk_chars=cc, chunk_overlap=ov, **kw)


def block_of(doc: Doc, pos: int) -> Block:
    return next(b for b in doc.blocks if b.start <= pos < b.end)


def check_invariants(doc: Doc, result: ChunkedDocument, cc: int, ov: int) -> None:
    cs = result.chunks
    for i, c in enumerate(cs):
        assert c.text == doc.text[c.start:c.end]                       # verbatim span
        assert 0 < len(c.text) <= cc
        assert c.index == i and c.chunk_id == f"{doc.content_hash[:16]}:{i}"
        assert c.text == c.text.strip()
    for a, b in zip(cs, cs[1:], strict=False):
        assert b.start > a.start                                       # progress
        assert b.text != a.text                                        # no consecutive repeats
        if b.start < a.end:                                            # overlap...
            assert a.end - b.start <= ov                               # ...bounded
            assert block_of(doc, b.start) is block_of(doc, a.end - 1)  # ...inside one block


# ---------------------------------------------------------------- basics

def test_empty_and_short() -> None:
    assert chunks(make([])).chunks == ()
    doc = make([para("One short paragraph."), para("Another.")])
    (only,) = chunks(doc).chunks
    assert only.text == doc.text and only.start == 0 and only.end == len(doc.text)
    assert only.heading_path == ()


def test_whole_blocks_packed_without_overlap() -> None:
    paras = [para(f"Paragraph {i} " + "word " * 20) for i in range(12)]   # ~117 chars each
    doc = make(paras)
    result = chunks(doc, cc=400, ov=100)
    check_invariants(doc, result, 400, 100)
    for c in result.chunks:
        assert c.start == block_of(doc, c.start).start                 # starts at a block start
        assert c.end == block_of(doc, c.end - 1).end                   # ends at a block end
    for a, b in zip(result.chunks, result.chunks[1:], strict=False):
        assert b.start >= a.end                                        # no cross-block overlap
    covered = "".join(c.text for c in result.chunks).replace("\n\n", "")
    assert covered == doc.text.replace("\n\n", "")                     # nothing lost


def test_invalid_parameters() -> None:
    doc = make([para("x")])
    for cc, ov in ((0, 0), (100, 100), (100, -1)):
        with pytest.raises(ValueError):
            chunk_document(doc, chunk_chars=cc, chunk_overlap=ov)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_chars=100, chunk_overlap=10, max_chunks=0)


# ---------------------------------------------------------------- sentences and hard cuts

def test_long_block_split_at_sentence_boundaries() -> None:
    doc = make([para(sentences(30))])
    result = chunks(doc, cc=300, ov=0)
    check_invariants(doc, result, 300, 0)
    assert len(result.chunks) > 1
    for c in result.chunks:
        assert c.text.endswith(".") and c.text.startswith("S")       # whole sentences
    assert " ".join(c.text for c in result.chunks) == doc.text        # ov=0: exact partition


def test_sentence_longer_than_chunk_cut_at_whitespace() -> None:
    long_sentence = " ".join(f"word{i}" for i in range(200))           # one sentence, no '.'
    doc = make([para(long_sentence)])
    result = chunks(doc, cc=120, ov=0)
    check_invariants(doc, result, 120, 0)
    for c in result.chunks:
        assert not c.text.startswith(" ") and c.text.split()[0].startswith("word")
    assert " ".join(c.text for c in result.chunks) == long_sentence   # never splits a word


def unbroken(n: int) -> str:
    """n characters with no whitespace and no repeating 200-char window."""
    return "".join(str(i % 10) + chr(0x61 + (i // 10) % 26) for i in range(n // 2))


def test_unbroken_text_hard_cut_at_limit() -> None:
    doc = make([para(unbroken(1_000))])
    result = chunks(doc, cc=200, ov=0)
    assert [len(c.text) for c in result.chunks] == [200] * 5
    assert "".join(c.text for c in result.chunks) == doc.text


def test_identical_unbroken_pieces_collapse() -> None:
    result = chunks(make([para("x" * 1_000)]), cc=200, ov=0)
    assert [c.text for c in result.chunks] == ["x" * 200]               # repeats are skipped


# ---------------------------------------------------------------- overlap

def test_overlap_inside_split_block_bounded_and_sentence_aligned() -> None:
    doc = make([para(sentences(40))])
    result = chunks(doc, cc=300, ov=120)
    check_invariants(doc, result, 300, 120)
    overlaps = [a.end - b.start for a, b in zip(result.chunks, result.chunks[1:], strict=False)]
    assert all(0 < o <= 120 for o in overlaps)                          # sentences ~50 chars
    for c in result.chunks[1:]:
        assert c.text.startswith("S")                                   # starts at a sentence


def test_no_overlap_when_disabled_or_sentence_too_big() -> None:
    doc = make([para(sentences(40))])
    for ov in (0, 10):                                                  # 10 < any sentence
        result = chunks(doc, cc=300, ov=ov)
        for a, b in zip(result.chunks, result.chunks[1:], strict=False):
            assert b.start >= a.end


@pytest.mark.parametrize(("cc", "ov"), [(200, 199), (200, 0), (250, 150), (4000, 3999)])
def test_progress_with_extreme_overlap(cc: int, ov: int) -> None:
    doc = make([para(sentences(300)), para(unbroken(5_000))])
    result = chunks(doc, cc=cc, ov=ov, max_chunks=10_000)
    check_invariants(doc, result, cc, ov)
    assert result.chunks[-1].end == len(doc.text) and not result.truncated   # reaches the end


def test_never_overlaps_across_blocks_or_headings() -> None:
    doc = make([head(2, "Alpha"), para(sentences(20, "A")), head(2, "Beta"),
                para(sentences(20, "B")), para(sentences(20, "C"))])
    result = chunks(doc, cc=300, ov=150)
    check_invariants(doc, result, 300, 150)     # overlap only ever inside one block
    overlapping = 0
    for a, b in zip(result.chunks, result.chunks[1:], strict=False):
        if b.start < a.end:
            overlapping += 1
            shared = doc.text[b.start:a.end]
            assert "\n\n" not in shared and shared[0] in "ABC"         # one paragraph's text
        else:
            gap = doc.text[a.end:b.start]
            assert gap in ("", " ", "\n\n")                             # nothing skipped
    assert overlapping > 0


# ---------------------------------------------------------------- headings

def test_heading_paths_follow_levels() -> None:
    doc = make([head(1, "Energy"), para("Intro text."), head(2, "Solar"), para("Solar text."),
                head(3, "Panels"), para("Panel text."), head(2, "Wind"), para("Wind text."),
                head(1, "Appendix"), para("Notes.")])
    result = chunks(doc, cc=300, ov=50)
    paths = {c.text.split("\n\n")[0]: c.heading_path for c in result.chunks}
    assert paths == {
        "Energy": ("Energy",), "Solar": ("Energy", "Solar"),
        "Panels": ("Energy", "Solar", "Panels"), "Wind": ("Energy", "Wind"),
        "Appendix": ("Appendix",),
    }
    for c in result.chunks:
        assert block_of(doc, c.start).kind == "heading"                 # heading starts chunk
        assert c.heading_path[-1] == block_of(doc, c.start).text


def test_heading_paths_only_from_present_headings() -> None:
    # A page whose h1 the extractor dropped: paths contain only what is in the document.
    doc = make([para("Opening paragraph without any heading."), head(3, "Replies"),
                para("First reply."), para("Second reply.")])
    result = chunks(doc, cc=60, ov=0)
    assert result.chunks[0].heading_path == ()
    assert all(c.heading_path in ((), ("Replies",)) for c in result.chunks)
    no_heads = make([para(sentences(20))])
    assert all(c.heading_path == () for c in chunks(no_heads).chunks)


def test_heading_only_chunk_not_emitted_but_kept_in_path() -> None:
    doc = make([head(2, "Empty section"), head(2, "Methods"), para("x" * 150)])
    result = chunks(doc, cc=160, ov=0)
    assert all("Empty section" not in c.text for c in result.chunks)
    assert result.chunks[-1].heading_path == ("Methods",)
    assert all(c.text not in ("Methods", "Empty section") for c in result.chunks)


def test_heading_joins_first_piece_of_long_block() -> None:
    doc = make([head(2, "Results"), para(sentences(20))])
    first = chunks(doc, cc=300, ov=0).chunks[0]
    assert first.text.startswith("Results\n\nS0") and first.heading_path == ("Results",)


# ---------------------------------------------------------------- duplicates and cap

def test_consecutive_identical_chunks_skipped() -> None:
    repeated = "Subscribe to our newsletter for weekly updates on renewable energy." * 2
    doc = make([para(repeated), para(repeated), para(repeated), para("Different ending.")])
    result = chunks(doc, cc=150, ov=0)
    texts = [c.text for c in result.chunks]
    assert texts.count(repeated) == 1
    assert [c.index for c in result.chunks] == list(range(len(result.chunks)))


def test_chunk_cap() -> None:
    doc = make([para(sentences(3_000))])
    result = chunks(doc, cc=200, ov=0)
    assert len(result.chunks) == MAX_CHUNKS_PER_SOURCE and result.truncated
    small = chunks(make([para(sentences(10))]), cc=200, ov=0)
    assert not small.truncated
    capped = chunks(doc, cc=200, ov=0, max_chunks=3)
    assert len(capped.chunks) == 3 and capped.truncated


# ---------------------------------------------------------------- Unicode

def test_cjk_split_on_ideographic_full_stop() -> None:
    sentence = "太陽光発電は日本の電力供給においてますます重要な役割を果たしています。"
    doc = make([para(sentence * 20)])
    result = chunks(doc, cc=120, ov=40)
    check_invariants(doc, result, 120, 40)
    for c in result.chunks:
        assert c.text.endswith("。") and c.text.startswith("太")


def test_unbroken_cjk_hard_cut() -> None:
    doc = make([para("再生可能エネルギー" * 100)])
    result = chunks(doc, cc=100, ov=0)
    assert all(len(c.text) == 100 for c in result.chunks[:-1])
    assert "".join(c.text for c in result.chunks) == doc.text


def test_hard_cut_never_splits_emoji_or_combining_sequences() -> None:
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    for unit in (family, "\U0001f44d\U0001f3fd", "\u2600\ufe0f", "e\u0301\u0302"):
        text = "".join(unit + chr(0x4E00 + i) for i in range(300))     # unbroken, non-repeating
        doc = make([para(text)])
        result = chunks(doc, cc=101, ov=0)
        check_invariants(doc, result, 101, 0)
        assert "".join(c.text for c in result.chunks) == doc.text
        for c in result.chunks[:-1]:
            assert not _is_extender(doc.text[c.end]), ascii(unit)          # no split before mark
            assert doc.text[c.end - 1] != "\u200d", ascii(unit)             # no split after ZWJ


def test_rtl_and_joiners_preserved_exactly() -> None:
    hebrew = "האנרגיה הסולארית מספקת חשמל נקי לבתים ולעסקים. "
    arabic = "الطاقة الشمسية توفر الكهرباء النظيفة للمنازل. "
    persian = "می\u200cخواهم انرژی پاک داشته باشم. "
    doc = make([para((hebrew + arabic + persian) * 10)])
    result = chunks(doc, cc=150, ov=60)
    check_invariants(doc, result, 150, 60)
    joined = "".join(c.text for c in result.chunks)
    assert "\u200c" in joined                                           # ZWNJ untouched
    for c in result.chunks:
        assert c.text == doc.text[c.start:c.end]


# ---------------------------------------------------------------- determinism, settings, fuzz

def test_ids_and_chunker_name_deterministic() -> None:
    doc = make([head(1, "T"), para(sentences(50))])
    a, b = chunks(doc, cc=300, ov=80), chunks(doc, cc=300, ov=80)
    assert a == b
    assert a.chunker == "chunk-v1/300/80"
    assert chunks(doc, cc=400, ov=80).chunker == "chunk-v1/400/80"
    assert all(c.chunk_id.startswith(doc.content_hash[:16] + ":") for c in a.chunks)


def test_default_settings_on_extracted_fixtures() -> None:
    settings = EvidenceSettings()
    for path in sorted(FIXTURES.glob("*.html")):
        r = extract(FetchResult(url="u", final_url="u", status=200, content_type="text/html",
                                charset=None, body=path.read_bytes()), max_chars=100_000)
        if not isinstance(r, ExtractedDocument):
            continue
        result = chunk_document(r, chunk_chars=settings.chunk_chars,
                                chunk_overlap=settings.chunk_overlap)
        doc = Doc(r.text, r.blocks, r.content_hash)
        check_invariants(doc, result, settings.chunk_chars, settings.chunk_overlap)
        present = {b.text for b in r.blocks if b.kind == "heading"}
        for c in result.chunks:
            assert set(c.heading_path) <= present, path.name           # no invented headings


def test_randomised_invariants() -> None:
    rng = random.Random(20261105)  # noqa: S311 - deterministic test data
    words = ["solar", "wind", "grid", "電力", "שמש", "طاقة", "\U0001f468\u200d\U0001f469",
             "x" * 40, "e\u0301", "storage."]
    for _ in range(150):
        raw: list[tuple[BlockKind, int, str]] = []
        for _ in range(rng.randint(0, 12)):
            if rng.random() < 0.2:
                raw.append(head(rng.randint(1, 4), " ".join(rng.choices(words, k=3))))
            else:
                n = rng.choice([3, 20, 120, 400])
                sep = rng.choice([" ", "", ". ", "。"])
                raw.append(para(sep.join(rng.choices(words, k=n))))
        doc = make(raw)
        cc = rng.choice([200, 333, 800])
        ov = rng.choice([0, 1, 150, cc - 1])
        result = chunks(doc, cc=cc, ov=ov)
        check_invariants(doc, result, cc, ov)
        present = {b.text for b in doc.blocks if b.kind == "heading"}
        assert all(set(c.heading_path) <= present for c in result.chunks)
        assert isinstance(result.chunks, tuple) and all(isinstance(c, Chunk) for c in result.chunks)


# ---------------------------------------------------------------- Stage 3c refinements

def test_skipped_repeats_keep_offsets() -> None:
    repeated = "Subscribe to our newsletter for weekly updates on renewable energy." * 2
    doc = make([para(repeated), para(repeated), para(repeated), para("Different ending.")])
    kept = next(c for c in chunks(doc, cc=150, ov=0).chunks if c.text == repeated)
    assert kept.repeat_count == 2 and len(kept.repeat_spans) == 2
    for start, end in kept.repeat_spans:
        assert doc.text[start:end] == repeated and start > kept.start


def test_identical_text_under_different_headings_not_skipped() -> None:
    body = "y" * 159                                   # heading + body (162) exceeds cc=160
    doc = make([head(2, "A"), para(body), head(2, "B"), para(body)])
    result = chunks(doc, cc=160, ov=0)
    assert [(c.text, c.heading_path) for c in result.chunks] == [(body, ("A",)), (body, ("B",))]
    assert all(c.repeat_count == 0 and not c.heading_in_text for c in result.chunks)


def test_repeat_spans_bounded() -> None:
    from proofloom.tools.chunking import MAX_REPEAT_SPANS
    doc = make([para("same paragraph text " * 6)] * 40)
    (only,) = chunks(doc, cc=150, ov=0).chunks
    assert only.repeat_count == 39 and len(only.repeat_spans) == MAX_REPEAT_SPANS


def test_heading_in_text_flag() -> None:
    doc = make([head(1, "Energy"), para(sentences(10)), para("Short closing paragraph.")])
    cs = chunks(doc, cc=200, ov=0).chunks
    assert cs[0].heading_in_text and cs[0].text.startswith("Energy\n\n")
    assert not any(c.heading_in_text for c in cs[1:])
    assert all(c.heading_path == ("Energy",) for c in cs)
