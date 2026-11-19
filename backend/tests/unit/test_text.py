"""Text normalisation: NFC (not NFKC), invisible/control removal, block joining, offsets, hash."""

from __future__ import annotations

import unicodedata

import pytest

from proofloom.tools.text import (
    BLOCK_SEPARATOR,
    build_document,
    content_hash,
    normalise_inline,
)


@pytest.mark.parametrize(("raw", "expected"), [
    ("  spaced   out \t text \n here  ", "spaced out text here"),
    ("non breaking space", "non breaking space"),
    ("zero​width⁠joiner﻿bom", "zerowidthjoinerbom"),
    ("soft­hyphen", "softhyphen"),
    ("ctrl\u0000\u0007\u001bchars\u007f\u0085", "ctrlchars"),
    ("é", "é"),                              # NFC composes e + combining acute
])
def test_normalise_inline(raw: str, expected: str) -> None:
    assert normalise_inline(raw) == expected


@pytest.mark.parametrize("kept", [
    "ﬁ",                        # ﬁ ligature: NFKC would turn it into "fi"
    "ＡＢ",                  # fullwidth ＡＢ: NFKC would fold to "AB"
    "x²",                       # superscript two: NFKC would make "x2"
    "\U0001f468‍\U0001f469‍\U0001f467",    # ZWJ emoji sequence must survive
    "م‌ن",            # ZWNJ (needed by Arabic/Persian shaping) is kept
    "עברית",  # RTL text untouched
])
def test_nfc_not_nfkc_and_joiners_kept(kept: str) -> None:
    assert normalise_inline(kept) == unicodedata.normalize("NFC", kept)
    assert kept in normalise_inline(f"before {kept} after")


def test_build_document_offsets_and_separators() -> None:
    text, blocks, truncated = build_document(
        [("heading", 1, " Title "), ("paragraph", 0, "First   para."), ("paragraph", 0, "  "),
         ("list_item", 0, "- item"), ("table_row", 0, "a | b")], max_chars=10_000)
    assert text == "Title\n\nFirst para.\n\n- item\n\na | b"
    assert not truncated
    assert [b.kind for b in blocks] == ["heading", "paragraph", "list_item", "table_row"]
    assert blocks[0].level == 1
    for b in blocks:
        assert text[b.start:b.end] == b.text          # exact offsets
    assert text.count(BLOCK_SEPARATOR) == len(blocks) - 1
    assert "\n\n\n" not in text


def test_truncation_at_block_boundary() -> None:
    raw = [("paragraph", 0, "a" * 40), ("paragraph", 0, "b" * 40), ("paragraph", 0, "c" * 40)]
    text, blocks, truncated = build_document(raw, max_chars=90)   # 40 + 2 + 40 = 82 fits
    assert truncated and text == "a" * 40 + "\n\n" + "b" * 40 and len(blocks) == 2
    assert len(text) <= 90


def test_first_block_longer_than_limit_is_cut_at_whitespace() -> None:
    words = " ".join(["word"] * 50)                            # 249 chars
    text, blocks, truncated = build_document([("paragraph", 0, words)], max_chars=100)
    assert truncated and len(text) <= 100 and not text.endswith(" ")
    assert text == words[:len(text)] and text.endswith("word")
    unbroken, _, _ = build_document([("paragraph", 0, "x" * 500)], max_chars=100)
    assert unbroken == "x" * 100                                # hard cut for unbroken text


def test_empty_input() -> None:
    assert build_document([], max_chars=100) == ("", (), False)
    assert build_document([("paragraph", 0, " ​ ")], max_chars=100) == ("", (), False)


def test_content_hash_stable_and_sensitive() -> None:
    a, _, _ = build_document([("paragraph", 0, "Same  text")], max_chars=100)
    b, _, _ = build_document([("paragraph", 0, " Same text ")], max_chars=100)
    assert content_hash(a) == content_hash(b) and len(content_hash(a)) == 64
    assert content_hash(a) != content_hash(a + ".")
