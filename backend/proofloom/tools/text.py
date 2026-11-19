"""Text normalisation for extracted content and the stored ``sources.content_text``.

* Unicode **NFC**, not NFKC: canonical composition only. Ligatures (``ﬁ``), fullwidth forms and
  superscripts are kept, because NFKC can change meaning. (Matching-time folding is the
  tokenizer's job, tools/ranking.py.)
* Control characters (C0/C1, except the block separator newline) and invisible zero-width
  characters (U+200B, U+2060, U+FEFF, soft hyphen U+00AD) are removed. ZWJ/ZWNJ (U+200D/U+200C)
  are KEPT: emoji sequences and several scripts (Arabic, Indic) need them.
* Inside a block, every run of whitespace (incl. newlines, tabs, NBSP) becomes one space and the
  block is trimmed. Blocks are joined with exactly one blank line (``"\\n\\n"``).
* ``content_hash`` = sha256 of the final text (used for task-level duplicate detection).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

BlockKind = Literal["heading", "paragraph", "list_item", "table_row"]
BLOCK_SEPARATOR = "\n\n"

_REMOVE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f"
                     r"­​⁠﻿]")
_WHITESPACE = re.compile(r"\s+")  # \s includes NBSP, newlines, tabs (Unicode-aware in Python)


@dataclass(frozen=True, slots=True)
class Block:
    kind: BlockKind
    text: str
    level: int = 0          # heading level 1-6 (0 for non-headings)
    start: int = 0          # offsets into the final document text
    end: int = 0


def normalise_inline(text: str) -> str:
    """Normalise one block's text: NFC, invisible/control removal, single spaces, trimmed."""
    text = unicodedata.normalize("NFC", text)
    text = _REMOVE.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def build_document(raw_blocks: list[tuple[BlockKind, int, str]], max_chars: int,
                   ) -> tuple[str, tuple[Block, ...], bool]:
    """Join normalised blocks into the stored text with exact offsets.

    Returns (text, blocks, truncated). The text is cut at the last WHOLE block that fits within
    ``max_chars``; if even the first block is longer, that block alone is cut at the last
    whitespace before the limit (or hard at the limit for unbroken text).
    """
    blocks: list[Block] = []
    parts: list[str] = []
    length = 0
    truncated = False
    for kind, level, raw in raw_blocks:
        text = normalise_inline(raw)
        if not text:
            continue
        sep = len(BLOCK_SEPARATOR) if parts else 0
        if length + sep + len(text) > max_chars:
            truncated = True
            if not parts:                                   # first block alone is too long
                cut = text[:max_chars]
                space = cut.rfind(" ")
                text = cut[:space] if space > max_chars // 2 else cut
                blocks.append(Block(kind, text, level, 0, len(text)))
                parts.append(text)
            break
        start = length + sep
        blocks.append(Block(kind, text, level, start, start + len(text)))
        parts.append(text)
        length = start + len(text)
    return BLOCK_SEPARATOR.join(parts), tuple(blocks), truncated


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
