"""Deterministic chunking of extracted documents into verbatim spans (Phase 3 Stage 3b).

Invariants (tested):

* Every chunk is a contiguous span of the document text:
  ``chunk.text == document.text[chunk.start:chunk.end]``. The chunker never rewrites, cleans or
  re-normalises text (ZWJ/ZWNJ and every other character are kept exactly as extracted).
* ``len(chunk.text) <= chunk_chars`` always (hard cuts guarantee it, even for unbroken text).
* Chunk starts strictly increase, so chunking always terminates and makes progress.

Packing:

* Whole blocks are packed into one chunk while the span fits ``chunk_chars``.
* A heading block always starts a new chunk and updates the heading stack (by level). A chunk's
  ``heading_path`` is the stack when the chunk starts, built ONLY from heading blocks present in
  the document: nothing is inferred (no page title, no guessed section names). A chunk that would
  contain only headings is not emitted; those headings remain in later chunks' ``heading_path``.
* A block longer than ``chunk_chars`` is split into units at sentence boundaries
  (``.!?`` followed by whitespace; ``。！？`` with or without whitespace). A sentence longer than
  ``chunk_chars`` is cut at the last whitespace (if past half the limit), otherwise hard-cut at the
  limit, moved back so a combining mark, variation selector, emoji modifier or ZWJ sequence is never
  split. The first piece of a split block may join the preceding pending chunk; the last piece stays
  pending so following blocks can join it.
* Overlap exists ONLY between consecutive pieces of the same split block: the next piece starts at
  the earliest sentence/unit start that keeps the shared span ``<= chunk_overlap``. There is never
  overlap across block or heading boundaries.
* A chunk whose text AND heading_path equal the previous chunk's is not emitted; its offsets are
  recorded on the kept chunk (``repeat_count``, ``repeat_spans``).
* At most ``MAX_CHUNKS_PER_SOURCE`` chunks; reaching it sets ``truncated``.

Known limitations: sentence detection is punctuation-based (abbreviations such as "e.g. " can end a
"sentence"); code blocks arrive from extraction with their line breaks already collapsed, and the
chunker cannot restore them.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from proofloom.tools.text import Block

MAX_CHUNKS_PER_SOURCE = 256
CHUNKER_VERSION = "chunk-v1"

_SENTENCE_END = re.compile(r"[.!?]+[\"'”’»)\]]*\s+|[。！？]+[」』”’)）]*\s*")


class ChunkableDocument(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def blocks(self) -> Sequence[Block]: ...
    @property
    def content_hash(self) -> str: ...


MAX_REPEAT_SPANS = 16


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    start: int
    end: int
    text: str
    heading_path: tuple[str, ...]
    chunk_id: str
    # True when the chunk begins with the heading block that is heading_path[-1]; ranking uses it
    # so a heading's tokens are counted once per chunk (from the text, not again from the path).
    heading_in_text: bool = False
    # Immediately-following chunks with identical text AND heading_path are not emitted; their
    # offsets are kept here (first MAX_REPEAT_SPANS) and counted, so no source position is hidden.
    repeat_count: int = 0
    repeat_spans: tuple[tuple[int, int], ...] = ()


@dataclass(slots=True)
class _Pending:
    start: int
    end: int
    heading_only: bool        # only heading blocks so far → not emitted on flush
    path: tuple[str, ...]
    heading_in_text: bool     # began at a heading block


@dataclass(frozen=True, slots=True)
class ChunkedDocument:
    chunks: tuple[Chunk, ...]
    chunker: str
    truncated: bool


def chunker_name(chunk_chars: int, chunk_overlap: int) -> str:
    return f"{CHUNKER_VERSION}/{chunk_chars}/{chunk_overlap}"


def _is_extender(ch: str) -> bool:
    cp = ord(ch)
    return (unicodedata.category(ch) in ("Mn", "Mc", "Me") or cp == 0x200D
            or 0xFE00 <= cp <= 0xFE0F or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F)


class _Chunker:
    def __init__(self, doc: ChunkableDocument, chunk_chars: int, chunk_overlap: int,
                 max_chunks: int) -> None:
        self.text = doc.text
        self.hash_prefix = doc.content_hash[:16]
        self.cc = chunk_chars
        self.overlap = chunk_overlap
        self.max_chunks = max_chunks
        self.chunks: list[Chunk] = []
        self.truncated = False
        self.stack: list[tuple[int, str]] = []
        self.pending: _Pending | None = None

    # -------------------------------------------------------------- emission

    def _path(self) -> tuple[str, ...]:
        return tuple(t for _, t in self.stack)

    def _emit(self, start: int, end: int, path: tuple[str, ...], heads: bool) -> None:
        if self.truncated:
            return
        text = self.text[start:end]
        prev = self.chunks[-1] if self.chunks else None
        if prev is not None and prev.text == text and prev.heading_path == path:
            spans = prev.repeat_spans
            if len(spans) < MAX_REPEAT_SPANS:
                spans = (*spans, (start, end))
            self.chunks[-1] = replace(prev, repeat_count=prev.repeat_count + 1, repeat_spans=spans)
            return
        if len(self.chunks) >= self.max_chunks:
            self.truncated = True
            return
        index = len(self.chunks)
        self.chunks.append(Chunk(index, start, end, text, path, f"{self.hash_prefix}:{index}",
                                 heading_in_text=heads))

    def _flush(self) -> None:
        p = self.pending
        if p is not None and not p.heading_only:
            self._emit(p.start, p.end, p.path, p.heading_in_text)
        self.pending = None

    # -------------------------------------------------------------- splitting

    def _trim_end(self, s: int, e: int) -> int:
        while e > s and self.text[e - 1].isspace():
            e -= 1
        return e

    def _skip_space(self, s: int, e: int) -> int:
        while s < e and self.text[s].isspace():
            s += 1
        return s

    def _hard_units(self, s: int, e: int) -> list[tuple[int, int]]:
        """Split one over-long sentence [s, e) into pieces of at most ``cc`` characters."""
        out: list[tuple[int, int]] = []
        text, cc = self.text, self.cc
        while e - s > cc:
            limit = s + cc
            space = limit
            while space > s and not text[space].isspace():
                space -= 1
            if space - s > cc // 2:
                piece_end = self._trim_end(s, space)
                out.append((s, piece_end))
                s = self._skip_space(space, e)
                continue
            cut = limit
            while cut > s + 1 and (_is_extender(text[cut]) or text[cut - 1] == "‍"):
                cut -= 1
            if cut <= s + 1:
                cut = limit                      # pathological run of extenders: hard limit
            out.append((s, cut))
            s = cut
        if s < e:
            out.append((s, e))
        return out

    def _units(self, block: Block) -> list[tuple[int, int]]:
        """Sentence units of a long block, each trimmed and at most ``cc`` long."""
        text = self.text
        starts = [block.start]
        for m in _SENTENCE_END.finditer(text, block.start, block.end):
            if m.end() < block.end:
                starts.append(m.end())
        units: list[tuple[int, int]] = []
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else block.end
            e = self._trim_end(s, e)
            if e <= s:
                continue
            if e - s <= self.cc:
                units.append((s, e))
            else:
                units.extend(self._hard_units(s, e))
        return units

    def _split_block(self, block: Block) -> None:
        units = self._units(block)
        if not units:
            return
        cc, overlap = self.cc, self.overlap
        lead: int | None = None
        path = self._path()
        heads = block.kind == "heading"            # a long heading block split into pieces
        p = self.pending
        if p is not None:
            if units[0][1] - p.start <= cc:
                lead, path, heads = p.start, p.path, p.heading_in_text   # join the pending chunk
                self.pending = None
            else:
                self._flush()
        n = len(units)
        first = 0
        start = lead if lead is not None else units[0][0]
        lead_used = lead is not None
        while True:
            k = first
            while k < n and units[k][1] - start <= cc:
                k += 1
            end = units[k - 1][1]
            if k == n:
                self.pending = _Pending(start, end, False, path, heads)   # last piece pending
                return
            self._emit(start, end, path, heads)
            if self.truncated:
                return
            nxt = k
            for j in range(first if lead_used else first + 1, k):
                if end - units[j][0] <= overlap and units[k][1] - units[j][0] <= cc:
                    nxt = j
                    break
            first, start, lead_used, heads = nxt, units[nxt][0], False, False

    # -------------------------------------------------------------- main loop

    def run(self, blocks: Sequence[Block]) -> None:
        for block in blocks:
            if self.truncated:
                return
            length = block.end - block.start
            if block.kind == "heading":
                self._flush()
                level = block.level or 1
                while self.stack and self.stack[-1][0] >= level:
                    self.stack.pop()
                self.stack.append((level, block.text))
                if length <= self.cc:
                    self.pending = _Pending(block.start, block.end, True, self._path(), True)
                else:
                    self._split_block(block)
                continue
            p = self.pending
            if p is not None and block.end - p.start <= self.cc:
                p.end, p.heading_only = block.end, False
            elif length <= self.cc:
                self._flush()
                self.pending = _Pending(block.start, block.end, False, self._path(), False)
            else:
                self._split_block(block)
        self._flush()


def chunk_document(doc: ChunkableDocument, *, chunk_chars: int, chunk_overlap: int,
                   max_chunks: int = MAX_CHUNKS_PER_SOURCE) -> ChunkedDocument:
    """Chunk ``doc`` (an ``ExtractedDocument`` or anything with text/blocks/content_hash).

    ``chunk_chars``/``chunk_overlap`` come from ``EvidenceSettings``. Same text, blocks and settings
    always give the same chunks and ids.
    """
    if chunk_chars < 1:
        raise ValueError("chunk_chars must be >= 1")
    if not 0 <= chunk_overlap < chunk_chars:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_chars")
    if max_chunks < 1:
        raise ValueError("max_chunks must be >= 1")
    chunker = _Chunker(doc, chunk_chars, chunk_overlap, max_chunks)
    chunker.run(doc.blocks)
    return ChunkedDocument(tuple(chunker.chunks), chunker_name(chunk_chars, chunk_overlap),
                           chunker.truncated)
