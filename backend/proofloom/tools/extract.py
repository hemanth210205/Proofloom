"""Main-content extraction from a ``FetchResult`` (Phase 3 Stage 3).

* Input is ONLY a ``FetchResult`` produced by ``SafeFetcher``. Nothing here performs network I/O:
  trafilatura is given bytes/str, never a URL, and its download helpers are never imported.
* HTML/XHTML → ``trafilatura.extract(..., output_format="xml")``; the structured XML is parsed
  with the stdlib into blocks (headings with level, paragraphs, list items, table rows).
  Navigation, headers, footers, comments, scripts and styles are removed by trafilatura; a small
  exact-phrase filter drops residual cookie/consent blocks.
* text/plain → decoded and split into paragraphs on blank lines.
* Never raises for bad content: malformed or unparseable input yields ``ExtractionFailure``.
* Bounds: input is already ≤ ``FetchSettings.max_bytes``; output ≤ ``max_chars`` (cut at a block
  boundary, ``truncated`` recorded); at most ``MAX_BLOCKS`` blocks.
"""

from __future__ import annotations

import asyncio
import codecs
import re
import xml.etree.ElementTree as ET  # noqa: S405 - parses trafilatura's own output, no DTD/entities
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from proofloom.database.models.evidence import SOURCE_TEXT_MAX_CHARS
from proofloom.tools.fetcher import FetchResult
from proofloom.tools.text import Block, BlockKind, build_document, content_hash, normalise_inline

MAX_BLOCKS = 10_000
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
TEXT_TYPES = frozenset({"text/plain"})

# Residual consent banners trafilatura sometimes keeps. Exact phrases, short blocks only, so an
# article ABOUT cookies is not removed.
CONSENT_PHRASES = (
    "we use cookies", "accept all cookies", "accept cookies", "cookie settings",
    "manage cookies", "cookie preferences", "this site uses cookies", "this website uses cookies",
)
CONSENT_MAX_BLOCK_CHARS = 300

_LANG = re.compile(rb"<html\b[^>]*?\blang\s*=\s*[\"']?([A-Za-z]{2,3}(?:-[A-Za-z0-9]{1,8})?)",
                   re.IGNORECASE)
_HEADING_REND = re.compile(r"^h([1-6])$")
_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    text: str                                  # normalised; becomes sources.content_text
    blocks: tuple[Block, ...]
    content_hash: str
    title: str | None
    published: date | None
    language: str | None
    canonical_url: str | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExtractionFailure:
    reason: str                                # extraction_empty | unsupported_type | decode_error
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _extractor_version() -> str:
    import trafilatura

    return f"trafilatura-{trafilatura.__version__}"


def _known_codec(charset: str | None) -> str | None:
    if not charset:
        return None
    try:
        return codecs.lookup(charset).name
    except LookupError:
        return None


def _element_text(elem: ET.Element, *, skip: frozenset[str] = frozenset()) -> str:
    """All text of ``elem`` except subtrees whose tag is in ``skip`` (e.g. nested lists)."""
    parts: list[str] = [elem.text or ""]
    for child in elem:
        if child.tag not in skip:
            parts.append(_element_text(child, skip=skip))
        parts.append(child.tail or "")
    return " ".join(p for p in parts if p)


def _walk(elem: ET.Element, out: list[tuple[BlockKind, int, str]]) -> None:
    for child in elem:
        if len(out) >= MAX_BLOCKS:
            return
        tag = child.tag
        if tag == "head":
            match = _HEADING_REND.match(child.get("rend", ""))
            out.append(("heading", int(match.group(1)) if match else 2, _element_text(child)))
        elif tag in ("p", "quote", "code"):
            out.append(("paragraph", 0, _element_text(child)))
        elif tag == "list":
            _walk_list(child, out)
        elif tag == "table":
            for row in child.iter("row"):
                cells = [normalise_inline(_element_text(c)) for c in row if c.tag == "cell"]
                cells = [c for c in cells if c]
                if cells:
                    out.append(("table_row", 0, " | ".join(cells)))
        elif tag in ("div", "main", "section"):
            _walk(child, out)
        # graphic, comments, lb, ref (outside p) ... carry no block text


def _walk_list(list_elem: ET.Element, out: list[tuple[BlockKind, int, str]]) -> None:
    """One block per item (``- text``); nested lists become their own items, in order."""
    for item in list_elem:
        if item.tag != "item" or len(out) >= MAX_BLOCKS:
            continue
        out.append(("list_item", 0, "- " + _element_text(item, skip=frozenset({"list"}))))
        for nested in item:
            if nested.tag == "list":
                _walk_list(nested, out)


def _is_consent(kind: BlockKind, text: str) -> bool:
    if kind == "heading" or len(text) > CONSENT_MAX_BLOCK_CHARS:
        return False
    lowered = text.lower()
    return any(phrase in lowered for phrase in CONSENT_PHRASES)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    match = _ISO_DATE.match(value)
    if not match:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def extract(result: FetchResult, *, max_chars: int) -> ExtractedDocument | ExtractionFailure:
    """Extract main content. ``max_chars`` is ``FetchSettings.max_text_chars``."""
    limit = min(max_chars, SOURCE_TEXT_MAX_CHARS)
    ctype = (result.content_type or "").lower()
    diagnostics: dict[str, Any] = {"input_bytes": len(result.body), "content_type": ctype}
    if ctype in HTML_TYPES:
        return _extract_html(result, limit, diagnostics)
    if ctype in TEXT_TYPES:
        return _extract_text(result, limit, diagnostics)
    return ExtractionFailure("unsupported_type", diagnostics)


async def extract_async(result: FetchResult, *, max_chars: int,
                        ) -> ExtractedDocument | ExtractionFailure:
    """``extract`` in a worker thread so parsing never blocks the event loop. The thread cannot be
    cancelled; the bounded input (≤ max_bytes) bounds its CPU time."""
    return await asyncio.to_thread(extract, result, max_chars=max_chars)


def _finish(raw: list[tuple[BlockKind, int, str]], limit: int, diagnostics: dict[str, Any],
            **meta: Any) -> ExtractedDocument | ExtractionFailure:
    kept = [b for b in raw if not _is_consent(b[0], normalise_inline(b[2]))]
    diagnostics["dropped_consent_blocks"] = len(raw) - len(kept)
    diagnostics["blocks_capped"] = len(raw) >= MAX_BLOCKS
    text, blocks, truncated = build_document(kept, limit)
    if not text:
        return ExtractionFailure("extraction_empty", diagnostics)
    diagnostics.update({
        "output_chars": len(text), "blocks": len(blocks),
        "headings": sum(1 for b in blocks if b.kind == "heading"), "truncated": truncated,
    })
    return ExtractedDocument(text=text, blocks=blocks, content_hash=content_hash(text),
                             diagnostics=diagnostics, **meta)


def _extract_html(result: FetchResult, limit: int, diagnostics: dict[str, Any],
                  ) -> ExtractedDocument | ExtractionFailure:
    import trafilatura

    diagnostics["extractor"] = _extractor_version()
    codec = _known_codec(result.charset)
    source: str | bytes
    if codec is not None:
        source = result.body.decode(codec, errors="replace")
        diagnostics["decoding"] = f"declared:{codec}"
    else:
        source = result.body                    # trafilatura detects the encoding
        diagnostics["decoding"] = "detected"
    try:
        xml_out = trafilatura.extract(
            source, output_format="xml", include_formatting=True, include_comments=False,
            include_tables=True, favor_precision=True, with_metadata=True)
    except Exception as exc:  # malformed input must never raise out of extraction
        diagnostics["error"] = type(exc).__name__
        return ExtractionFailure("extraction_empty", diagnostics)
    if not xml_out:
        return ExtractionFailure("extraction_empty", diagnostics)
    try:
        doc = ET.fromstring(xml_out)  # noqa: S314 - trafilatura output, no DTD/entities
    except ET.ParseError as exc:
        diagnostics["error"] = type(exc).__name__
        return ExtractionFailure("extraction_empty", diagnostics)
    main = doc.find("main")
    raw: list[tuple[BlockKind, int, str]] = []
    if main is not None:
        _walk(main, raw)
    lang = _LANG.search(result.body[:8192])
    title = normalise_inline(doc.get("title") or "") or None
    return _finish(
        raw, limit, diagnostics, title=title, published=_parse_date(doc.get("date")),
        language=lang.group(1).decode("ascii").lower() if lang else None,
        canonical_url=doc.get("url") or None)


def _extract_text(result: FetchResult, limit: int, diagnostics: dict[str, Any],
                  ) -> ExtractedDocument | ExtractionFailure:
    codec = _known_codec(result.charset) or "utf-8"
    text = result.body.decode(codec, errors="replace")
    diagnostics.update({"extractor": "plain-text", "decoding": f"declared:{codec}"
                        if result.charset else "default:utf-8"})
    paragraphs = re.split(r"\n\s*\n", text)
    raw: list[tuple[BlockKind, int, str]] = [("paragraph", 0, p) for p in paragraphs][:MAX_BLOCKS]
    return _finish(raw, limit, diagnostics, title=None, published=None, language=None,
                   canonical_url=None)
