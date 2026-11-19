"""Deterministic Markdown rendering of a report draft (plan v6 §3, §8).

* Sentence text comes from the model and is untrusted. It is normalised, Markdown-escaped and
  any URL-like sequence is defanged (``http://`` → ``http[:]//``), so model text can never
  produce a link, an image, HTML or a heading. Links appear ONLY in the References list.
* Citation markers ``[n]`` are per source (``citations.number_sources``) and follow the
  sentence. The References list is rendered ONLY from ``CitationSnapshot``s (persisted source
  data), never from model text.
* An unknown ref raises ``RefError`` (critical: nothing may be rendered or persisted).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofloom.agents.citations import CitationSnapshot, Provenance, number_sources
from proofloom.agents.errors import RefError
from proofloom.tools.text import normalise_inline

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+!|~>])")
_URL_SCHEME = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]{1,15}):(//)")
_WWW = re.compile(r"(?i)\bwww\.")


@dataclass(frozen=True, slots=True)
class Sentence:
    text: str
    refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Section:
    heading: str
    paragraphs: tuple[tuple[Sentence, ...], ...]


@dataclass(frozen=True, slots=True)
class Draft:
    title: str
    summary: tuple[tuple[Sentence, ...], ...]
    sections: tuple[Section, ...]
    limitations: tuple[str, ...] = ()
    open_questions: tuple[str, ...] = ()


def _sentences_json(paragraphs: Sequence[Sequence[Sentence]]) -> list[list[dict[str, Any]]]:
    return [[{"text": s.text, "refs": list(s.refs)} for s in p] for p in paragraphs]


def draft_to_json(draft: Draft) -> dict[str, Any]:
    """The structured draft as stored in ``report_revisions.content["draft"]``."""
    return {"title": draft.title, "summary": _sentences_json(draft.summary),
            "sections": [{"heading": s.heading, "paragraphs": _sentences_json(s.paragraphs)}
                         for s in draft.sections],
            "limitations": list(draft.limitations), "open_questions": list(draft.open_questions)}


def claim_sentences(draft: Draft) -> list[tuple[str, Sentence]]:
    """Cited sentences in reading order with a stable section key: one ``research_claims`` row
    each (plan v6 §8). Uncited sentences are not claims."""
    out = [("summary", s) for p in draft.summary for s in p if s.refs]
    for i, section in enumerate(draft.sections, start=1):
        out += [(f"section:{i}", s) for p in section.paragraphs for s in p if s.refs]
    return out


def safe_text(text: str) -> str:
    """Untrusted model text → inert Markdown text."""
    text = normalise_inline(text)
    text = _URL_SCHEME.sub(r"\1[:]\2", text)
    text = _WWW.sub("www[.]", text)
    return _MD_SPECIAL.sub(r"\\\1", text)


def cited_refs(draft: Draft) -> list[str]:
    """Refs in reading order (summary, then sections), first use defines numbering."""
    refs: list[str] = []
    for paragraph in draft.summary:
        refs.extend(r for s in paragraph for r in s.refs)
    for section in draft.sections:
        refs.extend(r for p in section.paragraphs for s in p for r in s.refs)
    return refs


def _markers(sentence: Sentence, citations: Mapping[str, CitationSnapshot],
             numbers: Mapping[uuid.UUID, int]) -> str:
    seen: list[int] = []
    for ref in sentence.refs:
        n = numbers[citations[ref].source_id]
        if n not in seen:
            seen.append(n)
    return "".join(f"[{n}]" for n in seen)


def _paragraph(sentences: Sequence[Sentence], citations: Mapping[str, CitationSnapshot],
               numbers: Mapping[uuid.UUID, int]) -> str:
    parts = []
    for s in sentences:
        marker = _markers(s, citations, numbers)
        parts.append(safe_text(s.text) + (f" {marker}" if marker else ""))
    return " ".join(parts)


def _reference_line(n: int, c: CitationSnapshot) -> str:
    label = safe_text(c.title) if c.title else safe_text(c.domain)
    accessed = c.retrieved_at if c.provenance is Provenance.SAME_TEXT else c.evidence_collected_at
    line = f"{n}. {label}. {safe_text(c.domain)}. <{c.url}>"
    if accessed:
        line += f". Accessed {accessed[:10]}"
    if c.provenance is Provenance.SOURCE_CHANGED:
        line += ". Note: source updated since this passage was collected"
    elif c.provenance is Provenance.UNKNOWN:
        line += ". Note: source text version not recorded"
    return line + "."


def render_markdown(draft: Draft, citations: Mapping[str, CitationSnapshot]) -> str:
    refs = cited_refs(draft)
    unknown = [r for r in refs if r not in citations]
    if unknown:
        raise RefError()
    numbers = number_sources(refs, citations)
    out = [f"# {safe_text(draft.title)}", ""]
    if draft.summary:
        out += ["## Summary", ""]
        for p in draft.summary:
            out += [_paragraph(p, citations, numbers), ""]
    for section in draft.sections:
        out += [f"## {safe_text(section.heading)}", ""]
        for p in section.paragraphs:
            out += [_paragraph(p, citations, numbers), ""]
    if draft.limitations:
        out += ["## Limitations", ""] + [f"- {safe_text(x)}" for x in draft.limitations] + [""]
    if draft.open_questions:
        out += ["## Open questions", ""] + [f"- {safe_text(x)}" for x in draft.open_questions]
        out += [""]
    if numbers:
        by_number = {n: s for s, n in numbers.items()}
        first_citation = {}
        for ref in refs:
            first_citation.setdefault(citations[ref].source_id, citations[ref])
        out += ["## References", ""]
        out += [_reference_line(n, first_citation[by_number[n]]) for n in sorted(by_number)]
        out += [""]
    return "\n".join(out).rstrip() + "\n"
