"""Report editorial quality evaluation and hard validation gates.

Separates publication quality from raw claim-matching so a sparse FAQ-style output
(e.g. raw planning questions followed by single-sentence answers) cannot be approved
even when its citation mechanics pass. Pure functions, no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from proofloom.agents.decide import Issue
from proofloom.agents.render import Draft

_INTERROGATIVE_START = re.compile(
    r"^(?:what|how|why|when|where|which|who|whom|whose|are|is|do|does|did|can|could|should|will)\b",
    re.IGNORECASE,
)

MIN_BODY_SENTENCES = 4
MIN_AVG_SENTENCES_PER_ANSWERED_SECTION = 1.5
FAQ_HEADING_RATIO_THRESHOLD = 0.5


def is_question_heading(heading: str) -> bool:
    """Return True if a section heading reads like a raw planning/FAQ question."""
    text = heading.strip()
    if not text:
        return False
    return text.endswith("?") or bool(_INTERROGATIVE_START.match(text))


def derive_chapter_heading(question: str, position: int) -> str:
    """Convert an internal research question into a declarative chapter heading."""
    cleaned = question.strip().rstrip("?.!").strip()
    replacements = [
        (r"^what\s+(?:are|were)\s+the\s+", ""),
        (r"^what\s+(?:is|was)\s+the\s+", ""),
        (r"^what\s+(?:is|are)\s+", ""),
        (r"^how\s+(?:has|have|did|does|do)\s+", ""),
        (r"^why\s+(?:has|have|did|does|do|is|are)\s+", ""),
        (r"^which\s+", ""),
        (r"^when\s+(?:did|was|were)\s+", ""),
    ]
    for pattern, repl in replacements:
        next_val = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE).strip()
        if next_val != cleaned and len(next_val) >= 8:
            cleaned = next_val
            break
    if not cleaned:
        return f"Chapter {position}: Research Findings"
    return cleaned[0].upper() + cleaned[1:]


def _body_sentence_counts(draft: Draft) -> tuple[int, int]:
    """Return (total_body_sentences, non_empty_sections)."""
    total = 0
    answered = 0
    for section in draft.sections:
        count = sum(len(p) for p in section.paragraphs)
        total += count
        if count > 0:
            answered += 1
    return total, answered


def report_quality_issues(draft: Draft, *, version: int) -> list[Issue]:
    """Evaluate hard publication-quality gates that block approval when violated.

    All returned issues carry ``Severity.MAJOR``, so a high numeric score cannot
    override a structural quality failure in ``decide.decide()``.
    """
    issues: list[Issue] = []
    total_sentences, answered_sections = _body_sentence_counts(draft)

    if len(draft.sections) >= 2:
        q_count = sum(1 for s in draft.sections if is_question_heading(s.heading))
        if q_count / len(draft.sections) >= FAQ_HEADING_RATIO_THRESHOLD:
            issues.append(Issue("faq_style_headings", f"sections:{q_count}/{len(draft.sections)}", version))

    if answered_sections > 0:
        avg = total_sentences / answered_sections
        if total_sentences < MIN_BODY_SENTENCES or avg < MIN_AVG_SENTENCES_PER_ANSWERED_SECTION:
            issues.append(Issue("insufficient_depth", f"sentences:{total_sentences}", version))
        if not draft.summary:
            issues.append(Issue("missing_summary", "summary", version))

    return issues


def quality_dimensions(
    draft: Draft,
    *,
    supported_claims: int,
    total_claims: int,
    sources_count: int,
    answered: int,
    planned: int,
) -> dict[str, int]:
    """Compute interpretable 0-100 evaluation scores across publication dimensions."""
    total_sentences, answered_sections = _body_sentence_counts(draft)
    question_headings = sum(1 for s in draft.sections if is_question_heading(s.heading))

    depth = min(100, round((total_sentences / max(6, planned * 2.5)) * 100)) if planned else 0
    has_summary = 1 if draft.summary else 0
    has_limits = 1 if (draft.limitations or draft.open_questions) else 0
    context = round(100 * (0.6 * has_summary + 0.4 * has_limits))
    evidence = min(100, round((sources_count / max(1, planned * 1.5)) * 100)) if sources_count else 0
    citation = round((supported_claims / total_claims) * 100) if total_claims else 0
    structure = (
        round((1 - question_headings / len(draft.sections)) * 100)
        if draft.sections
        else 0
    )
    coverage = round((answered / planned) * 100) if planned else 0
    synthesis = min(100, round((total_sentences / max(1, answered_sections * 2.5)) * 100)) if answered_sections else 0

    return {
        "research_depth": depth,
        "contextual_completeness": context,
        "evidence_quality": evidence,
        "citation_accuracy": citation,
        "cross_source_synthesis": synthesis,
        "structure_readability": structure,
        "objective_coverage": coverage,
    }


def is_substantive_draft(draft: Draft, *, required_sections: Sequence[str] = ()) -> bool:
    """Convenience helper returning True when the draft passes all hard quality gates."""
    if required_sections and len(draft.sections) < len(required_sections):
        return False
    return not report_quality_issues(draft, version=1)
