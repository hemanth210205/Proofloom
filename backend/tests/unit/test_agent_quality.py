"""Tests for editorial publication quality gates (agents.quality)."""

from __future__ import annotations

from proofloom.agents.decide import Decision, Verdict, decide, metrics
from proofloom.agents.quality import (
    derive_chapter_heading,
    is_question_heading,
    quality_dimensions,
    report_quality_issues,
)
from proofloom.agents.render import Draft, Section, Sentence


def test_detects_question_headings_and_converts_to_chapter_titles() -> None:
    q = "What are the key milestones in the evolution of agentic AI from its inception to the present day?"
    assert is_question_heading(q) is True
    assert is_question_heading("How has agentic AI evolved in terms of functionality?") is True
    assert is_question_heading("Foundations and Origins of Agentic AI") is False

    title = derive_chapter_heading(q, 1)
    assert not title.endswith("?")
    assert title.lower().startswith("key milestones")


def test_faq_style_sparse_report_is_blocked_even_with_supported_claims() -> None:
    draft = Draft(
        title="Agentic AI Evolution",
        summary=(),
        sections=(
            Section(
                "What are the key milestones in agentic AI?",
                ((Sentence("AI agents emerged prominently.", ("T1-E1",)),),),
            ),
            Section(
                "How has agentic AI evolved?",
                ((Sentence("Agents interact with APIs and tools.", ("T2-E1",)),),),
            ),
            Section(
                "What factors drove adoption?",
                (),
            ),
            Section(
                "What are current trends?",
                ((Sentence("Human oversight remains critical.", ("T4-E1",)),),),
            ),
        ),
    )
    issues = report_quality_issues(draft, version=1)
    codes = {i.code for i in issues}
    assert "faq_style_headings" in codes
    assert "insufficient_depth" in codes
    assert "missing_summary" in codes

    m = metrics([Verdict.SUPPORTED] * 3, issues, answered=3, planned=4)
    outcome = decide(
        issues, m, final=True, iteration=0, max_iterations=2, approve_score=70, min_coverage=0.5,
    )
    assert outcome.decision is Decision.REVISE


def test_substantive_thematic_report_passes_quality_gates() -> None:
    draft = Draft(
        title="Evolution of Agentic AI Systems",
        summary=(
            (
                Sentence("Agentic architectures evolved from static planners to tool-using systems.", ("T1-E1",)),
                Sentence("Production adoption relies on governance and traceability.", ("T2-E1",)),
            ),
        ),
        sections=(
            Section(
                "Foundations and Historical Milestones",
                (
                    (
                        Sentence("Early autonomous agents explored symbolic planning.", ("T1-E1",)),
                        Sentence("Modern LLM agents integrate retrieval and action loops.", ("T1-E2",)),
                    ),
                    (
                        Sentence("Benchmarks show multi-step workflows outperforming single prompts.", ("T1-E3",)),
                    ),
                ),
            ),
            Section(
                "Tool Integration and Production Governance",
                (
                    (
                        Sentence("Tool-using agents invoke APIs, browsers, and sandboxes.", ("T2-E1",)),
                        Sentence("Execution boundaries prevent unintended side effects.", ("T2-E2",)),
                    ),
                ),
            ),
        ),
        limitations=("Long-horizon reliability remains uneven across domains.",),
    )
    assert report_quality_issues(draft, version=1) == []
    dims = quality_dimensions(
        draft, supported_claims=5, total_claims=5, sources_count=4, answered=2, planned=2,
    )
    assert dims["structure_readability"] == 100
    assert dims["objective_coverage"] == 100
    assert dims["citation_accuracy"] == 100
