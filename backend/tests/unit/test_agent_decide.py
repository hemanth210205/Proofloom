"""Critic scoring and decision table (plan v6 §5): exact, deterministic arithmetic and the
ordered decision rules. Pure functions, no I/O."""

from __future__ import annotations

from fractions import Fraction

import pytest

from proofloom.agents.decide import (
    SEVERITY,
    Decision,
    Issue,
    Severity,
    Verdict,
    decide,
    issue_id,
    metrics,
)

S, P, C, U, X = (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED, Verdict.CONFLICTING,
                 Verdict.UNSUPPORTED, Verdict.UNVERIFIED)


def issue(code: str, target: str = "t", *, infra: bool = False) -> Issue:
    return Issue(code, target, 1, infra)


def go(issues: list[Issue], verdicts: list[Verdict], *, answered: int = 5, planned: int = 5,
       final: bool = True, iteration: int = 0, max_iterations: int = 2,
       approve: int = 70, coverage: float = 0.5) -> Decision:
    m = metrics(verdicts, issues, answered=answered, planned=planned)
    return decide(issues, m, final=final, iteration=iteration, max_iterations=max_iterations,
                  approve_score=approve, min_coverage=coverage).decision


V6_CRITICAL = {"foreign_ref", "unresolvable_ref", "evidence_hash_mismatch", "uncited_numeric",
               "reference_mismatch", "empty_report", "content_invalid", "verdict_set_incomplete"}
V6_MAJOR = {"unsupported_claim", "conflicting_claim", "unverified_claim", "unanswered_question",
            "uncited_statement"}
V6_MINOR = {"acknowledged_gap", "partial_claim", "duplicate_sentence", "section_too_long",
            "source_changed_since_evidence", "provenance_unknown"}
# Phase 4.8 extension (agents.conflicts). v6 defines no evidence-conflict codes.
EXT_MAJOR = {"one_sided_conflict", "undisclosed_conflict",
             "faq_style_headings", "insufficient_depth", "missing_summary"}
EXT_MINOR = {"acknowledged_conflict"}
# approval binding (reliability remediation): a revision bound to unknown or changed inputs
EXT_CRITICAL = {"revision_binding_mismatch", "revision_binding_unknown"}


def test_every_v6_code_has_exactly_one_severity() -> None:
    critical = {c for c, s in SEVERITY.items() if s is Severity.CRITICAL}
    assert critical == V6_CRITICAL | EXT_CRITICAL
    assert {c for c, s in SEVERITY.items() if s is Severity.MAJOR} == V6_MAJOR | EXT_MAJOR
    assert {c for c, s in SEVERITY.items() if s is Severity.MINOR} == V6_MINOR | EXT_MINOR
    assert not (V6_CRITICAL | V6_MAJOR | V6_MINOR) & (EXT_MAJOR | EXT_MINOR | EXT_CRITICAL)


def test_conflict_codes_reuse_the_v6_decision_rules() -> None:
    one_sided = [Issue("one_sided_conflict", "conflict:x", 1)]
    m = metrics([S], one_sided, answered=1, planned=1)
    assert (m.majors, m.penalty) == (1, 10)
    assert decide(one_sided, m, final=True, iteration=0, max_iterations=2, approve_score=70,
                  min_coverage=0.5).decision is Decision.REVISE
    acknowledged = [Issue("acknowledged_conflict", "conflict:x", 1)]
    m = metrics([S], acknowledged, answered=1, planned=1)
    assert (m.minors, m.penalty, m.score) == (1, 2, 98)
    assert decide(acknowledged, m, final=True, iteration=0, max_iterations=2, approve_score=70,
                  min_coverage=0.5).decision is Decision.APPROVE


def test_score_formula_exact_values() -> None:
    m = metrics([S, S, S], [], answered=5, planned=5)
    assert (m.support, m.coverage, m.base, m.penalty, m.score) == (1, 1, 100, 0, 100)
    m = metrics([S, P, C, U, X], [], answered=2, planned=4)
    assert m.support == Fraction(3, 10) and m.coverage == Fraction(1, 2)
    assert m.base == 38 and m.score == 38                    # 100·(0.18 + 0.2)
    m = metrics([], [], answered=0, planned=3)
    assert (m.support, m.coverage, m.score) == (0, 0, 0)


@pytest.mark.parametrize("u", [0, 1, 2, 3, 4, 5])
def test_v6_example_acknowledged_gaps_cost_ten_points_each(u: int) -> None:
    gaps = [issue("acknowledged_gap", f"RQ-{i}") for i in range(u)]
    assert metrics([S] * 5, gaps, answered=5 - u, planned=5).score == 100 - 10 * u


def test_penalties_are_capped_and_the_score_is_clamped() -> None:
    majors = [issue("unsupported_claim", str(i)) for i in range(9)]
    minors = [issue("partial_claim", str(i)) for i in range(9)]
    m = metrics([U] * 9, majors + minors, answered=0, planned=5)
    assert m.penalty == 30 + 10 and m.score == 0 and (m.majors, m.minors) == (9, 9)


def test_rounding_is_floor_of_x_plus_one_half_exactly() -> None:
    # base = 100·0.6·(5/6) = 50 exactly; 1 minor → 48 (no float drift)
    assert metrics([S] * 5 + [X], [issue("partial_claim")], answered=0, planned=1).score == 48
    # base = 100·(0.6·(1/2) + 0.4·(1/3)) = 43.333…; floor(43.333 + 0.5) = 43
    assert metrics([S, U], [], answered=1, planned=3).score == 43
    # base = 100·0.6·(7/8) = 52.5 exactly → floor(53.0) = 53 (round half up)
    assert metrics([S] * 7 + [U], [], answered=0, planned=1).score == 53


def test_issue_identity_is_stable_and_code_scoped() -> None:
    assert issue_id("unsupported_claim", "c1") == issue_id("unsupported_claim", "c1")
    assert issue_id("unsupported_claim", "c1") != issue_id("partial_claim", "c1")
    assert len(issue_id("x", "y")) == 12 and issue("partial_claim").severity is Severity.MINOR


# ---------------------------------------------------------------- decision table, in order


def test_critical_first_revise_then_unresolved_at_the_iteration_limit() -> None:
    crit = [issue("evidence_hash_mismatch")]
    assert go(crit, [S] * 5, final=False) is Decision.REVISE          # before "not final"
    assert go(crit, [S] * 5, iteration=1) is Decision.REVISE
    assert go(crit, [S] * 5, iteration=2) is Decision.UNRESOLVED


def test_not_final_is_retry_verification() -> None:
    assert go([issue("unverified_claim", infra=True)], [X], final=False) \
        is Decision.RETRY_VERIFICATION


def test_final_with_only_infrastructure_unverified_blockers_is_unresolved() -> None:
    m = metrics([X], [issue("unverified_claim", infra=True)], answered=5, planned=5)
    out = decide([issue("unverified_claim", infra=True)], m, final=True, iteration=0,
                 max_iterations=2, approve_score=70, min_coverage=0.5)
    assert (out.decision, out.reason) == (Decision.UNRESOLVED, "verification_unavailable")
    # mixed with a real major → revise
    mixed = [issue("unverified_claim", infra=True), issue("unsupported_claim", "c2")]
    assert go(mixed, [X, U]) is Decision.REVISE
    # unverified without infrastructure cause (e.g. malformed output) is a normal major
    assert go([issue("unverified_claim")], [X]) is Decision.REVISE


def test_majors_coverage_and_score_block_approval() -> None:
    assert go([issue("unanswered_question")], [S] * 5) is Decision.REVISE
    assert go([issue("conflicting_claim")], [C], iteration=2) is Decision.UNRESOLVED
    assert go([], [S] * 5, answered=2, planned=5) is Decision.REVISE   # coverage 0.4
    assert go([], [S, U], answered=5, planned=5, approve=90) is Decision.REVISE


def test_high_score_never_overrides_a_major_or_critical() -> None:
    assert go([issue("uncited_statement")], [S] * 20, approve=0) is Decision.REVISE
    assert go([issue("content_invalid")], [S] * 20, approve=0) is Decision.REVISE


def test_coverage_two_acknowledged_gaps_approve_three_do_not() -> None:
    two = [issue("acknowledged_gap", "RQ-1"), issue("acknowledged_gap", "RQ-2")]
    assert go(two, [S] * 3, answered=3, planned=5) is Decision.APPROVE     # 80, cov 0.6
    three = two + [issue("acknowledged_gap", "RQ-3")]
    assert go(three, [S] * 2, answered=2, planned=5) is Decision.REVISE    # cov 0.4 < 0.5


def test_approve_when_complete_final_and_unblocked() -> None:
    minors = [issue("provenance_unknown"), issue("source_changed_since_evidence")]
    assert go(minors, [S, S, P], answered=5, planned=5) is Decision.APPROVE
