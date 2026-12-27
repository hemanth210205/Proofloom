"""Critic scoring, issue identity and the decision table (plan v6 §5). Pure functions.

Score (a quality indicator only; the model never chooses it). Computed with exact fractions,
so the result is reproducible bit for bit:

    support  = ΣW / |claims|                  (0 if there are no claims)
    coverage = answered / planned
    base     = 100·(0.6·support + 0.4·coverage)
    penalty  = min(30, 10·#major) + min(10, 2·#minor)
    score    = clamp(floor(base − penalty + 0.5), 0, 100)

W: supported 1, partially_supported 0.5, conflicting / unsupported / unverified 0.
The constants are PROVISIONAL and uncalibrated (v6 §12).

Decision table (iteration = v − 1), evaluated in order:
    any critical                                     → revise | unresolved
    not final                                        → retry_verification
    final, only blockers infrastructure-unverified   → unresolved (verification_unavailable)
    any major                                        → revise | unresolved
    coverage < critic_min_coverage                   → revise | unresolved
    score < critic_approve_score                     → revise | unresolved
    else (complete, final, no blockers)              → approve
"revise | unresolved" = revise while iteration < max_revision_iterations.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction


class Severity(StrEnum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


SEVERITY: dict[str, Severity] = {
    **dict.fromkeys(("foreign_ref", "unresolvable_ref", "evidence_hash_mismatch",
                     "uncited_numeric", "reference_mismatch", "empty_report", "content_invalid",
                     "verdict_set_incomplete",
                     # approval binding (agents.binding): a revision whose inputs are unknown
                     # or changed can never be approved — a new revision is required
                     "revision_binding_mismatch", "revision_binding_unknown"),
                    Severity.CRITICAL),
    **dict.fromkeys(("unsupported_claim", "conflicting_claim", "unverified_claim",
                     "unanswered_question", "uncited_statement",
                     # Phase 4.8 extension (agents.conflicts): deterministic evidence conflicts
                     "one_sided_conflict", "undisclosed_conflict",
                     # Publication quality gates (agents.quality): block FAQ-style approvals
                     "faq_style_headings", "insufficient_depth", "missing_summary"),
                    Severity.MAJOR),
    **dict.fromkeys(("acknowledged_gap", "partial_claim", "duplicate_sentence",
                     "section_too_long", "source_changed_since_evidence", "provenance_unknown",
                     "acknowledged_conflict"),
                    Severity.MINOR),
}


class Verdict(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONFLICTING = "conflicting"
    UNSUPPORTED = "unsupported"
    UNVERIFIED = "unverified"


WEIGHT: dict[Verdict, Fraction] = {
    Verdict.SUPPORTED: Fraction(1), Verdict.PARTIALLY_SUPPORTED: Fraction(1, 2),
    Verdict.CONFLICTING: Fraction(0), Verdict.UNSUPPORTED: Fraction(0),
    Verdict.UNVERIFIED: Fraction(0)}


class Decision(StrEnum):
    APPROVE = "approve"
    REVISE = "revise"
    UNRESOLVED = "unresolved"
    RETRY_VERIFICATION = "retry_verification"


def issue_id(code: str, target: str) -> str:
    """Stable identity across revisions: ``sha256(code:target)[:12]``."""
    return hashlib.sha256(f"{code}:{target}".encode()).hexdigest()[:12]


@dataclass(frozen=True, slots=True)
class Issue:
    code: str
    target: str
    first_seen_version: int
    infrastructure: bool = False       # unverified_claim caused by an LLM/infra failure

    @property
    def severity(self) -> Severity:
        return SEVERITY[self.code]

    @property
    def id(self) -> str:
        return issue_id(self.code, self.target)

    def to_json(self) -> dict[str, object]:
        return {"id": self.id, "code": self.code, "severity": self.severity.value,
                "target": self.target, "first_seen_version": self.first_seen_version,
                "infrastructure": self.infrastructure}


@dataclass(frozen=True, slots=True)
class Metrics:
    claims: int
    answered: int
    planned: int
    support: Fraction
    coverage: Fraction
    criticals: int
    majors: int
    minors: int
    base: Fraction
    penalty: int
    score: int

    def to_json(self) -> dict[str, object]:
        return {"claims": self.claims, "answered": self.answered, "planned": self.planned,
                "support": round(float(self.support), 6),
                "coverage": round(float(self.coverage), 6),
                "criticals": self.criticals, "majors": self.majors, "minors": self.minors,
                "base": round(float(self.base), 6), "penalty": self.penalty,
                "score": self.score}


def metrics(verdicts: Sequence[Verdict], issues: Iterable[Issue], *, answered: int,
            planned: int) -> Metrics:
    issues = list(issues)
    count = {s: sum(1 for i in issues if i.severity is s) for s in Severity}
    support = (sum((WEIGHT[v] for v in verdicts), Fraction(0)) / len(verdicts)
               if verdicts else Fraction(0))
    coverage = Fraction(answered, planned) if planned else Fraction(0)
    base = 100 * (Fraction(3, 5) * support + Fraction(2, 5) * coverage)
    penalty = min(30, 10 * count[Severity.MAJOR]) + min(10, 2 * count[Severity.MINOR])
    score = max(0, min(100, math.floor(base - penalty + Fraction(1, 2))))
    return Metrics(len(verdicts), answered, planned, support, coverage,
                   count[Severity.CRITICAL], count[Severity.MAJOR], count[Severity.MINOR],
                   base, penalty, score)


@dataclass(frozen=True, slots=True)
class Outcome:
    decision: Decision
    reason: str | None = None


def decide(issues: Iterable[Issue], m: Metrics, *, final: bool, iteration: int,
           max_iterations: int, approve_score: int, min_coverage: float) -> Outcome:
    issues = list(issues)

    def revise_or_unresolved(reason: str) -> Outcome:
        if iteration < max_iterations:
            return Outcome(Decision.REVISE, reason)
        return Outcome(Decision.UNRESOLVED, reason)

    if any(i.severity is Severity.CRITICAL for i in issues):
        return revise_or_unresolved("critical_issue")
    if not final:
        return Outcome(Decision.RETRY_VERIFICATION, "verification_pending")
    blockers = [i for i in issues if i.severity is Severity.MAJOR]
    if blockers and all(i.code == "unverified_claim" and i.infrastructure for i in blockers):
        return Outcome(Decision.UNRESOLVED, "verification_unavailable")
    if blockers:
        return revise_or_unresolved("major_issue")
    if m.coverage < Fraction(min_coverage).limit_denominator(10_000):
        return revise_or_unresolved("low_coverage")
    if m.score < approve_score:
        return revise_or_unresolved("low_score")
    return Outcome(Decision.APPROVE)
