"""Deterministic evidence-conflict checks for the Critic (Phase 4.8 correction, reliability
remediation D1/D3/D6/D7/P1/P2/P8). Pure: no database, network or model.

The per-claim LLM verdict sees only a claim's OWN cited passages, so it cannot see a conflict
between two passages cited by different claims (the live evaluation: 1,240 vs 980
installations → ``partially_supported`` and approval). Two deterministic paths therefore add
STRUCTURAL issues the model cannot override.

Numbers (D7)
    One grammar for everything: ``measures.parse_figures`` (the ``agents.grounding`` rules:
    thousands separators, sign kept, scale words applied, ``2,9`` fails closed). A SOURCE
    (passage, conflict description) also offers the stated value of a scaled figure; claims
    and Limitations offer only the scaled one.

Synthesis-declared path (``known_conflicts`` / ``classify``)
    A side = one conflict ref resolving to evidence of THIS job and THIS task whose passage is
    hash-consistent (D6: ``passage_hash(row.passage) == row.passage_hash``; an inconsistent
    side yields the CRITICAL ``evidence_hash_mismatch`` with target ``evidence:{id}`` and is
    never used). Its distinguishing figures = figures it states that the conflict description
    names and no other side states. Material iff ≥ 2 sides have distinguishing figures.

    Representation of a side is THREE-VALUED (D3), decided by claim-to-measurement alignment,
    never by a bare figure match:
        stated   a claim citing the side's evidence states a distinguishing value through a
                 claim measurement ALIGNED (``measures.claim_candidate``, ambiguity resolved
                 by value, then the stage-noun ``entity_vetoed`` check) with the passage
                 measurement of that value;
        unknown  a claim citing the side states a distinguishing value but alignment is
                 undecidable: the claim lacks a subject or period (``subject_unknown`` /
                 ``period_unknown`` against the passage measurement of that value), the
                 candidate set stays ambiguous, or the passage figure is not measurable;
        absent   otherwise (no citing claim, a different metric / stage / unit / subject /
                 period, a vetoed entity, or a different value).
    Classification takes the MOST SEVERE outcome achievable over the unknown sides (an
    unknown side may or may not be stated), so uncertainty never downgrades:
        no side stated                       → nothing
        some but not all sides stated        → ``one_sided_conflict``    (major, even disclosed)
        all stated, disagreement undisclosed → ``undisclosed_conflict``  (major)
        all stated and disclosed             → ``acknowledged_conflict`` (minor)
    No figure, unit, entity or citation is ever invented for an unknown side: the result is a
    code and a target only.

Independent path (``independent_conflicts``; does not trust ``synthesis.conflicts``)
    pool      evidence ids cited by persisted claims AND present in the citation snapshot,
              whose row is this job's, the snapshot's task and source, and hash-consistent.
              Uncited rows and search snippets are never used.
    anchor    for each claim c, each pooled row e that c cites, each claim measurement cm
              (claims never inherit a period): M = measurements of e that are
              ``claim_candidate(cm, m)``. |M| = 1 → m; |M| > 1 → only the single m with
              cm.value, else ``ambiguous_anchor``. The survivor passes the stage-noun
              ``entity_vetoed`` check (AFTER the candidate set is fixed). Anchored m is
              ``stated`` iff cm.value == m.value, else relevant-unstated. With NO candidate,
              exactly one measurement of e with cm's value and unit that fails only because
              the CLAIM lacks a subject or period becomes an ``unknown`` anchor (D3); any
              other failure (a different metric, stage, unit, …) anchors nothing.
    pair      anchored measurements of DIFFERENT rows, through the unchanged
              ``measures.compare`` plus the symmetric pair-time entity veto
              (``not_comparable:different_entity``). A pair is left to the synthesis path
              ONLY when one known conflict has distinct sides on exactly these two rows whose
              distinguishing figures contain exactly these two values (D1: measurement level,
              never whole-row suppression).
    classify  as above with the three-valued representation; one issue per target (the most
              severe).

Disclosure (P2)
    A Limitations entry discloses a conflict iff it (1) contains an explicit disagreement cue
    (``conflict*``, ``disagree*``, ``discrepan*``, ``differ``/``differs``/``differed``/
    ``differing``/``difference(s)``, ``inconsisten*``, ``contradict*``, ``mismatch*``,
    ``diverg*``, ``reconcil*``, "do not agree") in a clause that is NOT negated ("the figures
    do not conflict" is not a disclosure; the vague "different" is not a cue), and (2) states
    a value of EVERY side, with the side's unit where it is known. A generic phrase alone
    ("Conflicting evidence: the sources vary") never discloses. Open questions and body
    sentences are never passed here.

Coverage (P8, ``coverage``) records bounded integer counters and a status
(``complete`` / ``partial`` / ``not_applicable``): a clean result with ambiguous, unknown or
unexamined comparisons is ``partial``, never an unqualified "no conflict". Counts are not
probabilities. ``equal`` and ``not_comparable`` produce NOTHING: the absence of a conflict
issue never certifies that the sources agree.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

from proofloom.agents import measures
from proofloom.agents.errors import AgentError
from proofloom.agents.grounding import negated
from proofloom.agents.synthesizer import RESULT_KEY, execution_eligible, validate_synthesis
from proofloom.database.repositories.critic import ClaimRow, EvidenceRow
from proofloom.tools.evidence import passage_hash

if TYPE_CHECKING:
    from proofloom.agents.citations import CitationSnapshot

ONE_SIDED = "one_sided_conflict"
UNDISCLOSED = "undisclosed_conflict"
ACKNOWLEDGED = "acknowledged_conflict"
HASH_MISMATCH = "evidence_hash_mismatch"
# An explicit disagreement cue. "different" alone is vague and does NOT count (P2).
DISCLOSURE_CUE = re.compile(
    r"\b(?:conflict\w*|disagree\w*|discrepan\w*|differ(?:s|ed|ing|ences?)?\b|inconsisten\w*|"
    r"contradict\w*|mismatch\w*|diverg\w*|reconcil\w*)|\bdo(?:es)?\s+not\s+agree\b",
    re.IGNORECASE)
_AGREE_CUE = re.compile(r"\bdo(?:es)?\s+not\s+agree\b", re.IGNORECASE)
_CLAUSE = re.compile(r"[,;:.()]|\b(?:but|while|whereas|although|though|however)\b",
                     re.IGNORECASE)
_UNDECIDABLE = frozenset({"subject_unknown", "period_unknown"})

Represent = Literal["stated", "unknown", "absent"]


def figures(text: str) -> frozenset[Decimal]:
    """Figures of a SOURCE text under the shared grammar (``measures.figures``, D7)."""
    return measures.figures(text, source=True)


@dataclass(frozen=True, slots=True)
class Side:
    evidence_id: uuid.UUID
    distinguishing: frozenset[Decimal]


@dataclass(frozen=True, slots=True)
class KnownConflict:
    task_id: uuid.UUID
    sides: tuple[Side, ...]

    @property
    def target(self) -> str:
        return target_of(s.evidence_id for s in self.sides)


def target_of(evidence_ids: Iterable[uuid.UUID]) -> str:
    ids = ",".join(sorted(str(e) for e in evidence_ids))
    return "conflict:" + hashlib.sha256(ids.encode()).hexdigest()[:12]


def _current_synthesis(summary: Any) -> Any:
    """The task's stored synthesis if it is usable for checks, else None."""
    if not isinstance(summary, Mapping):
        return None
    stored, execution = summary.get(RESULT_KEY), summary.get("execution")
    if not isinstance(stored, Mapping) or not isinstance(execution, int) \
            or isinstance(execution, bool):
        return None
    try:
        synthesis = validate_synthesis(stored, for_execution=execution)
    except AgentError:
        return None
    return synthesis if execution_eligible(synthesis) else None


def conflict_evidence_ids(syntheses: Mapping[uuid.UUID, Any]) -> set[uuid.UUID]:
    """Evidence ids every usable conflict refers to (so the store can load uncited sides)."""
    out: set[uuid.UUID] = set()
    for summary in syntheses.values():
        synthesis = _current_synthesis(summary)
        ref_map = synthesis.ref_map() if synthesis else None
        if ref_map is None:
            continue
        for conflict in synthesis.conflicts:
            out.update(ref_map.resolve(r) for r in conflict.refs)
    return out


def _hash_ok(row: EvidenceRow) -> bool:
    return isinstance(row.passage, str) and passage_hash(row.passage) == row.passage_hash


def scan_known(syntheses: Mapping[uuid.UUID, Any], evidence: Mapping[uuid.UUID, EvidenceRow],
               *, job_id: uuid.UUID) -> tuple[list[KnownConflict], list[tuple[str, str]]]:
    """(material known conflicts, critical issues for hash-inconsistent sides — D6)."""
    found: dict[str, KnownConflict] = {}
    tampered: list[tuple[str, str]] = []
    for task_id in sorted(syntheses, key=str):
        synthesis = _current_synthesis(syntheses[task_id])
        ref_map = synthesis.ref_map() if synthesis else None
        if ref_map is None:
            continue
        for conflict in synthesis.conflicts:
            named = measures.figures(conflict.description, source=True)
            if not named:
                continue                                       # non-numeric: not checked
            sides: list[tuple[uuid.UUID, frozenset[Decimal]]] = []
            for ref in conflict.refs:
                eid = ref_map.resolve(ref)
                row = evidence.get(eid)
                if row is None or row.job_id != job_id or row.task_id != task_id:
                    continue                                   # missing / foreign / cross-task
                if not _hash_ok(row):
                    tampered.append((HASH_MISMATCH, f"evidence:{eid}"))
                    continue                                   # D6: never read altered text
                sides.append((eid, measures.figures(row.passage, source=True)))
            material = []
            for i, (eid, own) in enumerate(sides):
                others = frozenset().union(*(f for j, (_, f) in enumerate(sides) if j != i))
                distinguishing = (own & named) - others
                if distinguishing:
                    material.append(Side(eid, distinguishing))
            if len(material) >= 2:
                known = KnownConflict(task_id, tuple(material))
                found.setdefault(known.target, known)
    return list(found.values()), list(dict.fromkeys(tampered))


def known_conflicts(syntheses: Mapping[uuid.UUID, Any], evidence: Mapping[uuid.UUID, EvidenceRow],
                    *, job_id: uuid.UUID) -> list[KnownConflict]:
    return scan_known(syntheses, evidence, job_id=job_id)[0]


# ====================================================================== representation (D3)


def _claim_lacks(cm: measures.Measurement, reason: str | None) -> bool:
    return (reason == "subject_unknown" and not cm.subjects) or \
        (reason == "period_unknown" and cm.period is None)


def _terms(m: measures.Measurement) -> frozenset[str]:
    return m.descriptor | ({m.entity} if m.entity else frozenset())


def representation(cm: measures.Measurement, m: measures.Measurement) -> Represent:
    """How a claim measurement that FAILED the full alignment represents passage measurement
    ``m`` of the SAME value: ``absent`` if any dimension contradicts (unit, statistic, stage,
    a claim metric term the passage does not have, subject, period, a vetoed stage-noun
    entity); ``unknown`` if nothing contradicts but a dimension is missing on one side (a
    terse claim: "reported 1,240 installations" for "1,240 solar panel installations … in
    2026"); ``stated`` if nothing is missing either."""
    if cm.value != m.value or cm.unit != m.unit or cm.stat != m.stat:
        return "absent"
    # the metric must be consistent: at least one shared descriptor/entity stem, and a counted
    # entity the claim names must be one the passage measurement mentions ("1,240 documents"
    # never represents "1,240 households"; paraphrased verbs such as "rose" are tolerated)
    evidence_terms = _terms(m)
    if not _terms(cm) & evidence_terms or measures.entity_vetoed(cm, m):
        return "absent"
    if cm.entity is not None and cm.entity not in evidence_terms:
        return "absent"
    missing = False
    if cm.stage and m.stage:
        if cm.stage != m.stage:
            return "absent"
    elif cm.stage or m.stage:
        missing = True
    if cm.subjects and m.subjects:
        small, large = sorted((cm.subjects, m.subjects), key=len)
        if not small <= large:
            return "absent"
    elif cm.subjects or m.subjects:
        missing = True
    if cm.period is not None and m.period is not None:
        if cm.period != m.period:
            return "absent"
    elif cm.period is not None or m.period is not None:
        missing = True
    return "unknown" if missing else "stated"


def _align(cm: measures.Measurement, ms: Sequence[measures.Measurement],
           wanted: frozenset[Decimal]) -> Represent:
    """How claim measurement ``cm`` represents a value in ``wanted`` among passage
    measurements ``ms`` (the shared anchoring rule)."""
    if cm.value not in wanted:
        return "absent"
    matched = [m for m in ms if measures.claim_candidate(cm, m) is None]
    if len(matched) > 1:
        exact = [m for m in matched if m.value == cm.value]
        if len(exact) != 1:
            return "unknown" if any(m.value in wanted for m in matched) else "absent"
        matched = exact
    if matched:
        m = matched[0]
        if measures.entity_vetoed(cm, m):
            return "absent"
        return "stated" if m.value == cm.value else "absent"
    same = [m for m in ms if m.value == cm.value and m.unit == cm.unit]
    if not same:
        # the passage figure is not measurable (skipped): alignment cannot be decided
        return "unknown" if cm.value in wanted and not any(m.value == cm.value for m in ms) \
            else "absent"
    best: Represent = "absent"
    for m in same:
        state = representation(cm, m)
        if state == "absent":
            reason = measures.claim_candidate(cm, m)
            if reason in _UNDECIDABLE and _claim_lacks(cm, reason) \
                    and not measures.entity_vetoed(cm, m):
                state = "unknown"
        if _ORDER[state] > _ORDER[best]:
            best = state
    return best


_ORDER = {"stated": 2, "unknown": 1, "absent": 0}


def side_state(side: Side, claims: Iterable[ClaimRow],
               evidence: Mapping[uuid.UUID, EvidenceRow]) -> Represent:
    row = evidence.get(side.evidence_id)
    ms = measures.measurements(row.passage).measurements \
        if row is not None and isinstance(row.passage, str) else []
    best: Represent = "absent"
    for c in claims:
        if side.evidence_id not in c.evidence_ids:
            continue                                   # an uncited side is never represented
        for cm in measures.measurements(c.claim_text, inherit=False).measurements:
            state = _align(cm, ms, side.distinguishing)
            if _ORDER[state] > _ORDER[best]:
                best = state
    return best


def classify_states(states: Sequence[Represent], disclosed: bool) -> str | None:
    """The most severe classification achievable when every ``unknown`` side may or may not
    be stated (D3): uncertainty never downgrades a conflict."""
    n, stated, unknown = len(states), states.count("stated"), states.count("unknown")
    outcomes: set[str | None] = set()
    for k in range(unknown + 1):
        s = stated + k
        if s == 0:
            outcomes.add(None)
        elif s < n:
            outcomes.add(ONE_SIDED)
        else:
            outcomes.add(ACKNOWLEDGED if disclosed else UNDISCLOSED)
    for code in (ONE_SIDED, UNDISCLOSED, ACKNOWLEDGED):
        if code in outcomes:
            return code
    return None


def classify(conflict: KnownConflict, claims: Iterable[ClaimRow], limitations: Sequence[str],
             evidence: Mapping[uuid.UUID, EvidenceRow]) -> str | None:
    claims = list(claims)
    states = [side_state(s, claims, evidence) for s in conflict.sides]
    if not any(s != "absent" for s in states):
        return None
    return classify_states(states, discloses(limitations,
                                             [s.distinguishing for s in conflict.sides]))


# ====================================================================== disclosure (P2)


def _cued(text: str) -> bool:
    """An explicit disagreement cue in a clause that is not negated."""
    for clause in _CLAUSE.split(text):
        if not clause or not DISCLOSURE_CUE.search(clause):
            continue
        if _AGREE_CUE.search(clause):
            if not negated(_AGREE_CUE.sub(" ", clause.lower())):
                return True
            continue
        if not negated(clause.lower()):
            return True
    return False


def discloses(limitations: Sequence[str], sides: Sequence[Iterable[Decimal]],
              units: Sequence[frozenset[str | None] | None] | None = None) -> bool:
    """Some Limitations entry carries a non-negated disagreement cue AND states a value of
    EVERY side (with an allowed unit where ``units`` gives one). Mentioning the numbers alone,
    or a generic cue without them, is not a disclosure."""
    wanted = [frozenset(s) for s in sides]
    for text in limitations:
        if not isinstance(text, str) or not _cued(text):
            continue
        stated = measures.figure_units(text)
        if all(any(v in side and (units is None or units[i] is None or u in units[i])
                   for v, u in stated)
               for i, side in enumerate(wanted)):
            return True
    return False


def conflict_issues(syntheses: Mapping[uuid.UUID, Any], evidence: Mapping[uuid.UUID, EvidenceRow],
                    claims: Sequence[ClaimRow], limitations: Sequence[str], *,
                    job_id: uuid.UUID,
                    known: Sequence[KnownConflict] | None = None) -> list[tuple[str, str]]:
    """(code, target) for every material known conflict the report represents, plus the
    critical issues of hash-inconsistent sides (D6)."""
    if known is None:
        known, tampered = scan_known(syntheses, evidence, job_id=job_id)
    else:
        tampered = []
    out: list[tuple[str, str]] = list(tampered)
    for conflict in known:
        code = classify(conflict, claims, limitations, evidence)
        if code is not None:
            out.append((code, conflict.target))
    return out


# ====================================================================== independent detection

_RANK = {ONE_SIDED: 0, UNDISCLOSED: 1, ACKNOWLEDGED: 2}     # most severe first (majors, then minor)
MAX_FEEDBACK = 8


@dataclass(frozen=True, slots=True)
class PairSide:
    """One side of an independently detected conflict (grounded in a cited, hash-checked
    evidence row; never invented)."""

    evidence_id: uuid.UUID
    task_id: uuid.UUID
    measurement: measures.Measurement
    state: Represent
    claim_ids: tuple[uuid.UUID, ...]


@dataclass(frozen=True, slots=True)
class PairDetail:
    code: str
    target: str
    sides: tuple[PairSide, PairSide]


@dataclass
class Detection:
    """Issues of the independent path, per-reason counts and the conflict pair details (for
    coverage and the structured feedback). Never a signal of agreement."""

    issues: list[tuple[str, str]] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)
    pairs: list[PairDetail] = field(default_factory=list)


@dataclass
class _Anchor:
    m: measures.Measurement
    stated: bool = False
    unknown: bool = False
    aligned: bool = False
    claims: set[uuid.UUID] = field(default_factory=set)

    @property
    def state(self) -> Represent:
        return "stated" if self.stated else "unknown" if self.unknown else "absent"


def _pool(evidence: Mapping[uuid.UUID, EvidenceRow], claims: Sequence[ClaimRow],
          citations: Mapping[str, CitationSnapshot], job_id: uuid.UUID,
          counts: Counter[str]) -> dict[uuid.UUID, EvidenceRow]:
    snaps = {snap.evidence_id: snap for snap in citations.values()}
    pool: dict[uuid.UUID, EvidenceRow] = {}
    for eid in sorted({e for c in claims for e in c.evidence_ids}, key=str):
        snap, row = snaps.get(eid), evidence.get(eid)
        if snap is None or row is None:
            counts["row_missing"] += 1
            continue
        source = getattr(row, "source_id", None)
        if row.job_id != job_id or row.task_id != snap.task_id or (
                source is not None and source != snap.source_id):
            counts["row_foreign"] += 1
            continue
        if not isinstance(row.passage, str) or row.passage_hash != snap.passage_hash \
                or passage_hash(row.passage) != snap.passage_hash:
            counts["row_hash_mismatch"] += 1
            continue
        pool[eid] = row
    return pool


def _handled(known: Sequence[KnownConflict], ea: uuid.UUID, va: Decimal, eb: uuid.UUID,
             vb: Decimal) -> bool:
    """D1: the synthesis path classifies THIS measurement pair — one known conflict has two
    distinct sides on exactly these rows whose distinguishing figures hold these values."""
    for k in known:
        for sa, sb in combinations(k.sides, 2):
            if (sa.evidence_id == ea and va in sa.distinguishing
                    and sb.evidence_id == eb and vb in sb.distinguishing):
                return True
            if (sa.evidence_id == eb and vb in sa.distinguishing
                    and sb.evidence_id == ea and va in sb.distinguishing):
                return True
    return False


def independent_conflicts(evidence: Mapping[uuid.UUID, EvidenceRow], claims: Sequence[ClaimRow],
                          citations: Mapping[str, CitationSnapshot],
                          limitations: Sequence[str], *, job_id: uuid.UUID,
                          known: Iterable[KnownConflict] = ()) -> Detection:
    """Numerical conflicts between claim-aligned measurements of the cited evidence (see the
    module docstring). Pure and defensive: arbitrary text never raises."""
    out = Detection()
    counts = out.counts
    known = list(known)
    pool = _pool(evidence, claims, citations, job_id, counts)
    counts["pooled_rows"] += len(pool)
    extracted: dict[uuid.UUID, list[measures.Measurement]] = {}
    for eid, row in pool.items():
        ex = measures.measurements(row.passage)
        extracted[eid] = ex.measurements
        counts["measurements_extracted"] += len(ex.measurements)
        for reason, n in ex.skipped.items():
            counts[f"skipped_{reason}"] += n
    anchors: dict[tuple[uuid.UUID, int], _Anchor] = {}
    for claim in sorted(claims, key=lambda c: str(c.id)):
        cms = measures.measurements(claim.claim_text, inherit=False).measurements
        counts["claim_measurements"] += len(cms)
        for eid in sorted(claim.evidence_ids & pool.keys(), key=str):
            for cm in cms:
                # the FULL candidate set first; the entity veto applies only afterwards, to
                # the single survivor, so it can never resolve an ambiguous anchor
                matched = [(i, m) for i, m in enumerate(extracted[eid])
                           if measures.claim_candidate(cm, m) is None]
                if len(matched) > 1:
                    matched = [(i, m) for i, m in matched if m.value == cm.value]
                    if len(matched) != 1:
                        counts["ambiguous_anchor"] += 1
                        continue
                if not matched:
                    # D3: a STATED value whose alignment fails only because the claim lacks a
                    # subject or period is an UNKNOWN anchor (never silently "no conflict")
                    unknown = [(i, m) for i, m in enumerate(extracted[eid])
                               if m.value == cm.value and m.unit == cm.unit
                               and (representation(cm, m) != "absent"
                                    or ((r := measures.claim_candidate(cm, m)) in _UNDECIDABLE
                                        and _claim_lacks(cm, r)
                                        and not measures.entity_vetoed(cm, m)))]
                    if len(unknown) == 1:
                        i, m = unknown[0]
                        anchor = anchors.setdefault((eid, i), _Anchor(m))
                        anchor.unknown = True
                        anchor.claims.add(claim.id)
                        counts["unknown_alignment"] += 1
                    elif len(unknown) > 1:
                        counts["ambiguous_anchor"] += 1
                    else:
                        counts["no_candidate"] += 1
                    continue
                i, m = matched[0]
                if measures.entity_vetoed(cm, m):
                    counts["entity_veto"] += 1
                    continue
                anchor = anchors.setdefault((eid, i), _Anchor(m))
                anchor.aligned = True
                anchor.stated = anchor.stated or m.value == cm.value
                anchor.claims.add(claim.id)
    counts["anchored"] += sum(1 for a in anchors.values() if a.aligned)
    counts["anchored_stated"] += sum(1 for a in anchors.values() if a.stated)
    counts["unanchored"] += sum(len(ms) for ms in extracted.values()) - len(anchors)
    best: dict[str, tuple[str, PairDetail]] = {}
    keys = sorted(anchors, key=lambda k: (str(k[0]), k[1]))
    for x, ka in enumerate(keys):
        for kb in keys[x + 1:]:
            if ka[0] == kb[0]:
                continue                                    # pairs need different rows
            a, b = anchors[ka], anchors[kb]
            if _handled(known, ka[0], a.m.value, kb[0], b.m.value):
                counts["synthesis_flagged"] += 1            # that path classifies THIS pair
                continue
            result = measures.compare(a.m, b.m)                 # unchanged
            # stage-noun entity veto at pair time (symmetric): "approved installations" vs
            # "approved applications" count different things. Consulted only for a would-be
            # conflict — the only status it can change — so the other reasons stay compare's.
            if result.status == "conflict" and measures.entity_vetoed(a.m, b.m):
                result = measures.Comparison("not_comparable", "different_entity")
            counts["pairs_compared"] += 1
            counts[result.status if result.reason is None
                   else f"{result.status}:{result.reason}"] += 1
            if result.status != "conflict":
                continue                                    # equal / not comparable: nothing
            states = [a.state, b.state]
            if all(s == "absent" for s in states):
                continue                                    # no side stated → no issue
            disclosed = discloses(limitations, [frozenset({a.m.value}), frozenset({b.m.value})],
                                  [frozenset({a.m.unit}), frozenset({b.m.unit})])
            code = classify_states(states, disclosed)
            if code is None:                                # pragma: no cover - defensive
                continue
            target = target_of((ka[0], kb[0]))
            sides = tuple(PairSide(k[0], pool[k[0]].task_id, x.m, x.state,
                                   tuple(sorted(x.claims, key=str)))
                          for k, x in ((ka, a), (kb, b)))
            detail = PairDetail(code, target, (sides[0], sides[1]))
            if target not in best or _RANK[code] < _RANK[best[target][0]]:
                best[target] = (code, detail)
    out.issues = [(code, target) for target, (code, _) in sorted(best.items())]
    out.pairs = [detail for _, (_, detail) in sorted(best.items())]
    counts["conflicts"] += len(out.issues)
    return out


# ====================================================================== coverage (P8)

COVERAGE_COMPLETE = "complete"
COVERAGE_PARTIAL = "partial"
COVERAGE_NOT_APPLICABLE = "not_applicable"
_UNKNOWN_REASONS = ("subject_unknown", "period_unknown", "stage_unknown", "possibly_rounded")
_COVERAGE_KEYS = (
    "pooled_rows", "measurements_extracted", "claim_measurements", "anchored",
    "anchored_stated", "unknown_alignment", "ambiguous_anchor", "entity_veto", "no_candidate",
    "unanchored", "pairs_compared", "pairs_conflict", "pairs_equal",
    "pairs_not_comparable", "pairs_synthesis_handled", "conflicts_detected",
    "conflicts_disclosed", "conflicts_unrepresented", "known_conflicts",
    "known_sides_unknown", "rows_excluded", "evidence_tampered")


def coverage(detection: Detection, *, known: Sequence[KnownConflict] = (),
             known_states: Sequence[Represent] = (), tampered: int = 0,
             codes: Sequence[str] = ()) -> tuple[dict[str, int], str]:
    """Bounded, metadata-only counters (fixed key set; integers only) and a status. A clean
    review whose comparisons were ambiguous, unknown or never anchored is ``partial``."""
    c = detection.counts
    out = dict.fromkeys(_COVERAGE_KEYS, 0)
    for key in ("pooled_rows", "measurements_extracted", "claim_measurements", "anchored",
                "anchored_stated", "unknown_alignment", "ambiguous_anchor", "entity_veto",
                "no_candidate", "unanchored", "pairs_compared"):
        out[key] = int(c.get(key, 0))
    out["pairs_conflict"] = int(c.get("conflict", 0))
    out["pairs_equal"] = int(c.get("equal", 0))
    out["pairs_not_comparable"] = sum(int(n) for k, n in c.items()
                                      if k.startswith("not_comparable:"))
    for reason in sorted({k.split(":", 1)[1] for k in c if k.startswith("not_comparable:")}):
        out[f"pairs_not_comparable_{reason}"] = int(c[f"not_comparable:{reason}"])
    out["pairs_synthesis_handled"] = int(c.get("synthesis_flagged", 0))
    out["rows_excluded"] = sum(int(c.get(k, 0))
                               for k in ("row_missing", "row_foreign", "row_hash_mismatch"))
    out["known_conflicts"] = len(known)
    out["known_sides_unknown"] = sum(1 for s in known_states if s == "unknown")
    out["evidence_tampered"] = tampered
    conflict_codes = [x for x in codes if x in _RANK]
    out["conflicts_detected"] = len(conflict_codes)
    out["conflicts_disclosed"] = sum(1 for x in conflict_codes if x == ACKNOWLEDGED)
    out["conflicts_unrepresented"] = sum(1 for x in conflict_codes if x != ACKNOWLEDGED)
    for reason in ("year", "range_or_code", "qualified", "negated"):
        out[f"skipped_{reason}"] = int(c.get(f"skipped_{reason}", 0))
    if out["claim_measurements"] == 0 and not known:
        status = COVERAGE_NOT_APPLICABLE
    elif (out["unknown_alignment"] or out["ambiguous_anchor"] or out["no_candidate"]
          or out["known_sides_unknown"] or out["rows_excluded"] or out["evidence_tampered"]
          or any(out.get(f"pairs_not_comparable_{r}", 0) for r in _UNKNOWN_REASONS)
          or (out["claim_measurements"] and not out["pairs_compared"]
              and not out["known_conflicts"] and out["pooled_rows"] > 1)):
        status = COVERAGE_PARTIAL
    else:
        status = COVERAGE_COMPLETE
    return out, status


# ====================================================================== structured feedback (P1)


def _fmt(value: Decimal) -> str:
    text = format(value, ",f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def feedback_items(detection: Detection, citations: Mapping[str, CitationSnapshot],
                   claims: Sequence[ClaimRow]) -> list[dict[str, Any]]:
    """Structured, grounded Critic feedback for the next revision: one item per independently
    detected MAJOR conflict, built ONLY from cited, hash-checked evidence measurements and the
    revision's own citation snapshot (refs and domains). Nothing is invented: no figure,
    citation or evidence reference that the revision does not already hold. Bounded
    (``MAX_FEEDBACK``), ordered by target."""
    snaps = {snap.evidence_id: (ref, snap) for ref, snap in sorted(citations.items())}
    section = {c.id: c.section for c in claims}
    out: list[dict[str, Any]] = []
    for pair in detection.pairs:
        if pair.code == ACKNOWLEDGED:
            continue
        sides = []
        for side in pair.sides:
            ref, snap = snaps.get(side.evidence_id, (None, None))
            if snap is None:
                break                                         # never invent a citation
            m = side.measurement
            sides.append({
                "evidence_id": str(side.evidence_id), "task_id": str(side.task_id),
                "ref": ref, "domain": snap.domain, "value": _fmt(m.value),
                "unit": m.unit, "stat": sorted(m.stat), "stage": sorted(m.stage),
                "entity": m.entity, "descriptor": sorted(m.descriptor),
                "subjects": sorted(m.subjects),
                "period": sorted(m.period) if m.period is not None else None,
                "state": side.state,
                "claim_ids": [str(c) for c in side.claim_ids],
                "sections": sorted({section.get(c) or "" for c in side.claim_ids})})
        if len(sides) != 2:
            continue
        resolvable = pair.code == UNDISCLOSED and all(s["state"] == "stated" for s in sides)
        out.append({
            "code": pair.code, "severity": "major", "target": pair.target, "sides": sides,
            "action": ("disclose_in_limitations" if resolvable
                       else "human_review" if any(s["state"] == "unknown" for s in sides)
                       else "state_both_sides_or_human_review")})
        if len(out) >= MAX_FEEDBACK:
            break
    return out
