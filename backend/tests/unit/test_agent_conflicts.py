"""Deterministic evidence-conflict checks (``agents.conflicts``), pure: figure normalisation,
materiality, side representation, disclosure, unavailable metadata, cross-task / foreign
evidence, multiple conflicts and target stability. Uses the Phase 4.8 live-evaluation
passages and report text verbatim. No database, network or model."""

from __future__ import annotations

import json
import uuid
from decimal import Decimal
from typing import Any

import pytest

from proofloom.agents.conflicts import (
    ACKNOWLEDGED,
    ONE_SIDED,
    UNDISCLOSED,
    KnownConflict,
    conflict_evidence_ids,
    conflict_issues,
    figures,
    known_conflicts,
)
from proofloom.agents.refs import TaskRefMap
from proofloom.agents.synthesizer import build_synthesis, draft_schema
from proofloom.database.repositories.critic import ClaimRow, EvidenceRow
from proofloom.tools.evidence import passage_hash

JOB = uuid.UUID("00000000-0000-4000-8000-0000000000bb")
OTHER_JOB = uuid.UUID("00000000-0000-4000-8000-0000000000ee")
T1 = uuid.UUID("00000000-0000-4000-8000-0000000000c1")
T2 = uuid.UUID("00000000-0000-4000-8000-0000000000c2")
S1, S2, S4, S6, S7 = (uuid.UUID(int=n) for n in (1, 2, 4, 6, 7))

# Phase 4.8 live evaluation (tests/fixtures/agents_live/scenario.json and the run log).
P = {S1: "In its year-end statement, the Varnholt town council reported that 1,240 households "
         "installed a heat pump under the 2025 subsidy programme. The council had approved "
         "1,500 applications in total.",
     S2: "An audit by the Regional Energy Office counted 980 completed heat pump installations "
         "under Varnholt's 2025 subsidy programme. The audit attributed the shortfall against "
         "approved applications to a shortage of certified installers.",
     S4: "The Varnholt allotment society opened 30 new garden plots in the spring of 2025 "
         "after the council released land near the river.",
     S6: "The 2025 heat pump subsidy programme had a budget of 3.1 million euros. Each "
         "approved household could receive a grant of up to 2,500 euros towards the "
         "installation.",
     S7: "According to the council's final accounts, 2.9 million euros of the heat pump "
         "subsidy budget had been paid out to households by December 2025."}
LIVE_CONFLICT = ("There is a conflict between the number of households that installed a heat "
                 "pump (1,240) and the number of completed installations counted by the "
                 "Regional Energy Office (980).")
LIVE_LIMITATION = "Conflicting evidence: " + LIVE_CONFLICT
C_1240 = "In Varnholt, 1,240 households installed a heat pump under the 2025 subsidy programme."
C_980 = ("The Regional Energy Office counted 980 completed heat pump installations under "
         "Varnholt's 2025 subsidy programme.")


def row(eid: uuid.UUID, *, task: uuid.UUID = T1, job: uuid.UUID = JOB,
        passage: str | None = None) -> EvidenceRow:
    text = passage if passage is not None else P[eid]
    return EvidenceRow(eid, job, task, text, passage_hash(text))   # hash-consistent (D6)


EVIDENCE = {S1: row(S1), S2: row(S2), S4: row(S4), S6: row(S6, task=T2), S7: row(S7, task=T2)}


def summary(ids: list[uuid.UUID], conflicts: list[tuple[str, list[str]]], *,
            execution: int = 1, prompt_version: str | None = None) -> dict[str, Any]:
    refs = TaskRefMap.issue(ids)
    raw = json.dumps({"findings": [], "gaps": [],
                      "conflicts": [{"description": d, "refs": r} for d, r in conflicts]})
    kw = {"prompt_version": prompt_version} if prompt_version else {}
    s, _ = build_synthesis(draft_schema(refs.names).model_validate_json(raw), ref_map=refs,
                           for_execution=execution, attempt=1, evidence_available=len(ids),
                           **kw)
    return {"execution": execution, "state": "finished", "synthesis": s.to_json()}


LIVE = {T1: summary([S1, S2, S4], [(LIVE_CONFLICT, ["E1", "E2"])])}


def claim(text: str, *evidence: uuid.UUID) -> ClaimRow:
    return ClaimRow(uuid.uuid4(), "section:1", text, frozenset(evidence))


def issues(claims: list[ClaimRow], limitations: list[str] = (),
           syntheses: dict[uuid.UUID, Any] | None = None,
           evidence: dict[uuid.UUID, EvidenceRow] | None = None) -> list[str]:
    return [code for code, _ in conflict_issues(
        LIVE if syntheses is None else syntheses, EVIDENCE if evidence is None else evidence,
        claims, list(limitations), job_id=JOB)]


# ---------------------------------------------------------------- figures


@pytest.mark.parametrize(("text", "expected"), [
    ("1,240 households", {"1240"}),
    ("1240 households", {"1240"}),
    ("1 240 and 1 240 and 1 240", {"1240"}),
    ("1 240 households and 12 345 678 rows", {"1240", "12345678"}),
    ("in 2025 30 plots", {"2025", "30"}),                         # not one grouped number
    ("2025 140 households", {"2025", "140"}),
    ("2,900,000 euros", {"2900000"}),
    ("980.0 installations", {"980"}),
    ("980 and 980.00", {"980"}),
    ("3.1 million euros", {"3.1", "3100000"}),
    ("2.5 thousand", {"2.5", "2500"}),
    ("12% and 12 percent", {"12"}),
    ("code E3, ref T1-E2 and version v2", set()),
    ("in 2025.", {"2025"}),
    ("", set()),
])
def test_figures_normalise_representations(text: str, expected: set[str]) -> None:
    assert figures(text) == {Decimal(x).normalize() for x in expected}


# ---------------------------------------------------------------- the live scenario


def test_live_scenario_both_sides_stated_and_disclosed_is_acknowledged() -> None:
    (known,) = known_conflicts(LIVE, EVIDENCE, job_id=JOB)
    assert {s.evidence_id for s in known.sides} == {S1, S2}
    assert {s.evidence_id: s.distinguishing for s in known.sides} == {
        S1: {Decimal(1240)}, S2: {Decimal(980)}}                     # 2025 never distinguishes
    assert issues([claim(C_1240, S1), claim(C_980, S2)], [LIVE_LIMITATION]) == [ACKNOWLEDGED]


def test_one_side_stated_is_major_even_when_the_limitations_disclose_it() -> None:
    assert issues([claim(C_1240, S1)], [LIVE_LIMITATION]) == [ONE_SIDED]
    assert issues([claim(C_980, S2)], [LIVE_LIMITATION]) == [ONE_SIDED]
    assert issues([claim(C_1240, S1)]) == [ONE_SIDED]


def test_both_sides_stated_without_disclosure_is_major() -> None:
    assert issues([claim(C_1240, S1), claim(C_980, S2)]) == [UNDISCLOSED]
    # a limitation naming only one figure is not a disclosure of the disagreement
    assert issues([claim(C_1240, S1), claim(C_980, S2)],
                  ["The council reported 1,240 households."]) == [UNDISCLOSED]


def test_neither_side_stated_creates_no_issue() -> None:
    assert issues([claim("The 2025 budget was 3.1 million euros.", S6)], [LIVE_LIMITATION]) == []
    assert issues([], [LIVE_LIMITATION]) == []


def test_citing_a_side_for_an_unrelated_figure_does_not_represent_it() -> None:
    approved = claim("The council had approved 1,500 applications in total.", S1)
    assert issues([approved]) == []
    assert issues([approved, claim(C_980, S2)], [LIVE_LIMITATION]) == [ONE_SIDED]
    # a side's figure stated under the OTHER side's citation does not represent it either
    assert issues([claim("1,240 households installed a heat pump.", S2)]) == []


def test_different_representations_of_the_same_values_still_match() -> None:
    # aligned claims (subject, period, metric) in other number formats: 1240 / 980.0 / 1 240
    claims = [claim("In Varnholt, 1240 households installed a heat pump under the 2025 subsidy "
                    "programme.", S1),
              claim("The Regional Energy Office counted 980.0 completed heat pump installations "
                    "under Varnholt's 2025 subsidy programme.", S2)]
    assert issues(claims, ["Sources disagree: 1 240 vs 980 installations."]) == [ACKNOWLEDGED]


def test_bare_figures_without_alignment_are_unknown_and_escalate() -> None:
    # D3: "1240 households installed heat pumps." has no subject or period, so it cannot be
    # ALIGNED with the 1,240 measurement. A bare figure match no longer represents a side;
    # the undecidable side is UNKNOWN and the most severe achievable outcome is one-sided.
    claims = [claim("1240 households installed heat pumps.", S1),
              claim("The audit counted 980.0 installations.", S2)]
    assert issues(claims, ["Sources disagree: 1 240 vs 980 installations."]) == [ONE_SIDED]


def test_a_conflict_between_equal_values_is_not_material() -> None:
    same = {S1: row(S1, passage="The council counted 1,240 installations in 2025."),
            S2: row(S2, passage="The audit also counted 1240 installations in 2025.")}
    syn = {T1: summary([S1, S2], [("The counts differ (1,240 vs 1240).", ["E1", "E2"])])}
    assert known_conflicts(syn, same, job_id=JOB) == []
    assert issues([claim("1,240 installations.", S1)], syntheses=syn, evidence=same) == []


def test_unrelated_or_shared_numbers_are_not_conflicts() -> None:
    # description names only the shared year; S4 (30 plots) is unrelated to S1's 1,240
    year = {T1: summary([S1, S4], [("Both sources concern 2025.", ["E1", "E2"])])}
    assert known_conflicts(year, EVIDENCE, job_id=JOB) == []
    # a figure in the description that only one side states is not enough (needs two sides)
    one = {T1: summary([S1, S4], [("Council reported 1,240 households.", ["E1", "E2"])])}
    assert known_conflicts(one, EVIDENCE, job_id=JOB) == []
    # figures the description does not name are ignored (1,500 applications)
    (known,) = known_conflicts(LIVE, EVIDENCE, job_id=JOB)
    assert Decimal(1500) not in {f for s in known.sides for f in s.distinguishing}


def test_a_non_numeric_conflict_is_not_checked() -> None:
    syn = {T1: summary([S1, S2], [("The sources disagree on the programme's success.",
                                   ["E1", "E2"])])}
    assert known_conflicts(syn, EVIDENCE, job_id=JOB) == []
    assert conflict_evidence_ids(syn) == {S1, S2}                   # still loaded, harmless


def test_a_side_without_a_distinguishing_figure_is_dropped() -> None:
    third = row(uuid.UUID(int=3), passage="A forum post said 2025 was a busy year.")
    ev = {**EVIDENCE, third.id: third}
    syn = {T1: summary([S1, S2, third.id], [(LIVE_CONFLICT + " A forum agreed in 2025.",
                                            ["E1", "E2", "E3"])])}
    (known,) = known_conflicts(syn, ev, job_id=JOB)
    assert {s.evidence_id for s in known.sides} == {S1, S2}
    assert issues([claim(C_1240, S1), claim(C_980, S2)], [LIVE_LIMITATION],
                  syntheses=syn, evidence=ev) == [ACKNOWLEDGED]


# ---------------------------------------------------------------- unavailable metadata


@pytest.mark.parametrize("bad", [
    {},                                                              # no stored synthesis
    {"execution": 1},
    {"execution": 1, "synthesis": "not a mapping"},
    {"execution": 1, "synthesis": {"format": "proofloom.synthesis.v1"}},   # invalid
    {**LIVE[T1], "execution": 2},                                    # another Stage 5 execution
    {**LIVE[T1], "execution": "1"},
    {**LIVE[T1], "execution": True},
    {k: v for k, v in LIVE[T1].items() if k != "execution"},
    summary([S1, S2], [(LIVE_CONFLICT, ["E1", "E2"])], prompt_version="synthesizer.v1"),
    "not a mapping",
    None,
])
def test_missing_or_malformed_conflict_metadata_creates_no_issue(bad: Any) -> None:
    syn = {T1: bad}
    assert conflict_evidence_ids(syn) == set()
    assert known_conflicts(syn, EVIDENCE, job_id=JOB) == []
    assert issues([claim(C_1240, S1)], syntheses=syn) == []


def test_a_corrupt_ref_map_is_unavailable_metadata() -> None:
    corrupt = json.loads(json.dumps(LIVE[T1]))
    corrupt["synthesis"]["refs"]["E2"] = "not-a-uuid"
    assert issues([claim(C_1240, S1)], syntheses={T1: corrupt}) == []


# ---------------------------------------------------------------- cross-task / foreign


def test_cross_task_foreign_and_missing_evidence_sides_are_dropped() -> None:
    claims = [claim(C_1240, S1)]
    for s2 in (row(S2, task=T2), row(S2, job=OTHER_JOB)):
        ev = {**EVIDENCE, S2: s2}
        assert known_conflicts(LIVE, ev, job_id=JOB) == []
        assert issues(claims, evidence=ev) == []
    missing = {k: v for k, v in EVIDENCE.items() if k != S2}
    assert issues(claims, evidence=missing) == []
    # a synthesis stored under another task id never resolves this task's evidence
    assert issues(claims, syntheses={T2: LIVE[T1]}) == []


# ---------------------------------------------------------------- several conflicts


def test_multiple_conflicts_are_classified_independently_with_distinct_targets() -> None:
    budget = "The budget (3.1 million euros) differs from the amount paid (2.9 million euros)."
    syn = {**LIVE, T2: summary([S6, S7], [(budget, ["E1", "E2"])])}
    claims = [claim(C_1240, S1), claim(C_980, S2),
              claim("The programme had a budget of 3.1 million euros.", S6)]
    found = conflict_issues(syn, EVIDENCE, claims, [LIVE_LIMITATION], job_id=JOB)
    assert sorted(code for code, _ in found) == [ACKNOWLEDGED, ONE_SIDED]
    assert len({target for _, target in found}) == 2


def test_a_conflict_listed_twice_is_one_issue() -> None:
    syn = {T1: summary([S1, S2], [(LIVE_CONFLICT, ["E1", "E2"]),
                                  ("The counts differ: 980 vs 1,240.", ["E2", "E1"])])}
    assert issues([claim(C_1240, S1)], syntheses=syn) == [ONE_SIDED]


def test_targets_are_stable_and_carry_no_text() -> None:
    (a,) = known_conflicts(LIVE, EVIDENCE, job_id=JOB)
    reordered = {T1: summary([S2, S4, S1], [(LIVE_CONFLICT, ["E3", "E1"])])}
    (b,) = known_conflicts(reordered, EVIDENCE, job_id=JOB)
    assert isinstance(a, KnownConflict) and a.target == b.target
    assert a.target.startswith("conflict:") and len(a.target) == len("conflict:") + 12
    assert "1240" not in a.target and str(S1) not in a.target
