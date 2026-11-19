"""Critic reliability remediation, pure functions (no database, model or network).

D7 shared number grammar · D1 measurement-level synthesis skip · D3 three-valued
representation · claim alignment safeguards · P2 disclosure rules · D6 hash-checked sides ·
P8 coverage · P1 structured feedback."""

from __future__ import annotations

import json
import uuid
from decimal import Decimal
from typing import Any

import pytest

from proofloom.agents import measures
from proofloom.agents.conflicts import (
    ACKNOWLEDGED,
    COVERAGE_COMPLETE,
    COVERAGE_NOT_APPLICABLE,
    COVERAGE_PARTIAL,
    ONE_SIDED,
    UNDISCLOSED,
    KnownConflict,
    Side,
    classify_states,
    conflict_issues,
    coverage,
    discloses,
    feedback_items,
    scan_known,
)
from proofloom.agents.refs import TaskRefMap
from proofloom.agents.synthesizer import build_synthesis, draft_schema
from proofloom.database.repositories.critic import ClaimRow, EvidenceRow
from proofloom.tools.evidence import passage_hash
from tests.unit.test_agent_independent_conflicts import JOB, TA, TB, World, issue_codes

D = Decimal


# ====================================================================== D7: one number grammar


@pytest.mark.parametrize(("a", "b"), [
    ("1,240 households", "1240 households"),
    ("2.9 million euros", "2,900,000 euros"),
    ("1 240 heat pumps", "1240 heat pumps"),
    ("1 240 heat pumps", "1240 heat pumps"),               # NBSP
    ("1 240 heat pumps", "1240 heat pumps"),               # narrow NBSP
    ("980.0 installations", "980 installations"),
    ("1.24 thousand", "1,240"),
])
def test_equivalent_representations_parse_to_the_same_value(a: str, b: str) -> None:
    assert [f.value for f in measures.parse_figures(a)] == \
        [f.value for f in measures.parse_figures(b)]


def test_negative_values_keep_their_sign() -> None:
    (neg,) = measures.parse_figures("The balance was -980 units.")
    (pos,) = measures.parse_figures("The balance was 980 units.")
    assert neg.value == D(-980) and pos.value == D(980) and neg.value != pos.value
    assert measures.parse_figures("2024-2025")[0].value == D(2024)   # a range has no sign


@pytest.mark.parametrize("text", ["2,9 units", "9.999.999 units", "1,24 units",
                                  "12,34,567 units"])
def test_malformed_grouping_fails_closed(text: str) -> None:
    assert measures.parse_figures(text) == []
    assert measures.figures(text) == frozenset()


def test_units_and_currencies_are_kept_apart() -> None:
    assert measures.figure_units("21% of households") == {(D(21), "%")}
    assert measures.figure_units("21 households") == {(D(21), None)}
    assert measures.figure_units("€1,240 and $1,240 and £1,240") == {
        (D(1240), "eur"), (D(1240), "usd"), (D(1240), "gbp")}
    assert measures.figure_units("3.5 percent") == {(D("3.5"), "%")}
    # the same number with different units is never the same measurement
    pct = measures.measurements("In 2025, Varnholt reported 21% heat pump uptake.").measurements
    cnt = measures.measurements("In 2025, Varnholt reported 21 heat pump uptake.").measurements
    assert measures.compare(pct[0], cnt[0]).reason == "different_unit"


def test_decimal_and_scale_combinations() -> None:
    assert measures.figures("3.1 million", source=True) == {D("3.1"), D(3_100_000)}
    assert measures.figures("3.1 million", source=False) == {D(3_100_000)}
    assert measures.figures("3.1 billion", source=False) != measures.figures(
        "3.1 million", source=False)
    assert measures.figures("€2.5 thousand", source=False) == {D(2500)}


def test_conflict_paths_use_the_shared_grammar() -> None:
    from proofloom.agents.conflicts import figures
    for text in ("2,9 vs 980", "-980 and 1 240", "3.1 million"):
        assert figures(text) == measures.figures(text, source=True)
    assert figures("2,9 vs 980") == {D(980)}                       # "2,9" is not {2, 9}


# ====================================================================== D1: measurement level

A_ROW = ("In 2025, Varnholt installed 1,240 heat pumps. The council approved 1,500 "
         "applications in 2025.")
B_ROW = ("In 2025, Varnholt installed 980 heat pumps. The office reviewed 1,100 applications "
         "in 2025.")
C_A = "In 2025, Varnholt installed 1,240 heat pumps."
C_B = "In 2025, Varnholt installed 980 heat pumps."


def flagged(w: World, a: str, b: str, va: int, vb: int) -> KnownConflict:
    return KnownConflict(TA, (Side(w.ids[a], frozenset({D(va)})),
                              Side(w.ids[b], frozenset({D(vb)}))))


def test_d1_a_flag_on_application_figures_does_not_hide_the_installation_conflict() -> None:
    w = World({"A": A_ROW, "B": B_ROW})
    claims = ((C_A, ("A",)), (C_B, ("B",)))
    assert issue_codes(w.detect(*claims)) == [UNDISCLOSED]
    d = w.detect(*claims, known=(flagged(w, "A", "B", 1500, 1100),))
    assert issue_codes(d) == [UNDISCLOSED]                         # still compared
    assert d.counts["synthesis_flagged"] == 0 and d.counts["conflict"] == 1


def test_d1_the_exact_flagged_measurement_pair_is_left_to_the_synthesis_path() -> None:
    w = World({"A": A_ROW, "B": B_ROW})
    d = w.detect((C_A, ("A",)), (C_B, ("B",)), known=(flagged(w, "A", "B", 1240, 980),))
    assert d.issues == [] and d.counts["synthesis_flagged"] == 1
    reverse = w.detect((C_A, ("A",)), (C_B, ("B",)), known=(flagged(w, "B", "A", 980, 1240),))
    assert reverse.issues == [] and reverse.counts["synthesis_flagged"] == 1


def test_d1_three_sided_known_conflict_with_an_unflagged_pair_in_two_rows() -> None:
    c_row = "In 2025, Varnholt installed 700 heat pumps. The office reviewed 900 applications."
    w = World({"A": A_ROW, "B": B_ROW, "C": c_row})
    known = KnownConflict(TA, tuple(Side(w.ids[k], frozenset({D(v)}))
                                    for k, v in (("A", 1500), ("B", 1100), ("C", 900))))
    d = w.detect((C_A, ("A",)), (C_B, ("B",)), known=(known,))
    assert issue_codes(d) == [UNDISCLOSED]


# ====================================================================== alignment safeguards


@pytest.mark.parametrize(("a", "b", "expected"), [
    # different entity (stage noun): installations vs applications / approvals
    ("In 2025, Varnholt approved 1,240 heat pump installations.",
     "In 2025, Varnholt approved 980 heat pump applications.", []),
    ("In 2025, Varnholt approved 1,240 heat pump installations.",
     "In 2025, Varnholt issued 980 heat pump approvals.", []),
    # sub-stages within the intent class: a KNOWN limitation (L1, deferred), pinned
    ("In 2025, Varnholt approved 1,240 heat pump applications.",
     "In 2025, Varnholt registered 980 heat pump applications.", [UNDISCLOSED]),
    # households installed vs completed installations: the live pair, comparable
    ("In 2025, 1,240 households in Varnholt installed heat pumps.",
     "In 2025, Varnholt completed 980 heat pump installations.", [UNDISCLOSED]),
    # different stages, metrics, entities (subjects), periods, units
    ("In 2025, Varnholt planned 1,240 heat pump installations.",
     "In 2025, Varnholt completed 980 heat pump installations.", []),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2025, Varnholt trained 980 heat pump installers.", []),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2025, Oberdorf installed 980 heat pumps.", []),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2024, Varnholt installed 980 heat pumps.", []),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2025, Varnholt installed 980 kW of heat pumps.", []),
    # same entity, genuinely comparable
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2025, Varnholt installed 980 heat pumps.", [UNDISCLOSED]),
])
def test_alignment_table_is_symmetric_in_pair_order(a: str, b: str,
                                                    expected: list[str]) -> None:
    forward = World({"A": a, "B": b})
    assert issue_codes(forward.detect((a, ("A",)), (b, ("B",)))) == expected
    backward = World({"A": b, "B": a})
    assert issue_codes(backward.detect((b, ("A",)), (a, ("B",)))) == expected


def test_multiple_candidate_measurements_anchor_only_the_stated_one() -> None:
    a = ("In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt installed 1,100 "
         "heat pumps.")
    w = World({"A": a, "B": C_B})
    assert issue_codes(w.detect((C_A, ("A",)), (C_B, ("B",)))) == [UNDISCLOSED]
    ambiguous = w.detect(("In 2025, Varnholt installed 1,300 heat pumps.", ("A",)),
                         (C_B, ("B",)))
    assert ambiguous.counts["ambiguous_anchor"] == 1


def test_three_conflicting_measurements_give_one_issue_per_pair() -> None:
    c = "In 2025, Varnholt installed 700 heat pumps."
    w = World({"A": C_A, "B": C_B, "C": c})
    d = w.detect((C_A, ("A",)), (C_B, ("B",)), (c, ("C",)))
    assert issue_codes(d) == [UNDISCLOSED] * 3 and len({t for _, t in d.issues}) == 3


# ====================================================================== D3: three values


def test_d3_most_severe_achievable_classification() -> None:
    assert classify_states(["stated", "stated"], False) == UNDISCLOSED
    assert classify_states(["stated", "stated"], True) == ACKNOWLEDGED
    assert classify_states(["stated", "absent"], True) == ONE_SIDED
    assert classify_states(["stated", "unknown"], True) == ONE_SIDED
    assert classify_states(["unknown", "unknown"], True) == ONE_SIDED
    assert classify_states(["absent", "unknown"], True) == ONE_SIDED
    assert classify_states(["absent", "absent"], True) is None
    assert classify_states(["stated", "stated", "unknown"], True) == ONE_SIDED


S1 = ("In its year-end statement, the Varnholt town council reported that 1,240 households "
      "installed a heat pump under the 2025 subsidy programme.")
S2 = ("An audit by the Regional Energy Office counted 980 completed heat pump installations "
      "under Varnholt's 2025 subsidy programme.")
CONFLICT = ("There is a conflict between the number of households that installed a heat pump "
            "(1,240) and the number of completed installations counted by the Regional Energy "
            "Office (980).")
LIMITATION = "Conflicting evidence: " + CONFLICT
ALIGNED_1240 = ("In Varnholt, 1,240 households installed a heat pump under the 2025 subsidy "
                "programme.")
ALIGNED_980 = ("The Regional Energy Office counted 980 completed heat pump installations "
               "under Varnholt's 2025 subsidy programme.")
E1, E2 = uuid.UUID(int=1), uuid.UUID(int=2)
ROWS = {E1: EvidenceRow(E1, JOB, TA, S1, passage_hash(S1)),
        E2: EvidenceRow(E2, JOB, TA, S2, passage_hash(S2))}


def synthesis(conflicts: list[tuple[str, list[str]]]) -> dict[uuid.UUID, Any]:
    refs = TaskRefMap.issue([E1, E2])
    raw = json.dumps({"findings": [], "gaps": [],
                      "conflicts": [{"description": d, "refs": r} for d, r in conflicts]})
    s, _ = build_synthesis(draft_schema(refs.names).model_validate_json(raw), ref_map=refs,
                           for_execution=1, attempt=1, evidence_available=2)
    return {TA: {"execution": 1, "state": "finished", "synthesis": s.to_json()}}


def known_codes(claims: list[tuple[str, uuid.UUID]], limitations: list[str],
                rows: dict[uuid.UUID, EvidenceRow] | None = None) -> list[str]:
    cs = [ClaimRow(uuid.UUID(int=500 + i), "section:1", t, frozenset({e}))
          for i, (t, e) in enumerate(claims)]
    return sorted(c for c, _ in conflict_issues(synthesis([(CONFLICT, ["E1", "E2"])]),
                                                rows or ROWS, cs, limitations, job_id=JOB))


@pytest.mark.parametrize(("claim", "why"), [
    ("In 2025, Varnholt reviewed 1,240 documents.", "same number, different metric"),
    ("In 2025, Oberdorf households installed 1,240 heat pumps.", "same number, other subject"),
])
def test_d3_same_number_unaligned_does_not_represent_a_side(claim: str, why: str) -> None:
    # side 1 is represented only through a claim that is NOT aligned with it
    assert known_codes([(claim, E1), (ALIGNED_980, E2)], [LIMITATION]) == [ONE_SIDED], why


def test_d3_same_number_different_period_is_not_represented() -> None:
    claim = "In Varnholt, 1,240 households installed a heat pump under the 2024 programme."
    assert known_codes([(claim, E1), (ALIGNED_980, E2)], [LIMITATION]) == [ONE_SIDED]


def test_d3_one_side_represented_and_the_other_omitted() -> None:
    assert known_codes([(ALIGNED_1240, E1)], [LIMITATION]) == [ONE_SIDED]


def test_d3_both_represented_undisclosed_and_disclosed() -> None:
    claims = [(ALIGNED_1240, E1), (ALIGNED_980, E2)]
    assert known_codes(claims, []) == [UNDISCLOSED]
    assert known_codes(claims, [LIMITATION]) == [ACKNOWLEDGED]


def test_d3_unknown_alignment_takes_the_most_severe_outcome() -> None:
    # "1,240 households installed heat pumps." lacks the subject and period: UNKNOWN
    claims = [("1,240 households installed heat pumps.", E1), (ALIGNED_980, E2)]
    assert known_codes(claims, [LIMITATION]) == [ONE_SIDED]


def test_d3_multiple_measurements_in_one_passage() -> None:
    s1 = S1 + " The council had approved 1,500 applications in total."
    rows = {**ROWS, E1: EvidenceRow(E1, JOB, TA, s1, passage_hash(s1))}
    approved = "The Varnholt council had approved 1,500 applications in total in 2025."
    assert known_codes([(approved, E1), (ALIGNED_980, E2)], [LIMITATION], rows) == [ONE_SIDED]
    assert known_codes([(ALIGNED_1240, E1), (ALIGNED_980, E2)], [LIMITATION], rows) == \
        [ACKNOWLEDGED]


def test_d3_uncited_side_never_counts_as_represented_or_disclosed() -> None:
    # the 980 side is stated, but by a claim citing ANOTHER row
    assert known_codes([(ALIGNED_1240, E1), (ALIGNED_980, E1)], [LIMITATION]) == [ONE_SIDED]


# ====================================================================== P2: disclosure


@pytest.mark.parametrize(("text", "expected"), [
    (LIMITATION, True),
    ("Sources disagree: 1,240 vs 980 installations.", True),
    ("The sources do not agree: 1,240 vs 980.", True),
    ("Conflicting evidence: the sources vary.", False),             # generic, no figures
    ("1,240 and 980 were reported.", False),                         # figures, no cue
    ("The figures 1,240 and 980 do not conflict.", False),           # negated cue
    ("No discrepancy between 1,240 and 980 was found.", False),      # negated cue
    ("The sources used different methods for 1,240 and 980.", False),  # vague "different"
    ("Conflicting evidence: 1,240 households vs 980 installations differ.", True),
])
def test_disclosure_needs_a_non_negated_cue_and_every_side(text: str, expected: bool) -> None:
    assert discloses([text], [{D(1240)}, {D(980)}]) is expected


def test_disclosure_respects_units_and_needs_every_side() -> None:
    assert not discloses(["Conflicting evidence: 1,240 only."], [{D(1240)}, {D(980)}])
    assert not discloses(["Conflicting evidence: 21% vs 980."], [{D(21)}, {D(980)}],
                         [frozenset({None}), frozenset({None})])
    assert discloses(["Conflicting evidence: 21 vs 980."], [{D(21)}, {D(980)}],
                     [frozenset({None}), frozenset({None})])


# ====================================================================== D6: hash-checked sides


def test_d6_a_tampered_uncited_side_is_critical_and_never_read() -> None:
    tampered = {**ROWS, E2: EvidenceRow(E2, JOB, TA, "Altered text.", passage_hash(S2))}
    known, critical = scan_known(synthesis([(CONFLICT, ["E1", "E2"])]), tampered, job_id=JOB)
    assert known == [] and critical == [("evidence_hash_mismatch", f"evidence:{E2}")]
    codes = known_codes([(ALIGNED_1240, E1)], [LIMITATION], tampered)
    assert codes == ["evidence_hash_mismatch"]


@pytest.mark.parametrize("change", ["job", "task", "missing"])
def test_d6_foreign_or_missing_sides_are_dropped(change: str) -> None:
    rows = dict(ROWS)
    if change == "job":
        rows[E2] = EvidenceRow(E2, uuid.uuid4(), TA, S2, passage_hash(S2))
    elif change == "task":
        rows[E2] = EvidenceRow(E2, JOB, TB, S2, passage_hash(S2))
    else:
        del rows[E2]
    known, critical = scan_known(synthesis([(CONFLICT, ["E1", "E2"])]), rows, job_id=JOB)
    assert known == [] and critical == []


def test_d6_the_independent_pool_rejects_a_snapshot_source_mismatch() -> None:
    w = World({"A": C_A, "B": C_B})
    eid = w.ids["B"]
    row = w.evidence[eid]
    w.evidence[eid] = EvidenceRow(row.id, row.job_id, row.task_id, row.passage,
                                  row.passage_hash, uuid.uuid4())   # another source
    d = w.detect((C_A, ("A",)), (C_B, ("B",)))
    assert d.issues == [] and d.counts["row_foreign"] == 1


# ====================================================================== P8: coverage


def cov(w: World, *specs: tuple[str, tuple[str, ...]]) -> tuple[dict[str, int], str]:
    d = w.detect(*specs)
    return coverage(d, codes=[c for c, _ in d.issues])


def test_coverage_empty_evidence_and_no_measurements() -> None:
    counts, status = cov(World({}))
    assert status == COVERAGE_NOT_APPLICABLE and counts["pooled_rows"] == 0
    w = World({"A": "The programme was popular."})
    counts, status = cov(w, ("The programme was popular.", ("A",)))
    assert status == COVERAGE_NOT_APPLICABLE and counts["claim_measurements"] == 0


def test_coverage_fully_comparable() -> None:
    counts, status = cov(World({"A": C_A, "B": C_B}), (C_A, ("A",)), (C_B, ("B",)))
    assert status == COVERAGE_COMPLETE
    assert counts["pairs_compared"] == 1 and counts["conflicts_detected"] == 1
    assert counts["conflicts_unrepresented"] == 1 and counts["conflicts_disclosed"] == 0
    assert all(isinstance(v, int) for v in counts.values())


def test_coverage_partially_comparable_and_ambiguous_are_partial() -> None:
    _, status = cov(World({"A": C_A, "B": "Varnholt installed 980 heat pumps."}),
                    (C_A, ("A",)), ("Varnholt installed 980 heat pumps.", ("B",)))
    assert status == COVERAGE_PARTIAL                       # period unknown: unexamined
    two = ("In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt installed 1,100 "
           "heat pumps.")
    counts, status = cov(World({"A": two, "B": C_B}),
                         ("In 2025, Varnholt installed 1,300 heat pumps.", ("A",)),
                         (C_B, ("B",)))
    assert status == COVERAGE_PARTIAL and counts["ambiguous_anchor"] == 1


def test_a_clean_but_unexamined_result_is_never_complete() -> None:
    # no conflict issue, but the claims could not be aligned: partial, not clean
    w = World({"A": C_A, "B": C_B})
    d = w.detect(("Heat pumps: 1,240.", ("A",)), ("Heat pumps: 980.", ("B",)))
    counts, status = coverage(d, codes=[c for c, _ in d.issues])
    assert d.issues == [] and status == COVERAGE_PARTIAL and counts["no_candidate"] >= 1


# ====================================================================== P1: structured feedback


def test_feedback_is_grounded_in_cited_snapshot_evidence() -> None:
    w = World({"A": C_A, "B": C_B})
    claims = w.claims((C_A, ("A",)), (C_B, ("B",)))
    d = w.detect((C_A, ("A",)), (C_B, ("B",)))
    (item,) = feedback_items(d, w.citations, claims)
    assert item["code"] == UNDISCLOSED and item["action"] == "disclose_in_limitations"
    values = sorted(s["value"] for s in item["sides"])
    assert values == ["1,240", "980"]
    cited_ids = {str(s.evidence_id) for s in w.citations.values()}
    assert {s["evidence_id"] for s in item["sides"]} <= cited_ids
    assert all(s["ref"] in w.citations for s in item["sides"])
    assert all(s["period"] == ["y2025"] and s["subjects"] == ["varnholt"] for s in item["sides"])


def test_feedback_for_one_sided_and_unknown_is_not_auto_resolvable() -> None:
    w = World({"A": C_A, "B": C_B})
    one = w.detect((C_A, ("A",)),
                   ("In 2025, Varnholt installed 990 heat pumps.", ("B",)))
    (item,) = feedback_items(one, w.citations, w.claims((C_A, ("A",))))
    assert item["code"] == ONE_SIDED and item["action"] == "state_both_sides_or_human_review"
    unk = w.detect(("Heat pumps installed: 1,240.", ("A",)), (C_B, ("B",)))
    for item in feedback_items(unk, w.citations, []):
        assert item["action"] != "disclose_in_limitations"


def test_feedback_never_invents_a_citation() -> None:
    w = World({"A": C_A, "B": C_B}, cited={"A"})                 # B is not in the snapshot
    d = w.detect((C_A, ("A",)), (C_B, ("B",)))
    assert feedback_items(d, w.citations, []) == []


# ====================================================================== D5: pinned stem behaviour


@pytest.mark.parametrize(("noun", "verb", "collide"), [
    ("completions", "completed", True), ("cancellations", "cancelled", True),
    ("rejections", "rejected", True), ("approvals", "approved", False),
    ("registrations", "registered", False), ("applications", "applied", False),
    ("deliveries", "delivered", False)])
def test_stage_noun_stem_collisions_are_pinned(noun: str, verb: str, collide: bool) -> None:
    assert (measures.stem(noun) == measures.stem(verb)) is collide


def test_completions_vs_completed_installations_is_compared_not_vetoed() -> None:
    a = "In 2025, Varnholt reported 1,240 heat pump completions."
    b = "In 2025, Varnholt reported 980 completed heat pump installations."
    (ma,), (mb,) = (measures.measurements(x).measurements for x in (a, b))
    assert not measures.entity_vetoed(ma, mb)


# ====================================================================== terse claims (D3)


@pytest.mark.parametrize(("claim", "state"), [
    ("The council reported 1,240 installations in 2026.", "stated"),       # nothing missing
    ("The council reported 1,240 installations.", "unknown"),              # period missing
    ("The council reported 1,240 installations in 2025.", "absent"),       # period differs
    ("The council reviewed 1,240 documents in 2026.", "absent"),           # other metric
    ("The council reported 1,240 kW in 2026.", "absent"),                  # other unit
])
def test_terse_claim_representation(claim: str, state: str) -> None:
    from proofloom.agents.conflicts import representation
    passage = ("The national solar council reported that 1,240 solar panel installations "
               "reached 22 percent efficiency in 2026.")
    (m,) = [x for x in measures.measurements(passage).measurements if x.value == D(1240)]
    (cm,) = measures.measurements(claim, inherit=False).measurements
    assert representation(cm, m) == state
