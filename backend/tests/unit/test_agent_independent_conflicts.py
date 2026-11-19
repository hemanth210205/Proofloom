"""Independent numerical-conflict detection (Phase 4.8 correction, plan r3). Offline.

The live synthesizer.v3 run returned ``conflicts=[]`` for S1 (1,240 households installed) vs
S2 (980 completed installations); the Critic approved with score 100. These tests cover
``agents.measures`` (extraction / comparability), ``conflicts.independent_conflicts``
(claim-aligned anchoring and pairing over the CITED evidence) and the real Critic over the
in-memory database with the verbatim live report claims. No database, network or Ollama."""

from __future__ import annotations

import hashlib
import json
import uuid
from decimal import Decimal
from typing import Any

import pytest

from proofloom.agents import critic, measures
from proofloom.agents.citations import CitationSnapshot, Provenance
from proofloom.agents.conflicts import (
    ACKNOWLEDGED,
    ONE_SIDED,
    UNDISCLOSED,
    Detection,
    KnownConflict,
    Side,
    independent_conflicts,
)
from proofloom.agents.critic import CriticDeps, CriticDomain, CriticInput, SqlCriticStore
from proofloom.agents.decide import Decision
from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.refs import TaskRefMap
from proofloom.agents.render import Draft, Section, Sentence, cited_refs
from proofloom.agents.sql_store import (
    WRITER_RESULT_KEY,
    CitedEvidence,
    SqlAgentStore,
    WriterCommit,
    WriterDomain,
)
from proofloom.agents.store import Execution, RunOutcome
from proofloom.agents.synthesizer import build_synthesis
from proofloom.agents.synthesizer import draft_schema as synth_schema
from proofloom.core.config import AgentSettings, Settings
from proofloom.database.models.enums import ReportStatus, TaskStatus
from proofloom.database.repositories.critic import ClaimRow, EvidenceRow
from proofloom.tools.evidence import passage_hash
from tests.unit.agents_fakes import llm_service, llm_settings
from tests.unit.agents_sql_fakes import (
    FakeDB,
    FakeSessionFactory,
    install,
    install_critic,
    seed_binding,
)

# ---------------------------------------------------------------- the live passages (verbatim)

S1 = ("In its year-end statement, the Varnholt town council reported that 1,240 households "
      "installed a heat pump under the 2025 subsidy programme. The council had approved 1,500 "
      "applications in total.")
S2 = ("An audit by the Regional Energy Office counted 980 completed heat pump installations "
      "under Varnholt's 2025 subsidy programme. The audit attributed the shortfall against "
      "approved applications to a shortage of certified installers.")
S6 = ("The 2025 heat pump subsidy programme had a budget of 3.1 million euros. Each approved "
      "household could receive a grant of up to 2,500 euros towards the installation.")
S7 = ("According to the council's final accounts, 2.9 million euros of the heat pump subsidy "
      "budget had been paid out to households by December 2025.")
# the live report's claims, verbatim
L1 = ("The Varnholt 2025 heat pump subsidy programme saw 1,240 households install heat pumps, "
      "according to the town council's year-end statement.")
L2 = ("The Regional Energy Office audit found 980 completed heat pump installations under the "
      "Varnholt 2025 subsidy programme.")
L3 = ("According to the Varnholt town council's year-end statement, 1,240 households installed "
      "a heat pump under the 2025 subsidy programme.")
L4 = ("The Regional Energy Office audit counted 980 completed heat pump installations under "
      "Varnholt's 2025 subsidy programme.")
L5 = "The Varnholt 2025 heat pump subsidy programme had a budget of 3.1 million euros."
L6 = ("2.9 million euros of the heat pump subsidy budget had been paid out to households by "
      "December 2025.")
L7 = ("Each approved household could receive a grant of up to 2,500 euros towards the "
      "installation of a heat pump.")
LIVE_OPEN_QUESTIONS = (
    "The exact number of households that received the subsidy is not explicitly stated in the "
    "evidence.",
    "The discrepancy between the 1,240 reported installations and the 980 counted by the "
    "Regional Energy Office is not clarified in the evidence.",
    "The reason for the shortfall in installations is not provided in the evidence.",
)
CUE_LIMITATION = ("Conflicting evidence: the council reports 1,240 households installed, the "
                  "Regional Energy Office counted 980 completed installations.")

JOB = uuid.UUID("00000000-0000-4000-8000-0000000000bb")
TA = uuid.UUID("00000000-0000-4000-8000-0000000000c1")
TB = uuid.UUID("00000000-0000-4000-8000-0000000000c2")


# ====================================================================== pure helpers


def snapshot(eid: uuid.UUID, task: uuid.UUID, passage: str) -> CitationSnapshot:
    return CitationSnapshot(eid, task, uuid.uuid4(), passage_hash(passage), None, None,
                            "https://x.example/r", None, "x.example", None, None, None,
                            Provenance.UNKNOWN)


class World:
    """Evidence rows (all of JOB / TA unless overridden), their citation snapshots, claims."""

    def __init__(self, passages: dict[str, str], tasks: dict[str, uuid.UUID] | None = None,
                 cited: set[str] | None = None) -> None:
        tasks = tasks or {}
        self.ids = {k: uuid.UUID(int=n) for n, k in enumerate(passages, start=1)}
        self.evidence = {self.ids[k]: EvidenceRow(self.ids[k], JOB, tasks.get(k, TA), p,
                                                  passage_hash(p))
                         for k, p in passages.items()}
        self.citations = {k: snapshot(self.ids[k], tasks.get(k, TA), p)
                          for k, p in passages.items() if cited is None or k in cited}

    def claims(self, *specs: tuple[str, tuple[str, ...]]) -> list[ClaimRow]:
        return [ClaimRow(uuid.UUID(int=1000 + n), "section:1", text,
                         frozenset(self.ids[r] for r in refs))
                for n, (text, refs) in enumerate(specs)]

    def detect(self, *specs: tuple[str, tuple[str, ...]], limitations: tuple[str, ...] = (),
               known: tuple[KnownConflict, ...] = ()) -> Detection:
        return independent_conflicts(self.evidence, self.claims(*specs), self.citations,
                                     limitations, job_id=JOB, known=known)


def issue_codes(d: Detection) -> list[str]:
    return sorted(code for code, _ in d.issues)


def only(text: str, *, inherit: bool = True) -> measures.Measurement:
    (m,) = measures.measurements(text, inherit=inherit).measurements
    return m


LIVE = World({"S1": S1, "S2": S2})


# ====================================================================== required cases


def test_1_live_pair_is_detected_without_synthesis_conflicts() -> None:
    d = LIVE.detect((L1, ("S1",)), (L2, ("S2",)))
    assert issue_codes(d) == [UNDISCLOSED]
    (_, target) = d.issues[0]
    assert target.startswith("conflict:")
    assert d.counts["conflict"] == 1
    assert d.counts["unanchored"] == 1                           # S1's 1,500 applications


def test_1b_the_live_hand_check_holds() -> None:
    a = next(m for m in measures.measurements(S1).measurements if m.value == 1240)
    (b,) = measures.measurements(S2).measurements
    assert a.stage == {"completion"} and a.subjects == {"varnholt"}
    assert a.period == {"y2025"} and a.period_source == "explicit"
    assert a.descriptor == {"household", "install", "heat", "pump"}
    assert b.stage == {"completion"} and b.subjects == {"regional", "energy", "office", "varnholt"}
    assert b.descriptor == {"complet", "heat", "pump", "install"}
    assert measures.compare(a, b).status == "conflict"
    cm = only(L1, inherit=False)
    assert cm.descriptor == {"programm", "subsidi", "household", "install", "heat", "pump"}
    assert measures.context_match(cm, a) is None


def test_3_one_figure_stated_with_both_cited_is_one_sided() -> None:
    d = LIVE.detect((L3, ("S1", "S2")))                          # 980 relevant, unstated
    assert issue_codes(d) == [ONE_SIDED]


def test_4_both_stated_without_disclosure_is_undisclosed() -> None:
    d = LIVE.detect((L3, ("S1",)), (L4, ("S2",)))
    assert issue_codes(d) == [UNDISCLOSED]


def test_5_both_stated_and_disclosed_with_a_cue_is_acknowledged() -> None:
    d = LIVE.detect((L3, ("S1",)), (L4, ("S2",)), limitations=(CUE_LIMITATION,))
    assert issue_codes(d) == [ACKNOWLEDGED]


def test_6_cue_less_limitation_is_not_a_disclosure() -> None:
    d = LIVE.detect((L3, ("S1",)), (L4, ("S2",)), limitations=("1,240; 980",))
    assert issue_codes(d) == [UNDISCLOSED]
    one = LIVE.detect((L3, ("S1",)), (L4, ("S2",)),
                      limitations=("Conflicting evidence about 1,240 households.",))
    assert issue_codes(one) == [UNDISCLOSED]                    # must state EVERY side


def test_7_different_metrics_do_not_conflict() -> None:
    w = World({"A": "In 2025, Varnholt installed 1,240 heat pumps.",
               "B": "In 2025, Varnholt sold 980 electric bicycles."})
    d = w.detect(("In 2025, Varnholt installed 1,240 heat pumps.", ("A",)),
                 ("In 2025, Varnholt sold 980 electric bicycles.", ("B",)))
    assert d.issues == [] and d.counts["conflict"] == 0


@pytest.mark.parametrize(("a", "b", "reason"), [
    ("In 2025, Varnholt's heat pumps used 1,240 kWh of grid electricity.",
     "In 2025, Varnholt's heat pumps used 980 MWh of grid electricity.", "different_unit"),
    ("In 2025, heat pump adoption in Varnholt rose by 12 percent.",
     "In 2025, heat pump adoption in Varnholt rose by 9 percentage points.", "different_unit"),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2024, Varnholt installed 980 heat pumps.", "different_period"),
])
def test_8_units_and_years_differ(a: str, b: str, reason: str) -> None:
    w = World({"A": a, "B": b})
    d = w.detect((a, ("A",)), (b, ("B",)))
    assert d.issues == [] and d.counts[f"not_comparable:{reason}"] == 1


def test_8_an_approximation_qualifier_measures_nothing() -> None:
    b = "In 2025, Varnholt installed about 980 heat pumps."
    w = World({"A": "In 2025, Varnholt installed 1,240 heat pumps.", "B": b})
    d = w.detect(("In 2025, Varnholt installed 1,240 heat pumps.", ("A",)), (b, ("B",)))
    assert d.issues == [] and d.counts["skipped_qualified"] == 1


def test_9_uncited_evidence_is_never_in_the_pool() -> None:
    d = LIVE.detect((L3, ("S1",)))                              # S2 present, never cited
    assert d.issues == []
    w = World({"S1": S1, "S2": S2}, cited={"S1"})               # S2 cited, not in snapshot
    assert w.detect((L3, ("S1", "S2")), (L4, ("S2",))).issues == []


@pytest.mark.parametrize("kind", ["job", "task", "row_hash", "snap_hash", "passage"])
def test_10_foreign_or_tampered_evidence_is_skipped(kind: str) -> None:
    w = World({"S1": S1, "S2": S2})
    eid = w.ids["S2"]
    row = w.evidence[eid]
    if kind == "job":
        w.evidence[eid] = EvidenceRow(eid, uuid.uuid4(), row.task_id, row.passage,
                                      row.passage_hash)
    elif kind == "task":
        w.evidence[eid] = EvidenceRow(eid, JOB, TB, row.passage, row.passage_hash)
    elif kind == "row_hash":
        w.evidence[eid] = EvidenceRow(eid, JOB, TA, row.passage, "0" * 64)
    elif kind == "snap_hash":
        snap = w.citations["S2"]
        w.citations["S2"] = snapshot(eid, TA, "something else")
        assert w.citations["S2"].passage_hash != snap.passage_hash
    else:                                                        # passage edited, hash kept
        w.evidence[eid] = EvidenceRow(eid, JOB, TA, row.passage.replace("980", "1,240"),
                                      row.passage_hash)
    d = w.detect((L3, ("S1",)), (L4, ("S2",)))
    assert d.issues == []
    assert d.counts["row_foreign"] + d.counts["row_hash_mismatch"] == 1


@pytest.mark.parametrize("passage", ["", "   ", "\x00\x01 ;;; ((", "No figures here at all.",
                                     "1,2,3,4,5,6 ---- //// 9.9.9 2,9 €€€ %%%",
                                     "Varnholt " * 500 + "1,240."])
def test_11_degenerate_passages_never_raise(passage: str) -> None:
    w = World({"S1": S1, "X": passage})
    d = w.detect((L3, ("S1",)), (L4, ("X",)), ("Totally 12,34 kWh %.", ("X",)))
    assert d.issues == []


def test_11_missing_row_never_raises() -> None:
    w = World({"S1": S1, "S2": S2})
    del w.evidence[w.ids["S2"]]
    d = w.detect((L3, ("S1",)), (L4, ("S2",)))
    assert d.issues == [] and d.counts["row_missing"] == 1


def test_12_a_synthesis_flagged_pair_is_left_to_the_known_path() -> None:
    known = KnownConflict(TA, (Side(LIVE.ids["S1"], frozenset({Decimal(1240)})),
                               Side(LIVE.ids["S2"], frozenset({Decimal(980)}))))
    d = LIVE.detect((L3, ("S1",)), (L4, ("S2",)), known=(known,))
    assert d.issues == [] and d.counts["synthesis_flagged"] == 1


def test_the_target_is_stable_and_shared_with_the_known_path() -> None:
    known = KnownConflict(TA, (Side(LIVE.ids["S1"], frozenset()),
                               Side(LIVE.ids["S2"], frozenset())))
    d = LIVE.detect((L3, ("S1",)), (L4, ("S2",)))
    assert [t for _, t in d.issues] == [known.target]
    again = LIVE.detect((L4, ("S2",)), (L3, ("S1",)))
    assert again.issues == d.issues


# ====================================================================== adversarial: stage


@pytest.mark.parametrize(("a", "b", "reason"), [
    ("1,240 heat pump installations were approved in Varnholt in 2025.",
     "980 heat pump installations were completed in Varnholt in 2025.", "different_stage"),
    ("In 2025, Varnholt planned 1,240 heat pump installations.",
     "In 2025, Varnholt installed 980 heat pumps.", "different_stage"),
    ("In 2025, Varnholt received 1,240 heat pump applications.",
     "In 2025, Varnholt completed 980 heat pump installations.", "different_stage"),
    ("In 2025, Varnholt counted 1,240 heat pump installations.",
     "In 2025, Varnholt completed 980 heat pump installations.", "stage_unknown"),
])
def test_similar_wording_different_measurement(a: str, b: str, reason: str) -> None:
    w = World({"A": a, "B": b})
    d = w.detect((a, ("A", "B")), (b, ("A", "B")))
    assert d.issues == []
    assert d.counts[f"not_comparable:{reason}"] >= 1 or d.counts["unanchored"] >= 1
    assert measures.compare(only(a), only(b)).reason == reason


# ====================================================================== adversarial: subjects


def test_an_organisation_named_in_another_sentence_is_not_the_subject() -> None:
    b = ("The Regional Energy Office published an audit. It found 980 completed heat pump "
         "installations in 2025.")
    assert next(m for m in measures.measurements(b).measurements).subjects == frozenset()
    a = "The Regional Energy Office counted 1,240 completed heat pump installations in 2025."
    assert measures.compare(only(a), measures.measurements(b).measurements[0]).reason \
        == "subject_unknown"
    w = World({"A": a, "B": b})
    assert w.detect((a, ("A",)), ("It found 980 completed heat pump installations in 2025.",
                                  ("B",))).issues == []


def test_a_shared_office_with_different_towns_is_a_different_subject() -> None:
    a = ("The Regional Energy Office counted 1,240 completed heat pump installations in "
         "Brindle in 2025.")
    b = ("The Regional Energy Office counted 980 completed heat pump installations in "
         "Varnholt in 2025.")
    assert measures.compare(only(a), only(b)).reason == "different_subject"
    w = World({"A": a, "B": b})
    d = w.detect((a, ("A",)), (b, ("B",)))
    assert d.issues == [] and d.counts["not_comparable:different_subject"] == 1


# ====================================================================== adversarial: period

BASE = "Installers in Varnholt completed {n} heat pump installations{p}."


@pytest.mark.parametrize(("pa", "pb", "reason"), [
    (" in 2025", " in 2024", "different_period"),
    (" in 2025", " in December 2025", "different_period"),
    ("", "", "period_unknown"),
])
def test_period_context(pa: str, pb: str, reason: str) -> None:
    a, b = BASE.format(n="1,240", p=pa), BASE.format(n="980", p=pb)
    assert measures.compare(only(a), only(b)).reason == reason


def test_a_year_only_in_other_sentences_with_two_years_is_unresolved() -> None:
    b = "The programme began in 2024. It ended in 2025. " + BASE.format(n="980", p="")
    m = measures.measurements(b).measurements[0]
    assert m.period is None and m.period_source == "unresolved"
    a = BASE.format(n="1,240", p=" in 2025")
    assert measures.compare(only(a), m).reason == "period_unknown"


def test_a_single_year_passage_is_inherited_and_accepted() -> None:
    a = "The Varnholt programme ran in 2025. " + BASE.format(n="1,240", p="")
    b = BASE.format(n="980", p=" in 2025")
    ma = measures.measurements(a).measurements[0]
    assert ma.period == {"y2025"} and ma.period_source == "inherited"
    w = World({"A": a, "B": b})
    d = w.detect((BASE.format(n="1,240", p=" in 2025"), ("A",)), (b, ("B",)))
    assert issue_codes(d) == [UNDISCLOSED]


def test_a_claim_never_inherits_a_period() -> None:
    claim = "The Varnholt programme ran in 2025. " + BASE.format(n="1,240", p="")
    (m,) = measures.measurements(claim, inherit=False).measurements
    assert m.period is None


# ====================================================================== adversarial: alignment


def test_users_example_applications_claim_does_not_anchor_installations() -> None:
    a = ("1,240 heat pumps installed in Varnholt in 2025. 1,500 applications received in "
         "Varnholt in 2025.")
    b = "980 heat pumps completed in Varnholt in 2025."
    w = World({"A": a, "B": b})
    d = w.detect(("1,500 applications were received in Varnholt in 2025.", ("A",)),
                 ("980 heat pumps were completed in Varnholt in 2025.", ("B",)))
    assert d.issues == []
    assert d.counts["unanchored"] == 1                           # A's 1,240
    assert d.counts["not_comparable:different_stage"] == 1       # 1,500 vs 980 compared only


def test_an_unrelated_same_stage_figure_in_the_cited_passage_triggers_nothing() -> None:
    a = ("1,240 heat pumps were installed in Varnholt in 2025. 310 solar panels were installed "
         "in Varnholt in 2025.")
    b = "980 heat pumps were installed in Varnholt in 2025."
    w = World({"A": a, "B": b})
    d = w.detect(("1,240 heat pumps were installed in Varnholt in 2025.", ("A",)), (b, ("B",)))
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["conflict"] == 1
    assert d.counts["unanchored"] == 1                           # the 310 solar panels


@pytest.mark.parametrize("claim", ["Varnholt runs a heat pump subsidy programme.",
                                   "In 2025, Varnholt sold 75 electric bicycles."])
def test_a_passage_cited_only_for_an_unrelated_claim_is_not_one_sided(claim: str) -> None:
    w = World({"A": "In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt sold 75 "
                    "electric bicycles.",
               "B": "In 2025, Varnholt installed 980 heat pumps."})
    d = w.detect((claim, ("A",)), ("In 2025, Varnholt installed 980 heat pumps.", ("B",)))
    assert d.issues == []


def test_several_claims_on_one_multi_figure_passage_anchor_their_own_figures() -> None:
    a = "In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt approved 1,500 grants."
    b = "In 2025, Varnholt installed 980 heat pumps."
    w = World({"A": a, "B": b})
    d = w.detect(("In 2025, Varnholt installed 1,240 heat pumps.", ("A",)),
                 ("In 2025, Varnholt approved 1,500 grants.", ("A",)),
                 (b, ("B",)))
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["conflict"] == 1
    assert d.counts["unanchored"] == 0
    assert d.counts["not_comparable:different_stage"] == 1       # 1,500 vs 980


def test_an_ambiguous_anchor_anchors_nothing() -> None:
    a = ("In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt installed 1,100 heat "
         "pumps.")
    b = "In 2025, Varnholt installed 980 heat pumps."
    w = World({"A": a, "B": b})
    d = w.detect((b, ("A", "B")))                                 # states neither A figure
    assert d.issues == [] and d.counts["ambiguous_anchor"] == 1


def test_an_ambiguous_passage_still_anchors_the_stated_value() -> None:
    a = ("In 2025, Varnholt installed 1,240 heat pumps. In 2025, Varnholt installed 1,100 heat "
         "pumps.")
    b = "In 2025, Varnholt installed 980 heat pumps."
    w = World({"A": a, "B": b})
    d = w.detect(("In 2025, Varnholt installed 1,240 heat pumps.", ("A",)), (b, ("B",)))
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["conflict"] == 1


@pytest.mark.parametrize("claim", ["In Varnholt, 1,240 households installed a heat pump.",
                                   "In 2025, 1,240 households installed a heat pump."])
def test_a_claim_without_period_or_subject_is_unknown_and_escalates(claim: str) -> None:
    # D3: the claim states 1,240 but lacks the period or subject needed to ALIGN it. That is
    # not proof of agreement: the 1,240 measurement becomes an UNKNOWN anchor, and the most
    # severe achievable outcome against the stated 980 is one-sided (major).
    d = LIVE.detect((claim, ("S1", "S2")), (L4, ("S2",)))
    assert issue_codes(d) == [ONE_SIDED]
    assert d.counts["unknown_alignment"] == 1 and d.counts["anchored_stated"] == 1


def test_one_sided_via_relevance() -> None:
    assert issue_codes(LIVE.detect((L3, ("S1", "S2")))) == [ONE_SIDED]
    # The verbose live claim L1 ("programme", "subsidy" next to the figure) is still too far
    # from S2's 980 for the unchanged Jaccard rule (3/7 < 0.5) ...
    s2_980 = measures.measurements(S2).measurements[0]
    cm = only(L1, inherit=False)
    assert measures.context_match(cm, s2_980) == "different_metric"
    # ... but the claim fallback establishes the metric identity: same unit / stat, same
    # non-empty stage {completion}, S2's counted entity "install" is named by the claim, S2's
    # core {heat, pump, install} ⊆ the claim's stems, subject {varnholt} ⊆ S2's, period
    # {2025} = {2025}. L1 cites S2 and states 1,240, which S2's 980 contradicts, so the report
    # states one side of a real disagreement: one-sided (major) is correct. (Before: no issue,
    # a documented false negative.)
    assert measures.claim_match(cm, s2_980) is None
    assert issue_codes(LIVE.detect((L1, ("S1", "S2")))) == [ONE_SIDED]


# ====================================================================== several figures


def test_a_live_passage_with_two_figures_pairs_only_the_comparable_one() -> None:
    d = LIVE.detect((L1, ("S1",)), (L2, ("S2",)),
                    ("The council had approved 1,500 applications in total.", ("S1",)))
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["conflict"] == 1


def test_two_figures_of_one_row_are_never_paired() -> None:
    a = ("In 2025, Varnholt installed 1,240 heat pumps. Later in 2025, Varnholt installed 980 "
         "heat pumps.")
    w = World({"A": a})
    d = w.detect(("In 2025, Varnholt installed 1,240 heat pumps.", ("A",)),
                 ("Later in 2025, Varnholt installed 980 heat pumps.", ("A",)))
    assert d.issues == [] and sum(d.counts[k] for k in d.counts if ":" in k or k in
                                  ("conflict", "equal")) == 0


def test_three_sources_are_classified_pairwise() -> None:
    texts = {k: f"In 2025, Varnholt installed {n} heat pumps."
             for k, n in (("A", "1,240"), ("B", "980"), ("C", "1,100"))}
    w = World(texts, tasks={"C": TB})                             # C from another task
    for k in texts:
        w.citations[k] = snapshot(w.ids[k], TB if k == "C" else TA, texts[k])
    d = w.detect(*((t, (k,)) for k, t in texts.items()))
    assert issue_codes(d) == [UNDISCLOSED] * 3
    lim = "Conflicting evidence: 1,240 against 980 installations."
    d = w.detect(*((t, (k,)) for k, t in texts.items()), limitations=(lim,))
    assert issue_codes(d) == sorted([ACKNOWLEDGED, UNDISCLOSED, UNDISCLOSED])


# ====================================================================== not agreement


def test_equal_and_not_comparable_pairs_yield_nothing() -> None:
    same = "In 2025, Varnholt installed 980 heat pumps."
    w = World({"A": same, "B": same})
    d = w.detect((same, ("A",)), (same, ("B",)))
    assert d.issues == [] and d.counts["equal"] == 1
    w = World({"A": same, "B": "In 2024, Varnholt installed 980 heat pumps."})
    d = w.detect((same, ("A",)), ("In 2024, Varnholt installed 980 heat pumps.", ("B",)))
    assert d.issues == [] and d.counts["not_comparable:different_period"] == 1
    assert not any(word in key for key in d.counts for word in ("agree", "consistent"))


# ====================================================================== claim alignment: identity

VERBOSE = "The Varnholt 2025 heat pump programme saw 1,240 households install heat pumps."
APPROVED_INSTALLS = "In 2025, Varnholt approved 1,240 heat pump installations."


def first(text: str, value: int | None = None) -> measures.Measurement:
    ms = measures.measurements(text).measurements
    return ms[0] if value is None else next(m for m in ms if m.value == value)


@pytest.mark.parametrize(("text", "value", "entity"), [
    (S1, 1240, "household"), (S1, 1500, "applic"), (S2, 980, "install"), (L1, 1240, "household"),
    ("In 2025, Varnholt installed 980 heat pumps.", 980, "pump"),
    ("In 2025, Varnholt issued 980 heat pump approvals.", 980, "approval"),
    ("In 2025, Varnholt paid out 2.9 million euros.", 2_900_000, None),
    ("In 2025, households waited an average of 14 weeks.", 14, None),
])
def test_counted_entity(text: str, value: int, entity: str | None) -> None:
    assert first(text, value).entity == entity


def test_context_match_and_compare_are_unchanged_by_the_entity_field() -> None:
    cm, s2 = only(L1, inherit=False), first(S2)
    assert measures.context_match(cm, s2) == "different_metric"     # threshold unchanged
    a, b = first(APPROVED_INSTALLS), first("In 2025, Varnholt approved 980 heat pump "
                                            "applications.")
    assert measures.compare(a, b).status == "conflict"   # evidence pairing: no entity veto


@pytest.mark.parametrize(("claim", "evidence", "today", "proposed"), [
    # verbose claims and paraphrases that state the same metric
    (L1, S2, "different_metric", None),
    ("Under the Varnholt 2025 heat pump subsidy programme, residents installed 1,240 heat "
     "pumps in their homes.", S2, None, None),
    ("In 2025, Varnholt households completed 1,240 heat pump installs under the subsidy "
     "programme.", S2, None, None),
    ("In 2025, Varnholt installed 1,240 heat pumps.",
     "In 2025, 980 households in Varnholt installed heat pumps.", None, None),
    # verbose claims that differ on another rule: the fallback re-checks every rule
    ("The Brindle 2025 heat pump subsidy programme saw 1,240 households install heat pumps.",
     S2, "different_metric", "different_subject"),
    ("The Varnholt 2024 heat pump subsidy programme saw 1,240 households install heat pumps.",
     S2, "different_metric", "different_period"),
    ("The Varnholt 2025 heat pump subsidy programme saw 12 percent of households install heat "
     "pumps.", S2, "different_unit", "different_unit"),
    ("The Varnholt 2025 heat pump subsidy programme approved 1,240 household applications for "
     "heat pumps.", S2, "different_stage", "different_stage"),
    ("The Varnholt 2025 programme saw 1,240 households install solar panels.", S2,
     "different_metric", "different_metric"),
    (VERBOSE, "In 2025, Varnholt serviced 980 heat pumps.", "stage_unknown", "stage_unknown"),
    # stage and entity distinctions
    ("In 2025, Varnholt received 1,240 heat pump applications.",
     "In 2025, Varnholt installed 980 heat pumps.", "different_stage", "different_stage"),
    ("1,240 heat pump installations were approved in Varnholt in 2025.",
     "980 heat pump installations were completed in Varnholt in 2025.", "different_stage",
     "different_stage"),
    (APPROVED_INSTALLS, "In 2025, Varnholt approved 980 heat pump applications.", None,
     "different_entity"),                                # was a false match
    # not even a candidate: the fallback requires the evidence entity ("approval") to be
    # named by the claim, so it fails before the veto would be consulted
    (APPROVED_INSTALLS, "In 2025, Varnholt issued 980 heat pump approvals.",
     "different_metric", "different_metric"),
])
def test_claim_alignment(claim: str, evidence: str, today: str | None,
                         proposed: str | None) -> None:
    cm, m = only(claim, inherit=False), first(evidence, 980)
    assert measures.context_match(cm, m) == today
    assert measures.claim_match(cm, m) == proposed


def test_verbose_live_claim_with_the_other_report_claim_is_undisclosed() -> None:
    d = LIVE.detect((L1, ("S1",)), (L2, ("S2",)))
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["unanchored"] == 1   # 1,500


def test_verbose_live_claim_alone_citing_both_is_one_sided() -> None:
    d = LIVE.detect((L1, ("S1", "S2")))
    assert issue_codes(d) == [ONE_SIDED] and d.counts["conflict"] == 1


def test_approved_installations_never_anchor_approved_applications() -> None:
    """Before: the applications row anchored as relevant-unstated and ``compare`` called it a
    conflict → a spurious one-sided major. Now the stage-noun veto stops the anchor."""
    w = World({"B": APPROVED_INSTALLS,
               "C": "In 2025, Varnholt approved 980 heat pump applications."})
    d = w.detect((APPROVED_INSTALLS, ("B", "C")))
    assert d.issues == [] and d.counts["entity_veto"] == 1


def test_approved_installations_never_anchor_approvals() -> None:
    w = World({"B": APPROVED_INSTALLS, "C": "In 2025, Varnholt issued 980 heat pump approvals."})
    d = w.detect((APPROVED_INSTALLS, ("B", "C")))
    assert d.issues == []


def test_an_applications_claim_still_anchors_applications() -> None:
    claim = "In 2025, Varnholt approved 1,240 heat pump applications."
    w = World({"B": claim, "C": "In 2025, Varnholt approved 980 heat pump applications."})
    d = w.detect((claim, ("B", "C")))
    assert issue_codes(d) == [ONE_SIDED] and d.counts["entity_veto"] == 0


def test_unrelated_solar_panel_figures_in_the_cited_passage_are_never_anchored() -> None:
    a = "In 2025, Varnholt installed 980 heat pumps. In 2025, Varnholt installed 310 solar panels."
    p = "In 2025, Varnholt households installed 1,240 heat pumps."
    w = World({"P": p, "A": a})
    d = w.detect((VERBOSE, ("P", "A")))
    assert issue_codes(d) == [ONE_SIDED] and d.counts["conflict"] == 1
    assert d.counts["unanchored"] == 1                                     # the 310 panels
    assert measures.claim_match(only(VERBOSE, inherit=False), first(a, 310)) is not None


def test_a_veto_never_resolves_an_ambiguous_anchor() -> None:
    """Two candidates in A (980 approved installations, 1,100 approved applications); the
    claim states neither. The veto would leave 980 alone, but the candidate set is fixed
    first: ambiguous, nothing anchored in A."""
    a = ("In 2025, Varnholt approved 980 heat pump installations. In 2025, Varnholt approved "
         "1,100 heat pump applications.")
    cm = only(APPROVED_INSTALLS, inherit=False)
    assert measures.claim_candidate(cm, first(a, 1100)) is None
    assert measures.claim_match(cm, first(a, 1100)) == "different_entity"
    w = World({"B": APPROVED_INSTALLS, "A": a})
    d = w.detect((APPROVED_INSTALLS, ("B", "A")))
    assert d.issues == [] and d.counts["ambiguous_anchor"] == 1
    assert d.counts["entity_veto"] == 0


def test_a_sub_count_in_the_same_passage_keeps_the_anchor_ambiguous() -> None:
    a = ("In 2025, Varnholt installed 980 heat pumps. In 2025, Varnholt installed 120 heat "
         "pumps in schools.")
    w = World({"P": "In 2025, Varnholt households installed 1,240 heat pumps.", "A": a})
    d = w.detect((VERBOSE, ("P", "A")))
    assert d.issues == [] and d.counts["ambiguous_anchor"] == 1


def test_paraphrased_units_stay_ambiguous() -> None:
    a = ("In 2025, Varnholt installed 980 heat pumps. In 2025, Varnholt installed 1,100 heat "
         "pump units.")
    w = World({"P": "In 2025, Varnholt households installed 1,240 heat pumps.", "A": a})
    d = w.detect((VERBOSE, ("P", "A")))
    assert d.issues == [] and d.counts["ambiguous_anchor"] == 1


def test_a_vetoed_exact_value_survivor_anchors_nothing() -> None:
    """Several candidates, exactly one with the claim's value — but it is an applications
    figure for an installations claim: vetoed, nothing anchored."""
    a = ("In 2025, Varnholt approved 1,240 heat pump applications. In 2025, Varnholt approved "
         "980 heat pump installations.")
    w = World({"A": a})
    d = w.detect((APPROVED_INSTALLS, ("A",)))
    assert d.counts["entity_veto"] == 1 and d.issues == []


# ====================================================================== evidence-pair entity veto

APPROVED_APPLICATIONS = "In 2025, Varnholt approved 980 heat pump applications."
ISSUED_APPROVALS = "In 2025, Varnholt issued 980 heat pump approvals."


def own_claims(first_text: str, second_text: str, *, reverse: bool) -> Detection:
    """Each figure in its own row, cited and stated by its own claim (so each anchors only its
    own row and the claim veto never fires). ``reverse`` swaps row ids and claim order."""
    texts = [first_text, second_text][::-1] if reverse else [first_text, second_text]
    w = World({"X": texts[0], "Y": texts[1]})
    return w.detect((texts[0], ("X",)), (texts[1], ("Y",)))


@pytest.mark.parametrize("reverse", [False, True])
def test_approved_installations_vs_approved_applications_is_no_conflict(reverse: bool) -> None:
    a, b = first(APPROVED_INSTALLS), first(APPROVED_APPLICATIONS)
    assert measures.compare(a, b).status == "conflict"            # compare itself unchanged
    d = own_claims(APPROVED_INSTALLS, APPROVED_APPLICATIONS, reverse=reverse)
    assert d.issues == [] and d.counts["not_comparable:different_entity"] == 1
    assert d.counts["entity_veto"] == 0                           # claim anchoring unaffected
    assert d.counts["conflict"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_approved_installations_vs_issued_approvals_is_no_conflict(reverse: bool) -> None:
    a, b = first(APPROVED_INSTALLS), first(ISSUED_APPROVALS)
    assert measures.compare(a, b).reason == "different_metric"   # unchanged
    d = own_claims(APPROVED_INSTALLS, ISSUED_APPROVALS, reverse=reverse)
    assert d.issues == [] and d.counts["conflict"] == 0
    # not a would-be conflict, so the veto is never consulted: compare's reason stands
    assert d.counts["not_comparable:different_metric"] == 1
    assert d.counts["not_comparable:different_entity"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_approved_vs_registered_applications_still_conflicts_substages_deferred(
        reverse: bool) -> None:
    """Same entity (applications), same coarse stage {intent}: no veto. The approved vs
    registered sub-stage distinction is deliberately deferred, so this stays a conflict."""
    d = own_claims("In 2025, Varnholt approved 1,240 heat pump applications.",
                   "In 2025, Varnholt registered 980 heat pump applications.", reverse=reverse)
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["not_comparable:different_entity"] == 0


@pytest.mark.parametrize("reverse", [False, True])
def test_households_installed_vs_completed_installations_still_conflicts(reverse: bool) -> None:
    d = own_claims("In 2025, 1,240 households in Varnholt installed heat pumps.",
                   "In 2025, Varnholt completed 980 heat pump installations.", reverse=reverse)
    assert issue_codes(d) == [UNDISCLOSED] and d.counts["not_comparable:different_entity"] == 0
    live = LIVE.detect((L1, ("S1",)), (L2, ("S2",)))              # the live pair, verbatim
    assert issue_codes(live) == [UNDISCLOSED]
    assert live.counts["not_comparable:different_entity"] == 0


@pytest.mark.parametrize(("a", "b"), [
    (APPROVED_INSTALLS, APPROVED_APPLICATIONS), (APPROVED_INSTALLS, ISSUED_APPROVALS),
    ("In 2025, 1,240 households in Varnholt installed heat pumps.",
     "In 2025, Varnholt completed 980 heat pump installations."),
    ("In 2025, Varnholt approved 1,240 heat pump applications.", APPROVED_APPLICATIONS),
])
def test_the_entity_veto_is_symmetric(a: str, b: str) -> None:
    ma, mb = first(a), first(b)
    assert measures.entity_vetoed(ma, mb) == measures.entity_vetoed(mb, ma)


def test_an_applications_pair_still_conflicts() -> None:
    d = own_claims("In 2025, Varnholt approved 1,240 heat pump applications.",
                   APPROVED_APPLICATIONS, reverse=False)
    assert issue_codes(d) == [UNDISCLOSED]


# ====================================================================== measures unit tests


def test_rounding_is_not_a_conflict() -> None:
    a = only("In 2025, Varnholt installed 1,200 heat pumps.")
    b = only("In 2025, Varnholt installed 1,240 heat pumps.")
    assert measures.compare(a, b) == measures.Comparison("not_comparable", "possibly_rounded")
    r = only("In 2025, Varnholt installed 1,240.5 heat pumps.")      # 1,240.5 → 1,240 at tens
    assert measures.compare(b, r).reason == "possibly_rounded"
    c = only("In 2025, Varnholt installed 1,246 heat pumps.")        # 1,246 → 1,250 ≠ 1,240
    assert measures.compare(b, c).status == "conflict"
    assert measures.compare(c, c).status == "equal"


@pytest.mark.parametrize(("text", "reason"), [
    ("In 2025, Varnholt installed 1,200-1,300 heat pumps.", "range_or_code"),
    ("In 2025, Varnholt installed 1,200–1,300 heat pumps.", "range_or_code"),
    ("Varnholt code 12/980 was issued.", "range_or_code"),
    ("In 2025, Varnholt installed about 980 heat pumps.", "qualified"),
    ("In 2025, Varnholt installed more than 980 heat pumps.", "qualified"),
    ("In 2025, Varnholt installed at least 980 heat pumps.", "qualified"),
    ("In 2025, Varnholt installed up to 980 heat pumps.", "qualified"),
    ("In 2025, Varnholt installed between 900 and 980 heat pumps.", "qualified"),
    ("In 2025, Varnholt did not install 980 heat pumps.", "negated"),
])
def test_skipped_figures(text: str, reason: str) -> None:
    ex = measures.measurements(text)
    assert ex.skipped[reason] >= 1
    assert all(m.value not in (Decimal(980), Decimal(1200), Decimal(1300))
               for m in ex.measurements)


def test_bare_years_are_skipped_but_years_with_a_unit_are_measured() -> None:
    ex = measures.measurements("In 2025, Varnholt waited 2025 days.")
    assert ex.skipped["year"] == 1 and [m.value for m in ex.measurements] == [Decimal(2025)]


def test_scale_words_and_clauses() -> None:
    m = only("In 2025, Varnholt paid out 2.9 million euros.")
    assert m.value == Decimal(2_900_000) and m.unit == "eur" and m.stage == {"completion"}
    ex = measures.measurements("In 2025, Varnholt installed 1,240 heat pumps, while Brindle "
                               "approved 980 applications.")
    a, b = ex.measurements
    assert a.stage == {"completion"} and b.stage == {"intent"}
    assert "applic" not in a.descriptor and "install" not in b.descriptor


def test_quarters_halves_and_seasons_are_periods() -> None:
    for text, period in (("In Q3 2025, Varnholt installed 98 heat pumps.", {"q3", "y2025"}),
                         ("In the first half of 2025, Varnholt installed 98 heat pumps.",
                          {"h1", "y2025"}),
                         ("In spring 2025, Varnholt installed 98 heat pumps.",
                          {"spring", "y2025"})):
        assert only(text).period == period


def test_installation_and_household_nouns_are_entities_not_stages() -> None:
    assert only("In 2025, Varnholt counted 980 heat pump installations.").stage == frozenset()
    assert only("In 2025, Varnholt had 980 households.").stage == frozenset()


# ====================================================================== the real Critic (fake DB)

OWNER = uuid.UUID("00000000-0000-4000-8000-0000000000aa")
Q1 = "How many households in Varnholt installed a heat pump under the 2025 subsidy programme?"
Q2 = ("How much funding did the Varnholt 2025 heat pump subsidy programme provide, and how "
      "much of it was paid out?")
LEASE = 360.0
REFS = {"T1-E1": (uuid.UUID(int=1), TA, S1), "T1-E2": (uuid.UUID(int=2), TA, S2),
        "T2-E1": (uuid.UUID(int=6), TB, S6), "T2-E2": (uuid.UUID(int=7), TB, S7)}
INP = CriticInput(owner_id=OWNER, job_id=JOB)


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def summary_for(evidence: list[uuid.UUID],
                conflicts: list[tuple[str, list[str]]]) -> dict[str, Any]:
    refs = TaskRefMap.issue(evidence)
    raw = json.dumps({"findings": [{"statement": "x.", "refs": ["E1"]}], "gaps": [],
                      "conflicts": [{"description": d, "refs": r} for d, r in conflicts]})
    s, _ = build_synthesis(synth_schema(refs.names).model_validate_json(raw), ref_map=refs,
                           for_execution=1, attempt=1, evidence_available=len(evidence))
    return {"execution": 1, "state": "finished", "status": "completed", "synthesis": s.to_json()}


def plan_json() -> dict[str, Any]:
    raw = json.dumps({"questions": [{"question": Q1, "queries": []},
                                    {"question": Q2, "queries": []}]})
    limits = PlanLimits(2, 5, 300, 2, 400)
    return build_plan(draft_schema(limits).model_validate_json(raw), attempt=1,
                      limits=limits)[0].to_json()


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> FakeDB:
    install(monkeypatch)
    install_critic(monkeypatch)

    database = FakeDB()
    seed_binding(database, JOB, owner=OWNER, plan=plan_json(), topic="Varnholt",
                 tasks={TA: ("RQ-001", Q1, 0), TB: ("RQ-002", Q2, 0)})
    for ref, (eid, task, passage) in REFS.items():
        src = uuid.uuid4()
        database.sources[src] = {"url": f"https://{ref.lower()}.example/r", "title": ref,
                                 "domain": f"{ref.lower()}.example", "content_hash": h(ref),
                                 "url_hash": h(ref)}
        database.evidence[eid] = {"job_id": JOB, "task_id": task, "source_id": src,
                                  "passage": passage, "passage_hash": h(passage),
                                  "extraction_metadata": {"source_content_hash": h(ref)}}
    # the live v3 synthesis: NO conflicts for T1
    database.task_states[TA] = (JOB, TaskStatus.COMPLETED,
                                summary_for([REFS["T1-E1"][0], REFS["T1-E2"][0]], []))
    database.task_states[TB] = (JOB, TaskStatus.COMPLETED,
                                summary_for([REFS["T2-E1"][0], REFS["T2-E2"][0]], []))
    return database


def live_draft(*, limitations: tuple[str, ...] = (),
               section1: tuple[Sentence, ...] | None = None) -> Draft:
    s = Sentence
    summary = (s(L1, ("T1-E1",)), s(L2, ("T1-E2",)))
    sec1 = section1 if section1 is not None else (s(L3, ("T1-E1",)), s(L4, ("T1-E2",)))
    sec2 = (s(L5, ("T2-E1",)), s(L6, ("T2-E2",)), s(L7, ("T2-E1",)))
    return Draft("Varnholt 2025", (summary,) if section1 is None else (),
                 (Section(Q1, (sec1,)), Section(Q2, (sec2,))), limitations,
                 LIVE_OPEN_QUESTIONS)


async def write_revision(db: FakeDB, d: Draft) -> None:
    current = next((r["current_version"] for r in db.reports.values()), 0)
    version = current + 1
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    execution = await store.start(job_id=JOB, agent="writer", scope=f"writer:v{version}",
                                  lease_token=uuid.uuid4(), lease_seconds=LEASE,
                                  input_summary={})
    assert isinstance(execution, Execution)
    cited = {r: CitedEvidence(REFS[r][0], REFS[r][1], h(REFS[r][2]))
             for r in set(cited_refs(d))}
    await store.complete(execution, RunOutcome(duration_ms=1),
                         {WRITER_RESULT_KEY: WriterCommit(version, d, cited)})


def deps(db: FakeDB, replies: list[Any]) -> CriticDeps:
    store = SqlAgentStore(FakeSessionFactory(db),  # type: ignore[arg-type]
                          {"critic": CriticDomain()})
    service, _ = llm_service(replies)
    return CriticDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                      SqlCriticStore(FakeSessionFactory(db)),  # type: ignore[arg-type]
                      Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                               agents=AgentSettings()))


def supported(n: int) -> str:
    return json.dumps({"verdicts": [{"claim": f"C{i}", "verdict": "supported"}
                                    for i in range(1, n + 1)]})


SEVEN = [supported(6), supported(1)]       # critic_batch_claims = 6 (default): two batches


def codes(review: Any) -> list[str]:
    return sorted(i["code"] for i in review.issues)


def the_report(db: FakeDB) -> dict[str, Any]:
    (r,) = db.reports.values()
    return r


async def test_2_exact_live_regression_is_not_approved(db: FakeDB) -> None:
    await write_revision(db, live_draft())
    assert len(db.claims) == 7
    result = await critic.run(INP, deps=deps(db, SEVEN))   # every verdict supported
    assert codes(result.review) == [UNDISCLOSED]
    m = result.review.metrics
    assert (m["support"], m["majors"], m["score"]) == (1.0, 1, 90)
    assert result.decision is Decision.REVISE and result.decision is not Decision.APPROVE
    assert the_report(db)["status"] is ReportStatus.DRAFT
    assert the_report(db)["approved_version"] is None


async def test_5_disclosed_with_a_cue_approves(db: FakeDB) -> None:
    await write_revision(db, live_draft(limitations=(CUE_LIMITATION,)))
    result = await critic.run(INP, deps=deps(db, SEVEN))
    assert codes(result.review) == [ACKNOWLEDGED]
    assert result.decision is Decision.APPROVE
    assert the_report(db)["status"] is ReportStatus.APPROVED


async def test_6_figures_only_in_open_questions_stay_major(db: FakeDB) -> None:
    # LIVE_OPEN_QUESTIONS name 1,240, 980 and "discrepancy": open questions never disclose
    await write_revision(db, live_draft(limitations=("1,240; 980",)))
    result = await critic.run(INP, deps=deps(db, SEVEN))
    assert codes(result.review) == [UNDISCLOSED] and result.decision is Decision.REVISE


async def test_3_relevance_one_sided_through_the_critic(db: FakeDB) -> None:
    await write_revision(db, live_draft(section1=(Sentence(L3, ("T1-E1", "T1-E2")),)))
    result = await critic.run(INP, deps=deps(db, [supported(4)]))
    assert codes(result.review) == [ONE_SIDED] and result.decision is Decision.REVISE


@pytest.mark.parametrize(("kind", "critical"), [("job", "foreign_ref"),
                                                ("task", "foreign_ref"),
                                                ("passage", "evidence_hash_mismatch")])
async def test_10_tampered_rows_raise_the_critical_issue_and_no_conflict(
        db: FakeDB, kind: str, critical: str) -> None:
    await write_revision(db, live_draft())
    row = db.evidence[REFS["T1-E2"][0]]
    if kind == "job":
        row["job_id"] = uuid.uuid4()
    elif kind == "task":
        row["task_id"] = TB
    else:
        row["passage"] = row["passage"].replace("980", "1,240")
    result = await critic.run(INP, deps=deps(db, SEVEN))
    found = codes(result.review)
    assert critical in found
    assert not {ONE_SIDED, UNDISCLOSED, ACKNOWLEDGED} & set(found)
    assert result.decision is not Decision.APPROVE


async def test_12_a_synthesis_flagged_pair_yields_exactly_one_issue(db: FakeDB) -> None:
    conflict = ("There is a conflict between the number of households that installed a heat "
                "pump (1,240) and the number of completed installations counted by the "
                "Regional Energy Office (980).")
    db.task_states[TA] = (JOB, TaskStatus.COMPLETED,
                          summary_for([REFS["T1-E1"][0], REFS["T1-E2"][0]],
                                      [(conflict, ["E1", "E2"])]))
    await write_revision(db, live_draft())
    result = await critic.run(INP, deps=deps(db, SEVEN))
    assert codes(result.review) == [UNDISCLOSED]
