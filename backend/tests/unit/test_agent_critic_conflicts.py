"""Critic + deterministic evidence conflicts (Phase 4.8), offline: the real Critic over the
in-memory database, revisions written by the UNCHANGED 4.1 ``WriterDomain``, task syntheses
in ``result_summary`` exactly as the Synthesizer stores them, scripted LLM verdicts.

The live-evaluation scenario (1,240 vs 980), one-sided / undisclosed / neither, the model
unable to override a conflict finding, existing verdict issues not downgraded, the retry
lifecycle, issue identity across revisions, immutable revisions, store loading of the uncited
side, and privacy. No database, network or Ollama."""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from typing import Any

import pytest

from proofloom.agents import critic
from proofloom.agents.conflicts import ACKNOWLEDGED, ONE_SIDED, UNDISCLOSED
from proofloom.agents.critic import CriticDeps, CriticDomain, CriticInput, SqlCriticStore
from proofloom.agents.decide import Decision
from proofloom.agents.errors import AgentError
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
from proofloom.database.repositories.critic import owned_evidence_stmt, task_summaries_stmt
from proofloom.llm.errors import LLMUnavailableError
from tests.unit.agents_fakes import llm_service, llm_settings
from tests.unit.agents_sql_fakes import (
    FakeDB,
    FakeSessionFactory,
    install,
    install_critic,
    seed_binding,
)

OWNER = uuid.UUID("00000000-0000-4000-8000-0000000000aa")
JOB = uuid.UUID("00000000-0000-4000-8000-0000000000bb")
T1 = uuid.UUID("00000000-0000-4000-8000-0000000000c1")
T2 = uuid.UUID("00000000-0000-4000-8000-0000000000c2")
Q1 = "How many households in Varnholt installed a heat pump under the 2025 subsidy programme?"
Q2 = ("How much funding did the Varnholt 2025 heat pump subsidy programme provide, and how "
      "much of it was paid out?")
LEASE = 360.0
# Job-wide refs → evidence. T1's synthesis issues E1 → S1 (council), E2 → S2 (audit).
E = {"T1-E1": uuid.UUID(int=1), "T1-E2": uuid.UUID(int=2), "T2-E1": uuid.UUID(int=6)}
TASK = {"T1-E1": T1, "T1-E2": T1, "T2-E1": T2}
PASSAGES = {
    "T1-E1": "In its year-end statement, the Varnholt town council reported that 1,240 "
             "households installed a heat pump under the 2025 subsidy programme. The council "
             "had approved 1,500 applications in total.",
    "T1-E2": "An audit by the Regional Energy Office counted 980 completed heat pump "
             "installations under Varnholt's 2025 subsidy programme. The audit attributed the "
             "shortfall against approved applications to a shortage of certified installers.",
    "T2-E1": "The 2025 heat pump subsidy programme had a budget of 3.1 million euros."}
CONFLICT = ("There is a conflict between the number of households that installed a heat pump "
            "(1,240) and the number of completed installations counted by the Regional Energy "
            "Office (980).")
LIMITATION = "Conflicting evidence: " + CONFLICT
S_1240 = Sentence("In Varnholt, 1,240 households installed a heat pump under the 2025 subsidy "
                  "programme.", ("T1-E1",))
S_980 = Sentence("The Regional Energy Office counted 980 completed heat pump installations "
                 "under Varnholt's 2025 subsidy programme.", ("T1-E2",))
S_BUDGET = Sentence("The 2025 heat pump subsidy programme had a budget of 3.1 million euros.",
                    ("T2-E1",))
S_APPROVED = Sentence("The council had approved 1,500 applications in total.", ("T1-E1",))


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def plan_json() -> dict[str, Any]:
    raw = json.dumps({"questions": [{"question": Q1, "queries": []},
                                    {"question": Q2, "queries": []}]})
    limits = PlanLimits(2, 5, 300, 2, 400)
    return build_plan(draft_schema(limits).model_validate_json(raw), attempt=1,
                      limits=limits)[0].to_json()


def summary_for(evidence: list[uuid.UUID],
                conflicts: list[tuple[str, list[str]]]) -> dict[str, Any]:
    refs = TaskRefMap.issue(evidence)
    raw = json.dumps({"findings": [{"statement": "x.", "refs": ["E1"]}], "gaps": [],
                      "conflicts": [{"description": d, "refs": r} for d, r in conflicts]})
    s, _ = build_synthesis(synth_schema(refs.names).model_validate_json(raw), ref_map=refs,
                           for_execution=1, attempt=1, evidence_available=len(evidence))
    return {"execution": 1, "state": "finished", "status": "completed", "synthesis": s.to_json()}


def t1_summary(conflicts: list[tuple[str, list[str]]] | None = None) -> dict[str, Any]:
    return summary_for([E["T1-E1"], E["T1-E2"]],
                       conflicts if conflicts is not None else [(CONFLICT, ["E1", "E2"])])


def t2_summary() -> dict[str, Any]:
    return summary_for([E["T2-E1"]], [])


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> FakeDB:
    install(monkeypatch)
    install_critic(monkeypatch)

    database = FakeDB()
    seed_binding(database, JOB, owner=OWNER, plan=plan_json(), topic="Varnholt",
                 tasks={T1: ("RQ-001", Q1, 0), T2: ("RQ-002", Q2, 0)})
    for ref, eid in E.items():
        src = uuid.uuid4()
        database.sources[src] = {"url": f"https://{ref.lower()}.example/r", "title": ref,
                                 "domain": f"{ref.lower()}.example", "content_hash": h(ref),
                                 "url_hash": h(ref)}
        database.evidence[eid] = {"job_id": JOB, "task_id": TASK[ref], "source_id": src,
                                  "passage": PASSAGES[ref], "passage_hash": h(PASSAGES[ref]),
                                  "extraction_metadata": {"source_content_hash": h(ref)}}
    database.task_states[T1] = (JOB, TaskStatus.COMPLETED, t1_summary())
    database.task_states[T2] = (JOB, TaskStatus.COMPLETED, t2_summary())
    return database


def draft(section1: tuple[Sentence, ...], limitations: tuple[str, ...] = (LIMITATION,),
          summary: tuple[Sentence, ...] = ()) -> Draft:
    return Draft("Varnholt 2025", (summary,) if summary else (),
                 (Section(Q1, (section1,)), Section(Q2, ((S_BUDGET,),))),
                 limitations, ())


async def write_revision(db: FakeDB, d: Draft) -> int:
    current = next((r["current_version"] for r in db.reports.values()), 0)
    version = current + 1
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    execution = await store.start(job_id=JOB, agent="writer", scope=f"writer:v{version}",
                                  lease_token=uuid.uuid4(), lease_seconds=LEASE,
                                  input_summary={})
    assert isinstance(execution, Execution)
    cited = {r: CitedEvidence(E[r], TASK[r], h(PASSAGES[r])) for r in set(cited_refs(d))}
    await store.complete(execution, RunOutcome(duration_ms=1),
                         {WRITER_RESULT_KEY: WriterCommit(version, d, cited)})
    return version


def deps(db: FakeDB, replies: list[Any], **agents: Any) -> tuple[CriticDeps, Any]:
    store = SqlAgentStore(FakeSessionFactory(db),  # type: ignore[arg-type]
                          {"critic": CriticDomain()})
    service, provider = llm_service(replies)
    return CriticDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                      SqlCriticStore(FakeSessionFactory(db)),  # type: ignore[arg-type]
                      Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                               agents=AgentSettings(**agents))), provider


def verdicts(*values: str) -> str:
    return json.dumps({"verdicts": [{"claim": f"C{i}", "verdict": v}
                                    for i, v in enumerate(values, start=1)]})


def supported(n: int) -> str:
    return verdicts(*["supported"] * n)


def verdicts_for(db: FakeDB, version: int, by_text: dict[str, str]) -> str:
    """Verdicts in the Critic's claim order (C1..Cn = claim UUID order) for ``version``,
    ``supported`` unless a key (e.g. ``"1,240"``) occurs in the claim text."""
    rev = next(r for r in db.revisions.values() if r["version"] == version)
    rid = next(k for k, v in db.revisions.items() if v is rev)
    claims = sorted((cid, c) for cid, c in db.claims.items() if c["revision_id"] == rid)
    out = []
    for _, c in sorted(claims, key=lambda x: str(x[0])):
        out.append(next((v for k, v in by_text.items() if k in c["claim_text"]),
                        "supported"))
    return verdicts(*out)


INP = CriticInput(owner_id=OWNER, job_id=JOB)


def codes(review: Any) -> list[str]:
    return sorted(i["code"] for i in review.issues)


def report(db: FakeDB) -> dict[str, Any]:
    (r,) = db.reports.values()
    return r


# ---------------------------------------------------------------- the live scenario


async def test_live_scenario_disclosed_both_sides_is_minor_and_scores_as_v6(db: FakeDB) -> None:
    """The Phase 4.8 report: both figures stated, the Writer's limitation present, the model's
    spurious partial verdict on the 980 claim. The conflict is now SEEN (minor) and the
    decision follows the unchanged v6 rules."""
    await write_revision(db, draft((S_1240, S_980)))
    assert len(db.claims) == 3
    d, _ = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [ACKNOWLEDGED]
    m = result.review.metrics
    assert (m["majors"], m["minors"], m["penalty"], m["score"]) == (0, 1, 2, 98)
    assert result.decision is Decision.APPROVE


async def test_live_scenario_with_the_partial_verdict_still_approves(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240, S_980)))
    d, _ = deps(db, [verdicts_for(db, 1, {"980": "partially_supported"})])   # as in the live run
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == sorted([ACKNOWLEDGED, "partial_claim"])
    m = result.review.metrics
    # support (0.5 + 1 + 1) / 3, coverage 1 → base 90; 2 minors → 86 (unchanged constants)
    assert (m["minors"], m["penalty"], m["score"]) == (2, 4, 86)
    assert result.decision is Decision.APPROVE


# ---------------------------------------------------------------- one-sided / undisclosed


async def test_one_side_stated_is_major_and_blocks_approval_despite_the_limitation(
        db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    before = copy.deepcopy([(r["content"], r["markdown"]) for r in db.revisions.values()])
    d, _ = deps(db, [supported(2)])                               # model says all supported
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [ONE_SIDED]                    # the model cannot override
    assert result.review.metrics["majors"] == 1
    assert result.decision is Decision.REVISE and result.review.reason == "major_issue"
    assert report(db)["status"] is ReportStatus.DRAFT and report(db)["approved_version"] is None
    (issue,) = result.review.issues
    assert issue["severity"] == "major" and issue["target"].startswith("conflict:")
    # the uncited side (980, never cited) was loaded by the store to decide materiality
    assert [(r["content"], r["markdown"]) for r in db.revisions.values()] == before


async def test_the_other_side_alone_is_also_one_sided(db: FakeDB) -> None:
    await write_revision(db, draft((S_980,)))
    d, _ = deps(db, [supported(2)])
    assert codes((await critic.run(INP, deps=d)).review) == [ONE_SIDED]


async def test_both_sides_stated_without_disclosure_is_major(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240, S_980), limitations=()))
    d, _ = deps(db, [supported(3)])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [UNDISCLOSED] and result.decision is Decision.REVISE


async def test_at_the_iteration_limit_a_one_sided_conflict_is_unresolved(db: FakeDB) -> None:
    for _ in range(3):
        await write_revision(db, draft((S_1240,)))               # v3 → iteration 2 = max
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)
    assert result.decision is Decision.UNRESOLVED and result.review.version == 3
    assert report(db)["status"] is ReportStatus.UNRESOLVED


# ---------------------------------------------------------------- neither side / no metadata


async def test_neither_side_stated_creates_no_conflict_issue(db: FakeDB) -> None:
    await write_revision(db, draft((S_APPROVED,)))               # cites S1, unrelated figure
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE


def mutated(kind: str) -> Any:
    s = t1_summary()
    if kind in ("v1", "v2"):          # v2: screened, but produced before output grounding
        s["synthesis"]["prompt_version"] = f"synthesizer.{kind}"
    elif kind == "no_synthesis":
        del s["synthesis"]
    elif kind == "not_a_mapping":
        s["synthesis"] = "garbage"
    elif kind == "bad_format":
        s["synthesis"]["format"] = "bogus"
    elif kind == "corrupt_ref_map":
        s["synthesis"]["refs"]["E2"] = "not-a-uuid"
    elif kind == "other_execution":
        s["synthesis"]["for_execution"] = 2                     # Stage 5 is at execution 1
    elif kind == "newer_execution":
        s["execution"] = 2                                       # synthesis is for x1
    elif kind == "execution_missing":
        del s["execution"]
    elif kind == "execution_bool":
        s["execution"] = True
    elif kind == "running":
        s["state"] = "running"
    elif kind == "empty":
        s = {}
    return s


@pytest.mark.parametrize(("kind", "code"), [
    ("v1", "synthesis_outdated"),
    ("v2", "synthesis_outdated"),
    ("no_synthesis", "synthesis_missing"),
    ("not_a_mapping", "synthesis_missing"),
    ("empty", "task_not_finished"),
    ("bad_format", "invalid_synthesis"),
    ("corrupt_ref_map", "invalid_synthesis"),
    ("other_execution", "stale_synthesis"),
    ("newer_execution", "stale_synthesis"),
    ("execution_missing", "stale_synthesis"),
    ("execution_bool", "stale_synthesis"),
    ("running", "task_not_finished"),
])
async def test_unusable_synthesis_metadata_fails_closed_before_any_run(
        db: FakeDB, kind: str, code: str) -> None:
    # the revision is written from a valid synthesis (the Writer finish refuses unusable
    # ones); the task's metadata becomes unusable AFTERWARDS
    await write_revision(db, draft((S_1240,)))
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, mutated(kind))
    before = copy.deepcopy([(r["content"], r["markdown"], r.get("critic_review"))
                            for r in db.revisions.values()])
    d, provider = deps(db, [supported(2)])
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == code
    assert provider.calls == []                                   # no verdict requested
    assert not [r for r in db.runs.values() if r["agent"] == "critic"]   # no attempt used
    assert report(db)["status"] is ReportStatus.DRAFT and report(db)["approved_version"] is None
    assert [(r["content"], r["markdown"], r.get("critic_review"))
            for r in db.revisions.values()] == before


async def test_a_task_summary_outside_this_job_fails_closed(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    db.task_states[T1] = (uuid.uuid4(), TaskStatus.COMPLETED, t1_summary())   # foreign row
    d, _ = deps(db, [supported(2)])
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "synthesis_missing"


async def test_every_cited_task_is_checked_independently(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240, S_980)))
    t2 = t2_summary()
    t2["synthesis"]["prompt_version"] = "synthesizer.v1"          # only T2 is outdated
    db.task_states[T2] = (JOB, TaskStatus.COMPLETED, t2)
    d, _ = deps(db, [supported(3)])
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "synthesis_outdated"
    db.task_states[T2] = (JOB, TaskStatus.COMPLETED, t2_summary())
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, mutated("no_synthesis"))   # only T1
    with pytest.raises(AgentError) as err:
        await critic.run(INP, deps=d)
    assert err.value.code == "synthesis_missing"
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, t1_summary())            # both current
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [ACKNOWLEDGED] and result.decision is Decision.APPROVE


async def test_an_uncited_task_is_not_required_by_the_gate_but_still_binds(
        db: FakeDB) -> None:
    """Only CITED tasks carry the conflict metadata the gate requires, so the run is not
    refused. But the revision was written from every planned task (P): removing the uncited
    T2's state changes P, which makes the revision unapprovable (critical binding issue)."""
    sections = (Section(Q1, ((S_1240, S_980),)), Section(Q2, ()))
    d0 = Draft("Varnholt 2025", (), sections, (LIMITATION,), (Q2,))
    await write_revision(db, d0)
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)                        # unchanged: evaluated
    assert codes(result.review) == sorted([ACKNOWLEDGED, "acknowledged_gap"])
    del db.task_states[T2]                                        # T2 never cited
    for rev in db.revisions.values():                             # a fresh review of v1
        rev.pop("critic_review", None)
    db.runs.clear()
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is not Decision.APPROVE


async def test_a_valid_current_synthesis_with_a_non_numeric_conflict_evaluates_normally(
        db: FakeDB) -> None:
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED,
                          t1_summary([("The sources disagree about the programme.",
                                       ["E1", "E2"])]))
    await write_revision(db, draft((S_1240,)))
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE


@pytest.mark.parametrize(("stale", "refusal"), [("outdated", "synthesis_outdated"),
                                               ("outdated_v2", "synthesis_outdated"),
                                               ("deleted", "synthesis_missing")])
async def test_the_driver_order_regenerates_a_stale_synthesis_then_the_critic_runs(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch, stale: str, refusal: str) -> None:
    """Synthesize every cited task, then critique (``driver.run_job``): the real Synthesizer
    reopens an outdated (v1) or DELETED result over the same evidence, although the task's
    evidence is cited; the Critic then evaluates normally."""
    from proofloom.agents import synthesizer
    from proofloom.agents.synthesizer import (
        SynthesizerDeps,
        SynthesizerDomain,
        SynthesizerInput,
        TaskEvidenceView,
    )
    from proofloom.database.repositories.synthesis import EvidenceItem, TaskState
    from tests.unit.agents_sql_fakes import install_synthesis
    install_synthesis(monkeypatch)
    db.tasks[T1] = JOB                                            # the synthesizer's parent row
    await write_revision(db, draft((S_1240,)))
    old_version = "synthesizer.v2" if stale == "outdated_v2" else "synthesizer.v1"
    v1 = t1_summary()
    v1["synthesis"]["prompt_version"] = old_version
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, v1)
    # the stored v1 (or v2) run of that synthesis, so the store has something to reopen
    store = SqlAgentStore(FakeSessionFactory(db),  # type: ignore[arg-type]
                          {"synthesizer": SynthesizerDomain()})
    scope = f"synth:{T1}:x1"
    run1 = await store.start(job_id=JOB, agent="synthesizer", scope=scope,
                             lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={},
                             task_id=T1)
    assert isinstance(run1, Execution)
    await store.complete(run1, RunOutcome(duration_ms=1), {"synthesis": v1["synthesis"]})
    if stale == "deleted":                                        # a v2 result, then deleted
        v1 = t1_summary()
        del v1["synthesis"]
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, v1)
    evidence_before = copy.deepcopy(db.evidence)

    d, _ = deps(db, [supported(2)])
    with pytest.raises(AgentError) as err:                        # standalone: refused
        await critic.run(INP, deps=d)
    assert err.value.code == refusal

    class Store:
        async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                       task_id: uuid.UUID) -> TaskEvidenceView:
            items = [EvidenceItem(E[r], PASSAGES[r], h(PASSAGES[r]), 1.0 - i / 10, 0.5,
                                  f"{r.lower()}.example")
                     for i, r in enumerate(("T1-E1", "T1-E2"))]
            return TaskEvidenceView(JOB, T1, Q1, TaskState(TaskStatus.COMPLETED,
                                                           dict(db.task_states[T1][2])),
                                    tuple(items))

    reply = json.dumps({"findings": [{"statement": "x.", "refs": ["E1"]}], "gaps": [],
                        "conflicts": [{"description": CONFLICT, "refs": ["E1", "E2"]}]})
    service, sprov = llm_service([reply])
    sdeps = SynthesizerDeps(service, AgentRunRecorder(store, lease_seconds=LEASE), Store(),
                            Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                                     agents=AgentSettings()))
    regenerated = await synthesizer.run(SynthesizerInput(owner_id=OWNER, job_id=JOB,
                                                         task_id=T1), deps=sdeps)
    assert regenerated.attempt == 2 and len(sprov.calls) == 1
    assert regenerated.synthesis.prompt_version == "synthesizer.v3"
    if stale != "deleted":                                        # the old result is archived
        archived = db.task_states[T1][2]["synthesis_superseded"]
        assert [a["prompt_version"] for a in archived] == [old_version]
    assert db.evidence == evidence_before                          # same evidence, unmodified
    # now evaluated (no refusal); the conflict is still found, but the revision was written
    # from ANOTHER synthesis of T1, so it is bound to stale inputs: a critical binding issue
    # makes a new Writer revision mandatory (P7)
    result = await critic.run(INP, deps=d)
    found = codes(result.review)
    assert ONE_SIDED in found and "revision_binding_mismatch" in found
    assert result.decision is Decision.REVISE


# ---------------------------------------------------------------- verdicts are not downgraded


async def test_a_conflicting_verdict_stays_major_alongside_an_acknowledged_conflict(
        db: FakeDB) -> None:
    await write_revision(db, draft((S_1240, S_980)))
    d, _ = deps(db, [verdicts_for(db, 1, {"1,240": "conflicting"})])
    result = await critic.run(INP, deps=d)
    assert codes(result.review) == sorted([ACKNOWLEDGED, "conflicting_claim"])
    assert result.review.metrics["majors"] == 1 and result.decision is Decision.REVISE


async def test_an_unsupported_verdict_stays_major_alongside_a_one_sided_conflict(
        db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    d, _ = deps(db, [verdicts_for(db, 1, {"1,240": "unsupported"})])
    result = await critic.run(INP, deps=d)
    assert sorted(i["code"] for i in result.review.issues
                  if i["severity"] == "major") == sorted([ONE_SIDED, "unsupported_claim",
                                                          "unanswered_question"])  # v6 rule
    assert result.decision is Decision.REVISE


# ---------------------------------------------------------------- retries and revisions


async def test_the_conflict_issue_is_stable_across_a_retry_attempt(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    d, _ = deps(db, [LLMUnavailableError("x"), supported(2)])
    first = await critic.run(INP, deps=d)
    assert first.decision is Decision.RETRY_VERIFICATION         # not final before major
    second = await critic.run(INP, deps=d)
    assert second.attempt == 2 and second.decision is Decision.REVISE
    ids = [{i["id"] for i in r.review.issues if i["code"] == ONE_SIDED} for r in (first, second)]
    assert ids[0] == ids[1] and len(ids[0]) == 1


async def test_the_issue_keeps_its_identity_into_the_next_revision(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    d, _ = deps(db, [supported(2), supported(2)])
    first = await critic.run(INP, deps=d)
    rev1 = copy.deepcopy(next(r for r in db.revisions.values() if r["version"] == 1))
    await write_revision(db, draft((S_1240,)))
    second = await critic.run(INP, deps=d)
    (a,) = [i for i in first.review.issues if i["code"] == ONE_SIDED]
    (b,) = [i for i in second.review.issues if i["code"] == ONE_SIDED]
    assert a["id"] == b["id"] and b["first_seen_version"] == 1
    again = next(r for r in db.revisions.values() if r["version"] == 1)
    assert (again["content"], again["markdown"]) == (rev1["content"], rev1["markdown"])


# ---------------------------------------------------------------- store and privacy


async def test_the_store_loads_cited_task_summaries_and_the_uncited_side(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    view = await SqlCriticStore(FakeSessionFactory(db)).load(OWNER, JOB)  # type: ignore[arg-type]
    assert set(view.syntheses) == {T1, T2}
    assert E["T1-E2"] in view.evidence                            # 980 side, never cited
    assert {c for c in view.claims for e in c.evidence_ids if e == E["T1-E2"]} == set()


def test_task_summaries_and_owned_evidence_sql_are_job_scoped() -> None:
    from sqlalchemy.dialects import postgresql
    sql = str(task_summaries_stmt(JOB, [T1]).compile(dialect=postgresql.dialect()))
    assert "research_tasks.job_id = %(job_id_1)s" in sql and "research_tasks.id IN" in sql
    sql = str(owned_evidence_stmt(JOB, [T1], [E["T1-E2"]]).compile(
        dialect=postgresql.dialect()))
    assert "evidence.job_id = %(job_id_1)s" in sql and "evidence.task_id IN" in sql
    assert "evidence.id IN" in sql


async def test_an_uncited_side_of_another_job_is_never_loaded(db: FakeDB) -> None:
    foreign = uuid.UUID(int=99)
    db.evidence[foreign] = {**db.evidence[E["T1-E2"]], "job_id": uuid.uuid4()}
    t1 = t1_summary()
    t1["synthesis"]["refs"]["E2"] = str(foreign)                # corrupt ref map → foreign
    db.task_states[T1] = (JOB, TaskStatus.COMPLETED, t1)
    await write_revision(db, draft((S_1240,)))
    view = await SqlCriticStore(FakeSessionFactory(db)).load(OWNER, JOB)  # type: ignore[arg-type]
    assert foreign not in view.evidence
    d, _ = deps(db, [supported(2)])
    assert codes((await critic.run(INP, deps=d)).review) == []


async def test_review_and_events_carry_no_passage_or_conflict_text(db: FakeDB) -> None:
    await write_revision(db, draft((S_1240,)))
    d, _ = deps(db, [supported(2)])
    result = await critic.run(INP, deps=d)
    blob = json.dumps([result.review.model_dump(mode="json"),
                       [r.get("output_summary") for r in db.runs.values()],
                       [e["payload"] for e in db.events]]).lower()
    for text in ("1,240", "1240", "980", "households", "regional energy"):
        assert text not in blob
