"""Critic against the real PostgreSQL ``_test`` database (plan v6 §5, §6).

Real SQL end to end: Planner → materialize → Researcher (Stage 5) → Synthesizer → Writer
(4.1 ``WriterDomain``) → Critic (``SqlCriticStore`` + ``SqlAgentStore`` + ``CriticDomain`` +
``decide``). Scripted LLM, search and fetcher: no Ollama, no network.

Content and evidence are immutable by trigger. Tests that must simulate storage corruption do
it inside ONE test transaction with ``SET LOCAL session_replication_role = replica`` (skips
triggers, including FK triggers, for that transaction only).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from fractions import Fraction
from typing import Any

import psycopg
import pytest

from proofloom.agents import critic, writer
from proofloom.agents.critic import (
    CriticDeps,
    CriticDomain,
    CriticInput,
    Review,
    SqlCriticStore,
    critic_scope,
)
from proofloom.agents.decide import SEVERITY, Decision, Issue, Verdict, metrics
from proofloom.agents.errors import AgentError, ExecutionBusyError
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.agents.store import Execution, RunOutcome
from proofloom.core.config import AgentSettings, LimitSettings, Settings
from proofloom.database.repositories.critic import CriticRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMUnavailableError
from tests.integration.test_researcher_db import Q2, fetch
from tests.integration.test_writer_db import (
    SECTIONS,
    SUMMARY,
    World,
    sections_reply,
    summary_reply,
)
from tests.unit.agents_fakes import llm_service, llm_settings

pytestmark = pytest.mark.integration

LEASE = 60.0
ONLY_Q1 = sections_reply([[("Efficiency rose to 21 percent.", ["T1-E1"])]], [])
SUMMARY_Q1 = summary_reply("Solar 2026", [("Efficiency rose.", ["T1-E1"])])


def settings(**agents: Any) -> Settings:
    llm = agents.pop("llm", {})
    limits = agents.pop("limits", {})
    return Settings(_env_file=None, llm=llm_settings(**llm),  # type: ignore[call-arg]
                    agents=AgentSettings(**agents), limits=LimitSettings(**limits))


def verdicts(*pairs: tuple[str, str]) -> str:
    return json.dumps({"verdicts": [{"claim": c, "verdict": v} for c, v in pairs]})


def all_supported(n: int) -> str:
    return verdicts(*[(f"C{i}", "supported") for i in range(1, n + 1)])


class CWorld:
    def __init__(self, w: World) -> None:
        self.w = w

    @classmethod
    async def build(cls, pg: Any, db: Database, *, sections: str = SECTIONS,
                    summary: str = SUMMARY, before_writer: Any = None,
                    tag: str = "c") -> CWorld:
        w = await World(db).build(pg, tag)
        if before_writer is not None:
            await before_writer(w)
        cw = cls(w)
        await cw.write(sections, summary)
        return cw

    async def write(self, sections: str = SECTIONS, summary: str = SUMMARY) -> int:
        d, _ = self.w.writer_deps([sections, summary])
        return (await writer.run(self.w.winp(), deps=d)).version

    def deps(self, replies: list[Any], **agents: Any) -> tuple[CriticDeps, Any]:
        llm = agents.get("llm", {})
        service, provider = llm_service(replies, **llm)
        store = SqlAgentStore(self.w.db.session_factory, {"critic": CriticDomain()})
        return CriticDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                          SqlCriticStore(self.w.db.session_factory),
                          settings(**agents)), provider

    def inp(self, **kw: Any) -> CriticInput:
        return CriticInput(**({"owner_id": self.w.owner, "job_id": self.w.job} | kw))

    async def claims(self, pg: Any, version: int | None = None) -> list[tuple[Any, ...]]:
        """(id, section, text, status, confidence) of revision v (default: current), ordered
        as the critic orders them (C1..Cn = sorted by str(id))."""
        rows = await fetch(
            pg, "SELECT c.id, c.section, c.claim_text, c.verification_status::text, "
                "c.confidence_score FROM research_claims c JOIN report_revisions rv ON "
                "rv.id = c.revision_id JOIN reports r ON r.id = rv.report_id WHERE "
                "r.job_id = %s AND rv.version = COALESCE(%s, r.current_version)",
            self.w.job, version)
        return sorted(rows, key=lambda r: str(r[0]))

    async def state(self, pg: Any, version: int | None = None) -> dict[str, Any]:
        (rep,) = await fetch(pg, "SELECT id, current_version, approved_version, status::text "
                                 "FROM reports WHERE job_id = %s", self.w.job)
        (rev,) = await fetch(pg, "SELECT critic_review, critic_score, unresolved_issues "
                                 "FROM report_revisions WHERE report_id = %s AND version = %s",
                             rep[0], version or rep[1])
        runs = await fetch(pg, "SELECT execution_key, status::text, error FROM agent_runs "
                               "WHERE job_id = %s AND agent_name = 'critic' "
                               "ORDER BY execution_key", self.w.job)
        events = await fetch(pg, "SELECT idempotency_key, event_type FROM research_events "
                                 "WHERE job_id = %s AND agent_name = 'critic' ORDER BY seq",
                             self.w.job)
        return {"report": rep, "review": rev[0], "score": rev[1], "unresolved": rev[2],
                "claims": await self.claims(pg, version), "runs": runs, "events": events}


async def replica(pg: Any, *statements: tuple[str, tuple[Any, ...]]) -> None:
    """Storage corruption bypassing triggers, in ONE committed test transaction."""
    await pg.execute("SET LOCAL session_replication_role = replica")
    for sql, args in statements:
        await pg.execute(sql, args)
    await pg.commit()


def codes(review: Review | dict[str, Any]) -> set[str]:
    issues = review.issues if isinstance(review, Review) else review["issues"]
    return {i["code"] for i in issues}


def recomputed_score(review: dict[str, Any]) -> int:
    issues = [Issue(i["code"], i["target"], 1) for i in review["issues"]]
    return metrics([Verdict(v["verdict"]) for v in review["verdicts"].values()], issues,
                   answered=review["metrics"]["answered"],
                   planned=review["metrics"]["planned"]).score


# ---------------------------------------------------------------- decisions and report state


async def test_approve_persists_review_score_claims_and_report_state(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, provider = cw.deps([all_supported(4)])
    result = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert result.decision is Decision.APPROVE and len(provider.calls) == 1
    assert s["report"][1:] == (1, 1, "approved")
    assert s["review"] == result.review.model_dump(mode="json") and s["score"] == 100
    assert s["review"]["metrics"]["support"] == 1.0 and s["unresolved"] == []
    assert {(c[3], c[4]) for c in s["claims"]} == {("supported", 1.0)}
    assert s["runs"] == [("critic:v1:a1", "succeeded", None)]
    assert [e[1] for e in s["events"]] == ["agent.started", "agent.finished"]


async def test_revise_persists_exact_score_issues_and_per_claim_statuses(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    claims = await cw.claims(pg)
    pattern = ["supported", "unsupported", "partially_supported", "conflicting"]
    d, _ = cw.deps([verdicts(*[(f"C{i}", v) for i, v in enumerate(pattern, start=1)])])
    result = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert result.decision is Decision.REVISE and s["report"][3] == "draft"
    assert s["report"][2] is None
    assert [(c[0], c[3]) for c in s["claims"]] == [(c[0], v) for c, v in zip(claims, pattern,
                                                                             strict=True)]
    assert [c[4] for c in s["claims"]] == [1.0, 0.0, 0.5, 0.0]
    assert {"unsupported_claim", "conflicting_claim", "partial_claim"} <= codes(s["review"])
    assert s["score"] == recomputed_score(s["review"]) == s["review"]["metrics"]["score"]
    support = Fraction(3, 2) / 4
    assert s["review"]["metrics"]["support"] == round(float(support), 6)
    assert {i["id"] for i in s["unresolved"]} == {i["id"] for i in s["review"]["issues"]}


async def test_unresolved_at_the_iteration_limit_sets_the_status(pg: Any,
                                                                 database: Database) -> None:
    cw = await CWorld.build(pg, database)
    await cw.write()
    await cw.write()                                              # v3: iteration 2 = max
    d, _ = cw.deps([verdicts(("C1", "unsupported"), ("C2", "supported"), ("C3", "supported"),
                             ("C4", "supported"))])
    result = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert result.decision is Decision.UNRESOLVED and result.review.reason == "major_issue"
    assert s["report"][1:] == (3, None, "unresolved")


async def test_retry_verification_then_carried_verdicts_and_approval(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, provider = cw.deps([all_supported(2), LLMUnavailableError("connection_refused"),
                           all_supported(2)], critic_batch_claims=2)
    first = await critic.run(cw.inp(), deps=d)
    s1 = await cw.state(pg)
    assert first.decision is Decision.RETRY_VERIFICATION and s1["report"][3] == "draft"
    assert s1["review"]["final"] is False and s1["runs"] == [("critic:v1:a1", "succeeded",
                                                               None)]
    assert sorted(c[3] for c in s1["claims"]) == ["supported", "supported", "unverified",
                                                  "unverified"]
    second = await critic.run(cw.inp(), deps=d)
    s2 = await cw.state(pg)
    assert second.attempt == 2 and len(provider.calls) == 3       # only 1 batch re-asked
    assert [a["k"] for a in s2["review"]["attempts"]] == [1, 2]
    assert [a["asked"] for a in s2["review"]["attempts"]] == [4, 2]
    assert sorted(v["attempt"] for v in s2["review"]["verdicts"].values()) == [1, 1, 2, 2]
    assert second.decision is Decision.APPROVE and s2["report"][1:] == (1, 1, "approved")
    assert [r[0] for r in s2["runs"]] == ["critic:v1:a1", "critic:v1:a2"]


async def test_exhausted_infrastructure_failure_is_verification_unavailable(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([LLMUnavailableError("connection_refused")])
    await critic.run(cw.inp(), deps=d)
    second = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert second.review.final and second.decision is Decision.UNRESOLVED
    assert second.review.reason == "verification_unavailable"
    assert "unanswered_question" not in codes(second.review)
    assert codes(second.review) == {"unverified_claim"}
    assert all(i["infrastructure"] for i in s["review"]["issues"])
    assert s["report"][3] == "unresolved" and {c[3] for c in s["claims"]} == {"unverified"}
    assert {c[4] for c in s["claims"]} == {None}
    third = await critic.run(cw.inp(), deps=d)
    assert third.reused and third.attempt == 2                    # final: no reopen


# ---------------------------------------------------------------- malformed verdicts


@pytest.mark.parametrize(("reply", "code"), [
    (verdicts(("C1", "supported"), ("C1", "supported"), ("C3", "supported"),
              ("C4", "supported")), "verdict_invalid"),                  # duplicate id
    (verdicts(("C1", "supported"), ("C2", "supported"), ("C3", "supported")), "llm_"),
    (verdicts(("C1", "supported"), ("C2", "supported"), ("C3", "supported"),
              ("C9", "supported")), "llm_"),                             # invalid id
    (verdicts(("C1", "unverified"), ("C2", "supported"), ("C3", "supported"),
              ("C4", "supported")), "llm_"),                             # forbidden value
    ("{not json", "llm_"),
])
async def test_malformed_verdicts_leave_claims_unverified_and_never_approve(
        pg: Any, database: Database, reply: str, code: str) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([reply])
    result = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert all(v["verdict"] == "unverified" and v["error"]["code"].startswith(code)
               for v in s["review"]["verdicts"].values())
    assert result.decision is not Decision.APPROVE and s["report"][3] == "draft"
    assert {c[3] for c in s["claims"]} == {"unverified"}


async def test_an_oversized_batch_is_unverified_without_a_provider_call(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    tight = {"llm": {"num_ctx": 1024, "max_output_tokens": 512},
             "critic_max_output_tokens": 900, "planner_max_output_tokens": 512,
             "synthesizer_max_output_tokens": 512, "writer_max_output_tokens": 512}
    d, provider = cw.deps([all_supported(4)], **tight)
    result = await critic.run(cw.inp(), deps=d)
    assert provider.calls == []
    assert {v.error["code"] for v in result.review.verdicts.values()} == {"input_too_large"}
    assert result.review.final and result.decision is Decision.REVISE   # not infrastructure


# ---------------------------------------------------------------- deterministic checks (DB)


async def critical_case(pg: Any, cw: CWorld, case: str) -> None:
    rev_id = (await fetch(pg, "SELECT rv.id FROM report_revisions rv JOIN reports r ON "
                              "r.id = rv.report_id WHERE r.job_id = %s", cw.w.job))[0][0]
    e2 = await cw.w.synth_ref(pg, cw.w.t2)
    if case == "evidence_hash_mismatch":
        await replica(pg, ("UPDATE evidence SET passage = 'tampered' WHERE id = %s", (e2,)))
    elif case == "foreign_ref":
        await replica(pg, ("UPDATE evidence SET task_id = %s WHERE id = %s", (cw.w.t1, e2)))
    elif case == "unresolvable_ref":
        await replica(pg, ("DELETE FROM evidence WHERE id = %s", (e2,)))
    elif case == "reference_mismatch":
        await pg.execute("DELETE FROM claim_evidence WHERE evidence_id = %s", (e2,))
        await pg.commit()
    elif case == "empty_report":
        await pg.execute("DELETE FROM research_claims WHERE revision_id = %s", (rev_id,))
        await pg.commit()
    elif case == "content_invalid":
        await replica(pg, ("UPDATE report_revisions SET content = jsonb_set(content, "
                           "'{format}', '\"other\"') WHERE id = %s", (rev_id,)))
    elif case in ("uncited_numeric", "uncited_statement"):
        text = "Prices fell 30 percent." if case == "uncited_numeric" else "Experts agree."
        await replica(pg, ("UPDATE report_revisions SET content = jsonb_insert(content, "
                           "'{draft,sections,1,paragraphs,0,0}', %s::jsonb) WHERE id = %s",
                           (json.dumps({"text": text, "refs": []}), rev_id)))


@pytest.mark.parametrize("case", ["evidence_hash_mismatch", "foreign_ref", "unresolvable_ref",
                                  "reference_mismatch", "empty_report", "content_invalid",
                                  "uncited_numeric"])
async def test_critical_issues_skip_the_llm_and_cannot_approve(
        pg: Any, database: Database, case: str) -> None:
    cw = await CWorld.build(pg, database)
    await critical_case(pg, cw, case)
    d, provider = cw.deps([all_supported(4)])
    result = await critic.run(cw.inp(), deps=d)
    s = await cw.state(pg)
    assert case in codes(result.review) and provider.calls == []
    assert result.decision is Decision.REVISE and result.review.reason == "critical_issue"
    assert s["report"][2:] == (None, "draft")
    assert all(v["error"]["code"] == "skipped_critical"
               for v in s["review"]["verdicts"].values())


async def test_uncited_statement_is_major(pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    await critical_case(pg, cw, "uncited_statement")
    d, _ = cw.deps([all_supported(4)])
    result = await critic.run(cw.inp(), deps=d)
    assert "uncited_statement" in codes(result.review) and result.decision is Decision.REVISE
    assert result.review.reason == "major_issue"


async def test_minor_codes_from_real_snapshots_and_content(pg: Any,
                                                           database: Database) -> None:
    async def change_sources(w: World) -> None:
        e1 = await w.synth_ref(pg, w.t1)
        e2 = await w.synth_ref(pg, w.t2)
        await pg.execute("UPDATE sources SET content_hash = repeat('a', 64) WHERE id = "
                         "(SELECT source_id FROM evidence WHERE id = %s)", (e1,))
        await pg.execute("UPDATE sources SET content_hash = NULL WHERE id = "
                         "(SELECT source_id FROM evidence WHERE id = %s)", (e2,))
        await pg.commit()

    cw = await CWorld.build(pg, database, before_writer=change_sources)
    rev_id = (await fetch(pg, "SELECT rv.id FROM report_revisions rv JOIN reports r ON "
                              "r.id = rv.report_id WHERE r.job_id = %s", cw.w.job))[0][0]
    long_paragraph = [{"text": f"Context sentence {letter}.", "refs": []}
                      for letter in "abcdefghijklm"]
    await replica(pg, ("UPDATE report_revisions SET content = jsonb_set(content, "
                       "'{draft,sections,0,paragraphs}', content #> "
                       "'{draft,sections,0,paragraphs}' || %s::jsonb) WHERE id = %s",
                       (json.dumps([long_paragraph + [long_paragraph[0]]]), rev_id)))
    d, _ = cw.deps([verdicts(*[(f"C{i}", "partially_supported") for i in range(1, 5)])])
    result = await critic.run(cw.inp(), deps=d)
    found = codes(result.review)
    assert {"source_changed_since_evidence", "provenance_unknown", "partial_claim",
            "duplicate_sentence", "section_too_long"} <= found
    snaps = (await fetch(pg, "SELECT content->'citations' FROM report_revisions WHERE "
                             "id = %s", rev_id))[0][0]
    assert {s_["provenance"] for s_ in snaps.values()} == {"source_changed", "unknown"}


async def test_acknowledged_gap_from_the_writers_open_questions(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database, sections=ONLY_Q1, summary=SUMMARY_Q1)
    n = len(await cw.claims(pg))
    d, _ = cw.deps([all_supported(n)])
    result = await critic.run(cw.inp(), deps=d)
    assert codes(result.review) == {"acknowledged_gap"}
    assert result.review.metrics["coverage"] == 0.5 and result.decision is Decision.APPROVE


async def test_unanswered_question_when_not_listed(pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database, sections=ONLY_Q1, summary=SUMMARY_Q1)
    rev_id = (await fetch(pg, "SELECT rv.id FROM report_revisions rv JOIN reports r ON "
                              "r.id = rv.report_id WHERE r.job_id = %s", cw.w.job))[0][0]
    content = (await fetch(pg, "SELECT content FROM report_revisions WHERE id = %s",
                           rev_id))[0][0]
    assert Q2 in content["draft"]["open_questions"]               # the writer listed it
    await replica(pg, ("UPDATE report_revisions SET content = jsonb_set(content, "
                       "'{draft,open_questions}', '[]') WHERE id = %s", (rev_id,)))
    n = len(await cw.claims(pg))
    d, _ = cw.deps([all_supported(n)])
    result = await critic.run(cw.inp(), deps=d)
    assert "unanswered_question" in codes(result.review) and result.decision is Decision.REVISE


async def test_every_v6_issue_code_is_covered_by_this_module() -> None:
    covered = {"evidence_hash_mismatch", "foreign_ref", "unresolvable_ref",
               "reference_mismatch", "empty_report", "content_invalid", "uncited_numeric",
               "verdict_set_incomplete", "unsupported_claim", "conflicting_claim",
               "unverified_claim", "unanswered_question", "uncited_statement",
               "acknowledged_gap", "partial_claim", "duplicate_sentence", "section_too_long",
               "source_changed_since_evidence", "provenance_unknown"}
    # Phase 4.8 extension codes are covered by test_critic_conflicts_db.py
    from proofloom.agents.conflicts import ACKNOWLEDGED, ONE_SIDED, UNDISCLOSED
    # approval binding codes are covered by test_reliability_db.py
    binding = {"revision_binding_mismatch", "revision_binding_unknown"}
    assert covered | {ACKNOWLEDGED, ONE_SIDED, UNDISCLOSED} | binding == set(SEVERITY)


# ---------------------------------------------------------------- hashes, completeness, staleness


async def test_a_changed_claim_text_invalidates_carried_verdicts(pg: Any,
                                                                 database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([all_supported(2), LLMUnavailableError("connection_refused")],
                   critic_batch_claims=2)
    first = await critic.run(cw.inp(), deps=d)
    carried = next(uuid.UUID(k) for k, v in first.review.verdicts.items()
                   if v.verdict == "supported")
    await pg.execute("UPDATE research_claims SET claim_text = claim_text || ' (edited)' "
                     "WHERE id = %s", (carried,))
    await pg.commit()
    d2, _ = cw.deps([all_supported(2)] * 3, critic_batch_claims=2)
    second = await critic.run(cw.inp(), deps=d2)
    assert {"verdict_set_incomplete", "reference_mismatch"} <= codes(second.review)
    assert second.decision is not Decision.APPROVE


async def test_the_finish_rechecks_completeness_against_persisted_claims(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([all_supported(4)])
    good = (await critic.run(cw.inp(), deps=d)).review.model_dump(mode="json")
    store = SqlAgentStore(database.session_factory, {"critic": CriticDomain()})
    before = await cw.state(pg)
    for label, mutate in [
        ("missing", lambda r: r["verdicts"].pop(next(iter(r["verdicts"])))),
        ("foreign", lambda r: r["verdicts"].update(
            {str(uuid.uuid4()): next(iter(r["verdicts"].values()))})),
        ("hash", lambda r: next(iter(r["verdicts"].values())).update(claim_hash="0" * 64)),
    ]:
        execution = await store.start(job_id=cw.w.job, agent="critic", scope=critic_scope(1),
                                      lease_token=uuid.uuid4(), lease_seconds=LEASE,
                                      input_summary={}, force=True)
        assert isinstance(execution, Execution)
        bad = json.loads(json.dumps(good))
        bad["critic_attempt"] = execution.attempt
        mutate(bad)
        with pytest.raises(AgentError) as err:
            await store.complete(execution, RunOutcome(duration_ms=1), {"review": bad})
        assert err.value.code == "verdict_set_incomplete", label
    after = await cw.state(pg)
    assert (after["review"], after["score"], after["report"], after["claims"]) == (
        before["review"], before["score"], before["report"], before["claims"])


async def test_a_new_revision_during_review_makes_it_stale_and_nothing_is_saved(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([all_supported(4)])
    real = d.llm.generate_structured

    async def writer_meanwhile(*a: Any, **kw: Any) -> Any:
        await cw.write()
        return await real(*a, **kw)

    d.llm.generate_structured = writer_meanwhile  # type: ignore[method-assign]
    with pytest.raises(AgentError) as err:
        await critic.run(cw.inp(), deps=d)
    assert err.value.code == "stale_review"
    s1 = await cw.state(pg, version=1)
    assert s1["review"] is None and s1["score"] is None and s1["report"][1:] == (2, None,
                                                                                 "draft")
    assert {c[3] for c in s1["claims"]} == {"unverified"}
    assert s1["runs"] == [("critic:v1:a1", "failed", {"code": "stale_review", "reason": None,
                                                      "retryable": False})]
    assert [e[1] for e in s1["events"]] == ["agent.started", "agent.failed"]


async def test_concurrent_critics_one_runs_one_is_busy_and_final_is_not_overwritten(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    gate = asyncio.Event()
    d, provider = cw.deps([all_supported(4)])
    real = d.llm.generate_structured

    async def slow(*a: Any, **kw: Any) -> Any:
        await gate.wait()
        return await real(*a, **kw)

    d.llm.generate_structured = slow  # type: ignore[method-assign]
    first = asyncio.create_task(critic.run(cw.inp(), deps=d))
    for _ in range(200):
        if (await cw.state(pg))["runs"]:
            break
        await asyncio.sleep(0.02)
    with pytest.raises(ExecutionBusyError):
        await critic.run(cw.inp(), deps=d)
    gate.set()
    done = await first
    saved = (await cw.state(pg))["review"]
    d2, provider2 = cw.deps([verdicts(*[(f"C{i}", "unsupported") for i in range(1, 5)])])
    again = await critic.run(cw.inp(), deps=d2)
    assert again.reused and provider2.calls == [] and len(provider.calls) == 1
    assert (await cw.state(pg))["review"] == saved == done.review.model_dump(mode="json")


async def test_ownership_is_enforced(pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    other = await World(database).build(pg, "o")                  # a job without a report
    d, provider = cw.deps([all_supported(4)])
    for inp, code in [(cw.inp(owner_id=other.owner), "job_not_found"),
                      (cw.inp(job_id=other.job), "job_not_found"),
                      (cw.inp(owner_id=other.owner, job_id=other.job), "report_missing")]:
        with pytest.raises(AgentError) as err:
            await critic.run(inp, deps=d)
        assert err.value.code == code
    assert provider.calls == [] and (await cw.state(pg))["runs"] == []


async def test_issue_history_and_first_seen_version_across_revisions(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database, sections=ONLY_Q1, summary=SUMMARY_Q1)
    n = len(await cw.claims(pg))
    d, _ = cw.deps([verdicts(*[(f"C{i}", "partially_supported") for i in range(1, n + 1)])])
    first = await critic.run(cw.inp(), deps=d)
    gap = next(i for i in first.review.issues if i["code"] == "acknowledged_gap")
    assert gap["first_seen_version"] == 1
    await cw.write(ONLY_Q1, SUMMARY_Q1)
    d2, _ = cw.deps([all_supported(n)])
    second = await critic.run(cw.inp(), deps=d2)
    gap2 = next(i for i in second.review.issues if i["code"] == "acknowledged_gap")
    assert gap2["id"] == gap["id"] and gap2["first_seen_version"] == 1
    assert gap["id"] in second.review.history["persisting"]
    resolved = {i["id"] for i in first.review.issues if i["code"] == "partial_claim"}
    assert resolved and resolved <= set(second.review.history["resolved"])


# ---------------------------------------------------------------- transactional behavior


@pytest.mark.parametrize("boundary", ["set_review", "set_claim_verdict", "set_report_decision"])
async def test_a_crash_at_any_save_boundary_rolls_everything_back(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    cw = await CWorld.build(pg, database)
    before = await cw.state(pg)
    real = getattr(CriticRepository, boundary)
    calls = {"n": 0}

    async def crash(self: CriticRepository, *a: Any, **kw: Any) -> None:
        calls["n"] += 1
        await real(self, *a, **kw)
        if boundary != "set_claim_verdict" or calls["n"] == 2:
            raise RuntimeError(f"crash after {boundary}")

    monkeypatch.setattr(CriticRepository, boundary, crash)
    d, _ = cw.deps([all_supported(4)])
    with pytest.raises(RuntimeError):
        await critic.run(cw.inp(), deps=d)
    after = await cw.state(pg)
    assert (after["review"], after["score"], after["unresolved"], after["report"],
            after["claims"]) == (before["review"], before["score"], before["unresolved"],
                                 before["report"], before["claims"])
    assert after["runs"] == [("critic:v1:a1", "running", None)]   # recorder contract
    assert [e[1] for e in after["events"]] == ["agent.started"]


# ---------------------------------------------------------------- regression


async def test_approval_does_not_weaken_revision_or_snapshot_protection(
        pg: Any, database: Database) -> None:
    cw = await CWorld.build(pg, database)
    d, _ = cw.deps([all_supported(4)])
    await critic.run(cw.inp(), deps=d)
    rep_id = (await cw.state(pg))["report"][0]
    v1 = await fetch(pg, "SELECT content, markdown FROM report_revisions WHERE report_id = %s "
                         "AND version = 1", rep_id)
    with pytest.raises(psycopg.errors.RestrictViolation):
        await pg.execute("UPDATE report_revisions SET markdown = 'x' WHERE report_id = %s",
                         (rep_id,))
    await pg.rollback()
    assert await cw.write() == 2                                  # a new revision is allowed
    s = await cw.state(pg)
    assert s["report"][1:] == (2, 1, "draft")                     # approved_version kept
    assert await fetch(pg, "SELECT content, markdown FROM report_revisions WHERE "
                           "report_id = %s AND version = 1", rep_id) == v1
    with pytest.raises(psycopg.errors.IntegrityError):
        await pg.execute("UPDATE reports SET approved_version = 7 WHERE id = %s", (rep_id,))
    await pg.rollback()
