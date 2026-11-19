"""Critic evidence-conflict checks (Phase 4.8) against the real PostgreSQL ``_test`` database.

Real SQL end to end: Planner → materialize → Researcher (Stage 5 fetches, extracts and persists
the figure pages as ordinary evidence) → Synthesizer (scripted conflicts, stored exactly as in
production) → Writer (UNCHANGED 4.1 ``WriterDomain``; Limitations are its deterministic
conflict notes) → Critic (``SqlCriticStore`` with the real ``task_summaries`` /
``owned_evidence`` SQL, ``CriticDomain``, ``decide``). Scripted LLM, search and fetcher.

Covers the four classifications, numeric matching on persisted passages, SQL ownership,
unavailable / stale metadata, retries, revision history, immutability, persisted scores and
decisions, and the current-synthesis-vs-revision provenance limitation.
"""

from __future__ import annotations

import functools
import json
import uuid
from typing import Any

import pytest

from proofloom.agents import critic, researcher, synthesizer, writer
from proofloom.agents.conflicts import ACKNOWLEDGED, ONE_SIDED, UNDISCLOSED
from proofloom.agents.critic import CriticDeps, CriticDomain, CriticInput, SqlCriticStore
from proofloom.agents.decide import Decision
from proofloom.agents.errors import AgentError
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore, WriterDomain
from proofloom.agents.synthesizer import (
    SqlSynthesizerStore,
    SynthesizerDeps,
    SynthesizerDomain,
    SynthesizerInput,
)
from proofloom.agents.writer import SqlWriterStore, WriterDeps, WriterInput
from proofloom.database.repositories.critic import CriticRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMUnavailableError
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchResult
from tests.integration.test_researcher_db import Harness, fetch, settings, url
from tests.unit.agents_fakes import llm_service
from tests.unit.research_fakes import Script
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

LEASE = 60.0
# Figure pages. RQ-001 (installations, shared 22 percent and 2026); RQ-002 (programme money).
PAGES = {
    1: "The national solar council reported that 1,240 solar panel installations reached 22 "
       "percent efficiency in 2026.",
    2: "The independent solar audit counted 980 solar panel installations that reached 22 "
       "percent efficiency in 2026.",
    5: "A solar trade survey estimated 1 100 solar panel installations reached 22 percent "
       "efficiency in 2026.",
    3: "The most efficient solar module types programme had a budget of 3.1 million euros "
       "in 2026.",
    4: "By December 2026 the most efficient solar module types programme had paid out "
       "2,900,000 euros.",
}
INSTALLS = "The sources disagree on installations: 1,240 versus 980."
INSTALLS_3 = "Installation counts differ: 1,240, 980 and 1,100."
MONEY = "The budget (3.1 million euros) and the amount paid (2.9 million euros) differ."
NON_NUMERIC = "The surveys disagree on the installation count."
# claims state the period the passages give (2026): aligned, so "stated" (D3)
C1240 = "The national solar council reported 1,240 installations in 2026."
C980 = "An independent audit counted 980 installations in 2026."
CMODULES = "Tandem solar modules lead the efficiency rankings."
LEAKS = ("1,240", "1240", "980", "installations", "council", "audit", "3.1 million")


def page(i: int) -> FetchResult:
    body = f"Solar panel efficiency report {i}\n\n{PAGES[i]}".encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


def synth_reply(findings: list[tuple[str, list[str]]],
                conflicts: list[tuple[str, list[str]]]) -> str:
    return json.dumps({"findings": [{"statement": s, "refs": r} for s, r in findings],
                       "conflicts": [{"description": d, "refs": r} for d, r in conflicts],
                       "gaps": []})


class World:
    """Two planned questions over the figure pages, through the real SQL paths."""

    def __init__(self, db: Database, *, third: bool = False) -> None:
        self.db = db
        q1 = [RawHit(url(1)), RawHit(url(2))] + ([RawHit(url(5))] if third else [])
        self.h = Harness(db, ScriptedProvider([q1] * 2 + [[RawHit(url(3)), RawHit(url(4))]]))
        self.h.fetcher.scripts.update({url(i): Script(page(i)) for i in PAGES})

    async def build(self, pg: Any, tag: str) -> World:
        await self.h.plan_job(pg, tag)
        self.owner, self.job = self.h.owner, self.h.job
        self.t1, self.t2 = self.h.tasks["RQ-001"], self.h.tasks["RQ-002"]
        await researcher.run(self.h.inp("RQ-001"), deps=self.h.deps)
        await researcher.run(self.h.inp("RQ-002"), deps=self.h.deps)
        self.rows = {self.t1: await self.evidence(pg, self.t1),
                     self.t2: await self.evidence(pg, self.t2)}
        return self

    async def evidence(self, pg: Any, task: uuid.UUID) -> list[tuple[uuid.UUID, str]]:
        return [(r[0], r[1]) for r in await fetch(
            pg, "SELECT id, passage FROM evidence WHERE task_id = %s ORDER BY relevance_score "
                "DESC NULLS LAST, ranking_score DESC NULLS LAST, id", task)]

    def ref(self, task: uuid.UUID, figure: str) -> str:
        """Task-local E{n} of the persisted passage stating ``figure``."""
        (n,) = [i for i, (_, p) in enumerate(self.rows[task], start=1) if figure in p]
        return f"E{n}"

    def eid(self, task: uuid.UUID, figure: str) -> uuid.UUID:
        return self.rows[task][int(self.ref(task, figure)[1:]) - 1][0]

    def jref(self, task: uuid.UUID, figure: str) -> str:
        return f"T{1 if task == self.t1 else 2}-{self.ref(task, figure)}"

    async def synthesize(self, task: uuid.UUID, conflicts: list[tuple[str, list[str]]], *,
                         force: bool = False) -> Any:
        findings = [(f"Finding {chr(64 + n)}.", [f"E{n}"])        # no digits: grounded
                    for n in range(1, len(self.rows[task]) + 1)]
        refs = [(d, [self.ref(task, f) for f in figs]) for d, figs in conflicts]
        service, _ = llm_service([synth_reply(findings, refs)])
        store = SqlAgentStore(self.db.session_factory, {"synthesizer": SynthesizerDomain()})
        return await synthesizer.run(
            SynthesizerInput(owner_id=self.owner, job_id=self.job, task_id=task),
            deps=SynthesizerDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                                 SqlSynthesizerStore(self.db.session_factory), settings()),
            force=force)

    async def write(self, section1: list[tuple[str, list[str]]], *,
                    cite_t2: bool = True) -> int:
        """Section 1 sentences cite T1 passages by figure; section 2 one figure-free claim
        (``cite_t2=False``: section 2 empty, so the revision cites only T1)."""
        s1 = [[(text, [self.jref(self.t1, f) for f in figs]) for text, figs in section1]]
        s2 = [[(CMODULES, [self.jref(self.t2, "3.1 million")])]] if cite_t2 else []
        sections = json.dumps({"sections": [
            {"paragraphs": [[{"text": t, "refs": r} for t, r in p] for p in s]}
            for s in (s1, s2)]})
        summary_ref = self.jref(self.t2, "3.1 million") if cite_t2 \
            else s1[0][0][1][0]
        summary = json.dumps({"title": "Solar 2026", "summary": [[{
            "text": "The report covers solar installations and modules.",
            "refs": [summary_ref]}]]})
        service, _ = llm_service([sections, summary])
        store = SqlAgentStore(self.db.session_factory, {"writer": WriterDomain()})
        result = await writer.run(WriterInput(owner_id=self.owner, job_id=self.job),
                                  deps=WriterDeps(service,
                                                  AgentRunRecorder(store, lease_seconds=LEASE),
                                                  SqlWriterStore(self.db.session_factory),
                                                  settings()))
        return result.version

    async def claims(self, pg: Any) -> list[tuple[uuid.UUID, str]]:
        rows = await fetch(pg, "SELECT c.id, c.claim_text FROM research_claims c JOIN "
                               "report_revisions rv ON rv.id = c.revision_id JOIN reports r ON "
                               "r.id = rv.report_id WHERE r.job_id = %s AND "
                               "rv.version = r.current_version", self.job)
        return sorted(((r[0], r[1]) for r in rows), key=lambda r: str(r[0]))

    async def verdicts(self, pg: Any, by_text: dict[str, str] | None = None) -> str:
        """In the Critic's claim order (C1..Cn = claim UUID order)."""
        out = []
        for _, text in await self.claims(pg):
            out.append(next((v for k, v in (by_text or {}).items() if k in text), "supported"))
        return json.dumps({"verdicts": [{"claim": f"C{i}", "verdict": v}
                                        for i, v in enumerate(out, start=1)]})

    def critic_deps(self, replies: list[Any]) -> CriticDeps:
        service, _ = llm_service(replies)
        store = SqlAgentStore(self.db.session_factory, {"critic": CriticDomain()})
        return CriticDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                          SqlCriticStore(self.db.session_factory), settings())

    async def review(self, pg: Any, replies: list[Any] | None = None,
                     by_text: dict[str, str] | None = None) -> Any:
        replies = replies or [await self.verdicts(pg, by_text)]
        return await critic.run(CriticInput(owner_id=self.owner, job_id=self.job),
                                deps=self.critic_deps(replies))

    async def persisted(self, pg: Any, version: int | None = None) -> dict[str, Any]:
        (rep,) = await fetch(pg, "SELECT id, current_version, approved_version, status::text "
                                 "FROM reports WHERE job_id = %s", self.job)
        (rev,) = await fetch(pg, "SELECT critic_review, critic_score, unresolved_issues, "
                                 "content, markdown FROM report_revisions WHERE report_id = %s "
                                 "AND version = %s", rep[0], version or rep[1])
        return {"status": rep[3], "approved": rep[2], "review": rev[0], "score": rev[1],
                "unresolved": rev[2], "content": rev[3], "markdown": rev[4]}


def codes(review: Any) -> list[str]:
    issues = review.issues if hasattr(review, "issues") else review["issues"]
    return sorted(i["code"] for i in issues)


async def world(pg: Any, db: Database, tag: str, *, third: bool = False,
                t1: list[tuple[str, list[str]]] | None = None,
                t2: list[tuple[str, list[str]]] | None = None) -> World:
    w = await World(db, third=third).build(pg, tag)
    await w.synthesize(w.t1, [(INSTALLS, ["1,240", "980"])] if t1 is None else t1)
    await w.synthesize(w.t2, t2 or [])
    return w


# ---------------------------------------------------------------- 1. four classifications


async def test_neither_side_stated_is_no_issue_and_approves(pg: Any, database: Database) -> None:
    w = await world(pg, database, "n")
    await w.write([("The council published a report on solar installations.", ["1,240"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE
    assert (s["status"], s["approved"], s["score"]) == ("approved", 1, 100)


async def test_one_side_stated_with_the_limitation_is_major_and_the_model_cannot_override(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "o")
    await w.write([(C1240, ["1,240"])])
    s0 = await w.persisted(pg)
    assert any("1,240" in x and "980" in x for x in s0["content"]["draft"]["limitations"])
    result = await w.review(pg)                                    # every claim "supported"
    s = await w.persisted(pg)
    assert codes(result.review) == [ONE_SIDED] and result.decision is Decision.REVISE
    (issue,) = s["review"]["issues"]
    assert (issue["severity"], issue["code"]) == ("major", ONE_SIDED)
    # support 1, coverage 1 → base 100; one major → 90 — above 70, still not approved
    assert (s["score"], s["status"], s["approved"]) == (90, "draft", None)
    assert [i["code"] for i in s["unresolved"]] == [ONE_SIDED]
    assert (s["content"], s["markdown"]) == (s0["content"], s0["markdown"])   # immutable


async def test_both_sides_stated_undisclosed_is_major(pg: Any, database: Database) -> None:
    """The real Writer always discloses its synthesis conflicts, so an undisclosed one arises
    when the synthesis changes after the revision (the provenance limitation): written with a
    non-numeric conflict note, then the synthesis is regenerated with the figures."""
    w = await world(pg, database, "u", t1=[(NON_NUMERIC, ["1,240", "980"])])
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    assert (await w.persisted(pg))["content"]["draft"]["limitations"] == [
        "Conflicting evidence: " + NON_NUMERIC]
    await w.synthesize(w.t1, [(INSTALLS, ["1,240", "980"])], force=True)
    result = await w.review(pg)
    s = await w.persisted(pg)
    # the conflict is still classified, and the regeneration after the write makes the
    # revision unapprovable (approval binding, P7): a new revision is required
    assert UNDISCLOSED in codes(result.review)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE and s["status"] == "draft"


async def test_both_sides_stated_and_disclosed_is_minor_and_approves(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "a")
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert codes(result.review) == [ACKNOWLEDGED] and result.decision is Decision.APPROVE
    assert (s["score"], s["status"], s["approved"]) == (98, "approved", 1)
    assert s["review"]["issues"][0]["severity"] == "minor"


# ---------------------------------------------------------------- 2. numeric matching


async def test_representations_match_on_persisted_passages(pg: Any, database: Database) -> None:
    # passages: "1,240", "980", "1 100" (plain-space thousands); claims restate them
    # differently: "1240", "980.0", "1 100" (NBSP)
    w = await world(pg, database, "r", third=True,
                    t1=[(INSTALLS_3, ["1,240", "980", "1 100"])])
    await w.write([("The council reported 1240 installations in 2026.", ["1,240"]),
                   ("The audit counted 980.0 installations in 2026.", ["980"]),
                   ("A trade survey estimated 1 100 installations in 2026.", ["1 100"])])
    result = await w.review(pg)
    assert codes(result.review) == [ACKNOWLEDGED]                  # all three sides matched


async def test_multiple_conflicting_figures_two_of_three_stated_is_one_sided(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "m", third=True,
                    t1=[(INSTALLS_3, ["1,240", "980", "1 100"])])
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    assert codes((await w.review(pg)).review) == [ONE_SIDED]


async def test_million_units_match_and_shared_figures_never_distinguish(
        pg: Any, database: Database) -> None:
    # "3.1 million" (passage) vs "3,100,000" (claim); "2,900,000" (passage) vs "2.9 million"
    # (description). 22 percent and 2026 are shared by both installation passages.
    w = await world(pg, database, "k", t2=[(MONEY, ["3.1 million", "2,900,000"])])
    await w.write([(C1240, ["1,240"]), (C980, ["980"]),
                   ("Both reports found 22 percent efficiency in 2026.", ["1,240", "980"])])
    sd = w.critic_deps([await w.verdicts(pg)])
    view = await sd.store.load(w.owner, w.job)
    from proofloom.agents.conflicts import known_conflicts
    found = {k.task_id: k for k in known_conflicts(view.syntheses, view.evidence, job_id=w.job)}
    from decimal import Decimal
    assert {s.distinguishing for s in found[w.t1].sides} == {frozenset({Decimal(1240)}),
                                                              frozenset({Decimal(980)})}
    assert {f for s in found[w.t2].sides for f in s.distinguishing} >= {
        Decimal("3.1"), Decimal("3100000"), Decimal("2900000")}
    result = await critic.run(CriticInput(owner_id=w.owner, job_id=w.job), deps=sd)
    # installations: acknowledged; money: no side stated (CMODULES has no figure) → nothing
    assert codes(result.review) == [ACKNOWLEDGED]


async def test_rounded_or_approximate_figures_do_not_represent_a_side(
        pg: Any, database: Database) -> None:
    """Characterisation (exact-figure matching): "about 1,200" does not state the 1,240 side,
    so a report that rounds one side is classified one-sided (a conservative false positive)."""
    w = await world(pg, database, "p")
    await w.write([("The council reported about 1,200 installations.", ["1,240"]),
                   (C980, ["980"])])
    assert codes((await w.review(pg)).review) == [ONE_SIDED]


async def test_compatible_metrics_are_not_conflicts_unless_the_synthesizer_says_so(
        pg: Any, database: Database) -> None:
    """Budget 3.1 million vs paid 2.9 million are compatible: with no synthesis conflict there
    is no issue even though the figures differ. If the Synthesizer (model output) WRONGLY lists
    them as a conflict and the report states one, the check flags it — the documented false-
    positive risk."""
    w = await world(pg, database, "c", t1=[])
    await w.write([(C1240, ["1,240"])])
    assert codes((await w.review(pg)).review) == []
    w2 = await world(pg, database, "c2", t1=[], t2=[(MONEY, ["3.1 million", "2,900,000"])])
    await w2.write([(C1240, ["1,240"])])
    # The section-2 text is fixed by this world, so classify a budget claim directly against
    # the conflict as loaded from the database:
    view = await SqlCriticStore(database.session_factory).load(w2.owner, w2.job)
    from proofloom.agents.conflicts import classify, known_conflicts
    from proofloom.database.repositories.critic import ClaimRow
    (money,) = known_conflicts(view.syntheses, view.evidence, job_id=w2.job)
    stated = ClaimRow(uuid.uuid4(), "section:2", "The programme had a budget of 3.1 million "
                      "euros.", frozenset({w2.eid(w2.t2, "3.1 million")}))
    assert classify(money, [stated], [], view.evidence) == ONE_SIDED


# ---------------------------------------------------------------- 3. SQL and evidence integrity


async def test_task_summaries_and_owned_evidence_are_job_and_task_scoped(
        pg: Any, database: Database) -> None:
    a = await world(pg, database, "ja")
    b = await world(pg, database, "jb")
    async with database.session_factory() as session, session.begin():
        repo = CriticRepository(session)
        assert set(await repo.task_summaries(a.job, [a.t1, a.t2, b.t1])) == {a.t1, a.t2}
        assert await repo.task_summaries(a.job, [b.t1, b.t2]) == {}
        own, other = a.eid(a.t1, "980"), b.eid(b.t1, "980")
        assert set(await repo.owned_evidence(a.job, [a.t1], [own, other])) == {own}
        assert await repo.owned_evidence(a.job, [a.t2], [own]) == {}      # another task
        assert await repo.owned_evidence(a.job, [a.t1], []) == {}


async def corrupt_ref(pg: Any, task: uuid.UUID, ref: str, value: str) -> None:
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "ARRAY['synthesis', 'refs', %s], to_jsonb(%s::text)) WHERE id = %s",
                     (ref, value, task))
    await pg.commit()


async def test_an_unparseable_ref_map_fails_closed(pg: Any, database: Database) -> None:
    w = await world(pg, database, "fz")
    await w.write([(C1240, ["1,240"])])
    await corrupt_ref(pg, w.t1, w.ref(w.t1, "980"), "not-a-uuid")
    with pytest.raises(AgentError) as err:
        await w.review(pg)
    assert err.value.code == "invalid_synthesis"
    assert (await w.persisted(pg))["review"] is None             # nothing recorded


@pytest.mark.parametrize("target", ["foreign_job", "foreign_task", "missing"])
async def test_a_corrupt_side_ref_never_contributes_or_loads_foreign_rows(
        pg: Any, database: Database, target: str) -> None:
    """A structurally valid synthesis whose ref points elsewhere: the side is dropped."""
    w = await world(pg, database, "f")
    other = await world(pg, database, "fo") if target == "foreign_job" else None
    await w.write([(C1240, ["1,240"])])
    value = {"foreign_job": lambda: str(other.eid(other.t1, "980")),   # type: ignore[union-attr]
             "foreign_task": lambda: str(w.eid(w.t2, "3.1 million")),
             "missing": lambda: str(uuid.uuid4())}[target]()
    await corrupt_ref(pg, w.t1, w.ref(w.t1, "980"), value)
    view = await SqlCriticStore(database.session_factory).load(w.owner, w.job)
    if target == "foreign_job":
        assert uuid.UUID(value) not in view.evidence                # never even loaded
    result = await w.review(pg)
    # the side is dropped (no conflict issue); the synthesis changed after the write, so the
    # revision is no longer bound to its inputs (critical, P7)
    assert not set(codes(result.review)) & {ONE_SIDED, UNDISCLOSED, ACKNOWLEDGED}
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE


@pytest.mark.parametrize(("summary_sql", "code"), [
    ("result_summary - 'synthesis'", "synthesis_missing"),
    ("jsonb_set(result_summary, '{synthesis}', '\"garbage\"'::jsonb)", "synthesis_missing"),
    ("jsonb_set(result_summary, '{synthesis,format}', '\"bogus\"'::jsonb)",
     "invalid_synthesis"),
    ("jsonb_set(result_summary, '{synthesis,for_execution}', '7'::jsonb)", "stale_synthesis"),
    ("jsonb_set(result_summary, '{synthesis,prompt_version}', '\"synthesizer.v1\"'::jsonb)",
     "synthesis_outdated"),
    ("jsonb_set(result_summary, '{synthesis,prompt_version}', '\"synthesizer.v2\"'::jsonb)",
     "synthesis_outdated"),
])
async def test_missing_or_malformed_synthesis_fails_closed_without_a_run(
        pg: Any, database: Database, summary_sql: str, code: str) -> None:
    w = await world(pg, database, "x")
    await w.write([(C1240, ["1,240"])])
    await pg.execute(f"UPDATE research_tasks SET result_summary = {summary_sql} "  # noqa: S608
                     "WHERE id = %s", (w.t1,))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await w.review(pg)
    assert err.value.code == code
    s = await w.persisted(pg)
    assert (s["review"], s["score"], s["status"]) == (None, None, "draft")
    assert await fetch(pg, "SELECT id FROM agent_runs WHERE job_id = %s AND "
                           "agent_name = 'critic'", w.job) == []


async def test_no_passage_or_figure_text_reaches_runs_events_or_issues(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "pv")
    await w.write([(C1240, ["1,240"])])
    await w.review(pg)
    runs = await fetch(pg, "SELECT input_summary, output_summary, error FROM agent_runs "
                           "WHERE job_id = %s AND agent_name = 'critic'", w.job)
    events = await fetch(pg, "SELECT payload FROM research_events WHERE job_id = %s AND "
                             "agent_name = 'critic'", w.job)
    s = await w.persisted(pg)
    blob = json.dumps([runs, events, s["review"]["issues"], s["unresolved"]],
                      default=str).lower()
    for text in LEAKS:
        assert text.lower() not in blob


# ---------------------------------------------------------------- 4. revisions, retries, stale


async def test_issue_identity_and_history_across_revisions(pg: Any, database: Database) -> None:
    w = await world(pg, database, "h")
    await w.write([(C1240, ["1,240"])])
    first = await w.review(pg)
    v1 = await w.persisted(pg, 1)
    (one_sided,) = first.review.issues
    assert await w.write([(C1240, ["1,240"]), (C980, ["980"])]) == 2
    second = await w.review(pg)
    v2 = await w.persisted(pg, 2)
    assert codes(second.review) == [ACKNOWLEDGED] and second.decision is Decision.APPROVE
    (ack,) = second.review.issues
    assert ack["target"] == one_sided["target"] and ack["id"] != one_sided["id"]
    assert ack["first_seen_version"] == 2                         # a new code, first seen v2
    assert (v2["status"], v2["approved"]) == ("approved", 2)
    again = await w.persisted(pg, 1)                               # v1 history unchanged
    assert (again["content"], again["markdown"], again["review"], again["score"]) == (
        v1["content"], v1["markdown"], v1["review"], v1["score"])
    # an unchanged one-sided report keeps the issue id and its first_seen_version
    w3 = await world(pg, database, "h3")
    await w3.write([(C1240, ["1,240"])])
    a = (await w3.review(pg)).review.issues[0]
    await w3.write([(C1240, ["1,240"])])
    b = (await w3.review(pg)).review.issues[0]
    assert (a["id"], b["first_seen_version"]) == (b["id"], 1)


async def test_a_retry_carries_verdicts_and_keeps_the_conflict_issue(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "t")
    await w.write([(C1240, ["1,240"])])
    ok = await w.verdicts(pg)
    first = await w.review(pg, [LLMUnavailableError("x")])
    assert first.decision is Decision.RETRY_VERIFICATION and not first.review.final
    assert codes(first.review).count(ONE_SIDED) == 1
    second = await w.review(pg, [ok])
    assert second.attempt == 2 and second.review.final and second.decision is Decision.REVISE
    ids = [{i["id"] for i in r.review.issues if i["code"] == ONE_SIDED} for r in (first, second)]
    assert ids[0] == ids[1]
    runs = await fetch(pg, "SELECT execution_key, status::text FROM agent_runs WHERE "
                           "job_id = %s AND agent_name = 'critic' ORDER BY execution_key", w.job)
    assert runs == [("critic:v1:a1", "succeeded"), ("critic:v1:a2", "succeeded")]


async def plant_v1_t1(w: World) -> None:
    """The T1 synthesis stored by the real path as an older prompt version (pre-hardening)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(synthesizer, "PROMPT_VERSION", "synthesizer.v1")
        mp.setattr(synthesizer, "build_synthesis",
                   functools.partial(synthesizer.build_synthesis,
                                     prompt_version="synthesizer.v1"))
        await w.synthesize(w.t1, [(INSTALLS, ["1,240", "980"])], force=True)


async def test_stale_v1_metadata_in_the_driver_order_is_refreshed_before_the_critic(
        pg: Any, database: Database) -> None:
    """Driver order (synthesize every task, then critique): a stale v1 synthesis is
    regenerated by the Synthesizer's reopen, so its conflict IS checked."""
    w = await world(pg, database, "s")
    await w.write([(C1240, ["1,240"])])
    await plant_v1_t1(w)
    regenerated = await w.synthesize(w.t1, [(INSTALLS, ["1,240", "980"])])
    assert not regenerated.reused and regenerated.synthesis.prompt_version == "synthesizer.v3"
    result = await w.review(pg)
    assert ONE_SIDED in codes(result.review) and result.decision is Decision.REVISE
    assert "revision_binding_mismatch" in codes(result.review)      # regenerated after write


async def test_a_standalone_critic_with_stale_v1_metadata_fails_closed(
        pg: Any, database: Database) -> None:
    """A Critic run WITHOUT the preceding Synthesizer pass refuses an older synthesis
    (``synthesis_outdated``) instead of reading it as "no conflicts"; after the regeneration
    it evaluates normally and catches the one-sided report."""
    w = await world(pg, database, "g")
    await w.write([(C1240, ["1,240"])])
    await plant_v1_t1(w)
    with pytest.raises(AgentError) as err:
        await w.review(pg)
    assert err.value.code == "synthesis_outdated"
    s = await w.persisted(pg)
    assert (s["review"], s["status"], s["approved"]) == (None, "draft", None)
    await w.synthesize(w.t1, [(INSTALLS, ["1,240", "980"])])      # reopen → v2
    result = await w.review(pg)
    assert ONE_SIDED in codes(result.review) and result.decision is Decision.REVISE
    assert "revision_binding_mismatch" in codes(result.review)


async def test_a_conflict_removed_after_the_write_cannot_approve_the_old_revision(
        pg: Any, database: Database) -> None:
    """Formerly the provenance limitation: a conflict REMOVED by a later synthesis was no
    longer checked and the old revision approved. The approval binding now records which
    synthesis the revision was written from, so the change is a critical issue (P7)."""
    w = await world(pg, database, "pl")
    await w.write([(C1240, ["1,240"])])
    await w.synthesize(w.t1, [], force=True)                       # conflict gone
    result = await w.review(pg)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE


# ---------------------------------------------------------------- 5. decisions with verdicts


async def test_multiple_simultaneous_conflicts_persist_both_issues(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "mm", third=True,
                    t1=[(INSTALLS, ["1,240", "980"]),
                        ("The trade survey (1,100) and the audit (980) disagree.",
                         ["1 100", "980"])])
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    # 1,240 vs 980: both stated + disclosed; 1,100 vs 980: only 980 stated
    assert codes(result.review) == sorted([ACKNOWLEDGED, ONE_SIDED])
    assert len({i["target"] for i in s["review"]["issues"]}) == 2
    assert (s["score"], s["status"]) == (88, "draft") and result.decision is Decision.REVISE


async def test_conflicts_alongside_unsupported_and_conflicting_verdicts(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "v")
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    result = await w.review(pg, by_text={"980": "conflicting"})
    s = await w.persisted(pg)
    assert codes(result.review) == sorted([ACKNOWLEDGED, "conflicting_claim"])
    # 4 claims (2 + section 2 + summary): support 3/4, coverage 1 → base 85; −10 −2 → 73
    assert (s["score"], s["status"]) == (73, "draft") and result.decision is Decision.REVISE
    w2 = await world(pg, database, "v2")
    await w2.write([(C1240, ["1,240"])])
    result2 = await w2.review(pg, by_text={"1,240": "unsupported"})
    s2 = await w2.persisted(pg)
    assert codes(result2.review) == sorted([ONE_SIDED, "unanswered_question",
                                            "unsupported_claim"])
    # 3 claims: support 2/3, coverage 1/2 → base 60; 3 majors → 30
    assert (s2["score"], s2["status"]) == (30, "draft") and result2.decision is Decision.REVISE


def test_every_conflict_code_is_covered_by_this_module() -> None:
    from proofloom.agents.decide import SEVERITY, Severity
    assert {c: SEVERITY[c] for c in (ONE_SIDED, UNDISCLOSED, ACKNOWLEDGED)} == {
        ONE_SIDED: Severity.MAJOR, UNDISCLOSED: Severity.MAJOR, ACKNOWLEDGED: Severity.MINOR}


# ---------------------------------------------------------------- 6. fail closed (SQL path)


async def critic_writes(pg: Any, w: World) -> dict[str, Any]:
    """Everything a Critic run could write, for before/after comparison."""
    return {
        "runs": await fetch(pg, "SELECT execution_key, status::text, input_summary, "
                                "output_summary, error FROM agent_runs WHERE job_id = %s AND "
                                "agent_name = 'critic' ORDER BY execution_key", w.job),
        "events": await fetch(pg, "SELECT idempotency_key, payload FROM research_events WHERE "
                                  "job_id = %s AND agent_name = 'critic' ORDER BY seq", w.job),
        "revisions": await fetch(pg, "SELECT rv.version, rv.critic_review, rv.critic_score, "
                                     "rv.unresolved_issues, rv.content, rv.markdown FROM "
                                     "report_revisions rv JOIN reports r ON r.id = rv.report_id "
                                     "WHERE r.job_id = %s ORDER BY rv.version", w.job),
        "claims": await fetch(pg, "SELECT id, verification_status::text, confidence_score "
                                  "FROM research_claims WHERE job_id = %s ORDER BY id", w.job),
        "report": await fetch(pg, "SELECT status::text, approved_version, current_version "
                                  "FROM reports WHERE job_id = %s", w.job)}


async def summary_of(pg: Any, task: uuid.UUID) -> dict[str, Any]:
    ((summary,),) = await fetch(pg, "SELECT result_summary FROM research_tasks WHERE id = %s",
                                task)
    return summary


async def set_summary(pg: Any, task: uuid.UUID, summary: dict[str, Any]) -> None:
    await pg.execute("UPDATE research_tasks SET result_summary = %s::jsonb WHERE id = %s",
                     (json.dumps(summary), task))
    await pg.commit()


async def refused(pg: Any, w: World, code: str) -> None:
    """A Critic run is refused with ``code`` and writes nothing; no LLM call is made."""
    before = await critic_writes(pg, w)
    service, provider = llm_service([await w.verdicts(pg)])
    store = SqlAgentStore(w.db.session_factory, {"critic": CriticDomain()})
    deps = CriticDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                      SqlCriticStore(w.db.session_factory), settings())
    with pytest.raises(AgentError) as err:
        await critic.run(CriticInput(owner_id=w.owner, job_id=w.job), deps=deps)
    assert err.value.code == code
    assert provider.calls == []
    assert await critic_writes(pg, w) == before


def mutate(summary: dict[str, Any], kind: str) -> dict[str, Any]:
    s = json.loads(json.dumps(summary))
    if kind == "missing":
        del s["synthesis"]
    elif kind == "non_mapping":
        s["synthesis"] = ["not", "a", "mapping"]
    elif kind == "invalid":
        s["synthesis"]["format"] = "bogus"
    elif kind == "corrupt_ref_map":
        s["synthesis"]["refs"]["E1"] = "not-a-uuid"
    elif kind == "v1":
        s["synthesis"]["prompt_version"] = "synthesizer.v1"
    elif kind == "execution_missing":
        del s["execution"]
    elif kind == "execution_non_int":
        s["execution"] = "1"
    elif kind == "execution_outdated":
        s["execution"] = 2                                         # synthesis is for x1
    elif kind == "unfinished":
        s["state"] = "running"
    return s


REFUSALS = [("missing", "synthesis_missing"), ("non_mapping", "synthesis_missing"),
            ("invalid", "invalid_synthesis"), ("corrupt_ref_map", "invalid_synthesis"),
            ("v1", "synthesis_outdated"), ("execution_missing", "stale_synthesis"),
            ("execution_non_int", "stale_synthesis"), ("execution_outdated", "stale_synthesis"),
            ("unfinished", "task_not_finished")]


@pytest.mark.parametrize(("kind", "code"), REFUSALS)
async def test_every_refusal_writes_nothing_and_consumes_no_attempt(
        pg: Any, database: Database, kind: str, code: str) -> None:
    w = await world(pg, database, "z")
    await w.write([(C1240, ["1,240"])])
    good = await summary_of(pg, w.t1)
    await set_summary(pg, w.t1, mutate(good, kind))
    await refused(pg, w, code)
    await set_summary(pg, w.t1, good)                              # restored
    result = await w.review(pg)
    assert result.attempt == 1 and codes(result.review) == [ONE_SIDED]
    keys = [r[0] for r in (await critic_writes(pg, w))["runs"]]
    assert keys == ["critic:v1:a1"]                                # the refusal used no attempt


async def test_a_refusal_after_a_retry_keeps_the_pending_attempt(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "zr")
    await w.write([(C1240, ["1,240"])])
    first = await w.review(pg, [LLMUnavailableError("x")])
    assert first.decision is Decision.RETRY_VERIFICATION
    good = await summary_of(pg, w.t1)
    await set_summary(pg, w.t1, mutate(good, "v1"))
    await refused(pg, w, "synthesis_outdated")                     # pending review untouched
    await set_summary(pg, w.t1, good)
    second = await w.review(pg)
    assert second.attempt == 2 and second.review.final and second.decision is Decision.REVISE
    assert [r[0] for r in (await critic_writes(pg, w))["runs"]] == ["critic:v1:a1",
                                                                    "critic:v1:a2"]


async def test_a_cited_task_moved_to_another_job_is_refused(pg: Any, database: Database) -> None:
    from tests.integration.agent_seed import seed_job
    w = await world(pg, database, "zj")
    await w.write([(C1240, ["1,240"])])
    other = await seed_job(pg, "zo")
    await pg.execute("SET LOCAL session_replication_role = replica")
    await pg.execute("UPDATE research_tasks SET job_id = %s, iteration = 77 WHERE id = %s",
                     (other.job, w.t1))
    await pg.commit()
    await refused(pg, w, "synthesis_missing")


async def test_multiple_cited_tasks_are_checked_independently(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "zm")
    await w.write([(C1240, ["1,240"])])
    g1, g2 = await summary_of(pg, w.t1), await summary_of(pg, w.t2)
    for t1, t2, code in ((g1, mutate(g2, "v1"), "synthesis_outdated"),
                         (mutate(g1, "missing"), g2, "synthesis_missing"),
                         (g1, mutate(g2, "unfinished"), "task_not_finished")):
        await set_summary(pg, w.t1, t1)
        await set_summary(pg, w.t2, t2)
        await refused(pg, w, code)
    await set_summary(pg, w.t1, g1)
    await set_summary(pg, w.t2, g2)
    assert codes((await w.review(pg)).review) == [ONE_SIDED]


async def test_an_uncited_task_with_a_stale_synthesis_is_not_required_but_binds(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "zu")
    await w.write([(C1240, ["1,240"]), (C980, ["980"])], cite_t2=False)
    s = await w.persisted(pg)
    assert {c["task_id"] for c in s["content"]["citations"].values()} == {str(w.t1)}
    await set_summary(pg, w.t2, mutate(await summary_of(pg, w.t2), "v1"))
    result = await w.review(pg)                                    # the gate does not refuse
    # the uncited T2 is still a planned input of the revision: its change since the write
    # makes the revision unapprovable (P7), while the cited-task checks still run
    found = codes(result.review)
    assert {ACKNOWLEDGED, "acknowledged_gap", "revision_binding_mismatch"} <= set(found)
    assert result.decision is Decision.REVISE


async def test_a_valid_non_numeric_conflict_is_left_to_the_verdicts(
        pg: Any, database: Database) -> None:
    w = await world(pg, database, "zn", t1=[(NON_NUMERIC, ["1,240", "980"])])
    await w.write([(C1240, ["1,240"])])
    assert codes((await w.review(pg)).review) == []               # LLM-only, approves
    w2 = await world(pg, database, "zn2", t1=[(NON_NUMERIC, ["1,240", "980"])])
    await w2.write([(C1240, ["1,240"])])
    result = await w2.review(pg, by_text={"1,240": "conflicting"})
    # Q1's only claim refuted → also unanswered (v6); no deterministic conflict issue
    assert codes(result.review) == ["conflicting_claim", "unanswered_question"]
    assert result.decision is Decision.REVISE
