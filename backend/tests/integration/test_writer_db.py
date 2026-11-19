"""Writer against the real PostgreSQL ``_test`` database (plan v6 §3, §4, §8).

Real SQL end to end: Planner → ``materialize_plan`` → Researcher (Stage 5) → Synthesizer →
Writer (``SqlWriterStore`` + ``SqlAgentStore`` + the UNCHANGED Stage 4.1 ``WriterDomain``,
REPEATABLE READ). Scripted LLM, search provider and fetcher: no Ollama, no network.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from typing import Any

import psycopg
import pytest

from proofloom.agents import researcher, synthesizer, writer
from proofloom.agents.errors import (
    AgentError,
    EvidenceIntegrityError,
    ForeignRefError,
)
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore, WriterDomain
from proofloom.agents.synthesizer import (
    SqlSynthesizerStore,
    SynthesizerDeps,
    SynthesizerDomain,
    SynthesizerInput,
)
from proofloom.agents.writer import SqlWriterStore, WriterDeps, WriterInput
from proofloom.database.repositories.reports import ReportRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMOutputValidationError
from proofloom.research.store import TaskNotRunnableError
from proofloom.search.types import RawHit
from tests.integration.test_researcher_db import Q1, Q2, Harness, fetch, page, settings, url
from tests.unit.agents_fakes import llm_service
from tests.unit.research_fakes import Script
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

LEASE = 60.0


def sections_reply(*sections: list[list[tuple[str, list[str]]]]) -> str:
    return json.dumps({"sections": [{"paragraphs": [[{"text": t, "refs": r} for t, r in para]
                                                    for para in sec]} for sec in sections]})


def summary_reply(title: str, *paras: list[tuple[str, list[str]]]) -> str:
    return json.dumps({"title": title, "summary": [[{"text": t, "refs": r} for t, r in p]
                                                   for p in paras]})


def synth_reply(findings: list[tuple[str, list[str]]], conflicts: list[Any] = (),
                gaps: list[str] = ()) -> str:
    return json.dumps({"findings": [{"statement": s, "refs": r} for s, r in findings],
                       "conflicts": [{"description": d, "refs": r} for d, r in conflicts],
                       "gaps": list(gaps)})


SECTIONS = sections_reply(
    [[("Efficiency rose to 21 percent.", ["T1-E1"]), ("A second survey agrees.", ["T1-E1"])]],
    [[("Tandem modules lead.", ["T2-E1"])]])
SUMMARY = summary_reply("Solar 2026", [("Efficiency and tandems improved.", ["T1-E1", "T2-E1"])])


class World:
    """Two planned questions, both researched (distinct pages) and synthesized."""

    def __init__(self, db: Database) -> None:
        self.db = db
        provider = ScriptedProvider([[RawHit(url(1)), RawHit(url(2))]] * 2
                                    + [[RawHit(url(3)), RawHit(url(4))]])
        self.h = Harness(db, provider)
        self.h.fetcher.scripts.update({url(i): Script(page(i)) for i in (3, 4)})

    async def build(self, pg: Any, tag: str = "w") -> World:
        await self.h.plan_job(pg, tag)
        self.owner, self.job = self.h.owner, self.h.job
        self.t1, self.t2 = self.h.tasks["RQ-001"], self.h.tasks["RQ-002"]
        await researcher.run(self.h.inp("RQ-001"), deps=self.h.deps)
        await researcher.run(self.h.inp("RQ-002"), deps=self.h.deps)
        for task, reply in ((self.t1, synth_reply([("Modules reached record efficiency.", ["E1"])],
                                                  gaps=["Costs are not covered."])),
                            (self.t2, synth_reply([("Tandem cells lead.", ["E1"])]))):
            service, _ = llm_service([reply])
            store = SqlAgentStore(self.db.session_factory,
                                  {"synthesizer": SynthesizerDomain()})
            await synthesizer.run(
                SynthesizerInput(owner_id=self.owner, job_id=self.job, task_id=task),
                deps=SynthesizerDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                                     SqlSynthesizerStore(self.db.session_factory), settings()))
        return self

    def writer_deps(self, replies: list[Any], *,
                    store: Any = None) -> tuple[WriterDeps, Any]:
        service, provider = llm_service(replies)
        agent_store = SqlAgentStore(self.db.session_factory, {"writer": WriterDomain()})
        return WriterDeps(service, AgentRunRecorder(agent_store, lease_seconds=LEASE),
                          store or SqlWriterStore(self.db.session_factory), settings()), provider

    def winp(self, **kw: Any) -> WriterInput:
        return WriterInput(**({"owner_id": self.owner, "job_id": self.job} | kw))

    async def synth_ref(self, pg: Any, task: uuid.UUID, ref: str = "E1") -> uuid.UUID:
        (row,) = await fetch(pg, "SELECT result_summary->'synthesis'->'refs'->>%s "
                                 "FROM research_tasks WHERE id = %s", ref, task)
        return uuid.UUID(row[0])


async def report_state(pg: Any, job: uuid.UUID) -> dict[str, Any]:
    reports = await fetch(pg, "SELECT id, current_version, status::text FROM reports "
                              "WHERE job_id = %s", job)
    revisions = await fetch(pg, "SELECT rv.version, rv.content, rv.markdown FROM "
                                "report_revisions rv JOIN reports r ON r.id = rv.report_id "
                                "WHERE r.job_id = %s ORDER BY rv.version", job)
    claims = await fetch(pg, "SELECT id, section, claim_text, revision_id FROM research_claims "
                             "WHERE job_id = %s ORDER BY section, claim_text", job)
    links = await fetch(pg, "SELECT claim_id, evidence_id FROM claim_evidence "
                            "WHERE job_id = %s", job)
    runs = await fetch(pg, "SELECT execution_key, status::text, error FROM agent_runs "
                           "WHERE job_id = %s AND agent_name = 'writer' ORDER BY "
                           "execution_key", job)
    finished = await fetch(pg, "SELECT idempotency_key FROM research_events WHERE job_id = %s "
                               "AND agent_name = 'writer' AND event_type = 'agent.finished'",
                           job)
    return {"reports": reports, "revisions": revisions, "claims": claims, "links": links,
            "runs": runs, "finished": [f[0] for f in finished]}


def nothing_persisted(state: dict[str, Any]) -> bool:
    return not (state["reports"] or state["revisions"] or state["claims"] or state["links"]
                or state["finished"])


# ---------------------------------------------------------------- full path


async def test_writer_persists_revision_claims_links_and_snapshot_citations(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    evil = sections_reply(
        [[("See http://evil.example/x and [click](javascript:alert).", ["T1-E1"]),
          ("A second survey agrees.", ["T1-E1"])]],
        [[("Tandem modules lead.", ["T2-E1"])]])
    d, provider = w.writer_deps([evil, SUMMARY])
    result = await writer.run(w.winp(), deps=d)
    assert (result.version, result.attempt) == (1, 1) and len(provider.calls) == 2
    s = await report_state(pg, w.job)
    (report,) = s["reports"]
    assert report[1:] == (1, "draft")
    ((version, content, markdown),) = s["revisions"]
    assert version == 1 and content["format"] == "proofloom.report.v1"
    e1, e2 = await w.synth_ref(pg, w.t1), await w.synth_ref(pg, w.t2)
    cites = content["citations"]
    assert set(cites) == {"T1-E1", "T2-E1"}
    assert (cites["T1-E1"]["evidence_id"], cites["T2-E1"]["evidence_id"]) == (str(e1), str(e2))
    srcs = await fetch(pg, "SELECT e.id, s.url FROM evidence e JOIN sources s ON "
                           "s.id = e.source_id WHERE e.id = ANY(%s)", [e1, e2])
    urls = {str(i): u for i, u in srcs}
    assert cites["T1-E1"]["url"] == urls[str(e1)] and cites["T2-E1"]["url"] == urls[str(e2)]
    # links only in References, only snapshot URLs; model links defanged and escaped
    body, references = markdown.split("## References", 1)
    assert "http://" not in body and "https://" not in body
    assert "\\[:\\]//evil.example" in body and "](javascript" not in body
    assert sorted(u for u in urls.values()) == sorted(
        line.split("<", 1)[1].split(">", 1)[0] for line in references.splitlines() if "<" in line)
    # one claim per cited sentence, one link per ref, matching the draft
    draft = content["draft"]
    sentences = [(sec, s_["text"], s_["refs"]) for sec, paras in
                 [("summary", draft["summary"])] + [(f"section:{i}", x["paragraphs"]) for i, x
                                                    in enumerate(draft["sections"], start=1)]
                 for para in paras for s_ in para]
    assert len(s["claims"]) == len(sentences) == 4
    by_claim: dict[Any, set[Any]] = {}
    for claim_id, evidence_id in s["links"]:
        by_claim.setdefault(claim_id, set()).add(evidence_id)
    ref_to_evidence = {"T1-E1": e1, "T2-E1": e2}
    expected = sorted((sec, text, frozenset(ref_to_evidence[r] for r in refs))
                      for sec, text, refs in sentences)
    got = sorted((sec, text, frozenset(by_claim[cid])) for cid, sec, text, _ in s["claims"])
    assert got == expected
    assert s["runs"] == [("writer:v1:a1", "succeeded", None)]
    assert s["finished"] == [f"{w.job}:writer:v1:a1:finished"]
    assert draft["open_questions"] == ["Costs are not covered."]


async def test_second_run_is_revision_two_and_revision_one_stays_byte_identical(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    d, _ = w.writer_deps([SECTIONS, SUMMARY, SECTIONS,
                          summary_reply("Solar 2026, revised", [("Revised.", ["T1-E1"])])])
    await writer.run(w.winp(), deps=d)
    v1 = (await report_state(pg, w.job))["revisions"][0]
    second = await writer.run(w.winp(), deps=d)
    s = await report_state(pg, w.job)
    assert second.version == 2 and s["reports"][0][1] == 2
    assert [r[0] for r in s["revisions"]] == [1, 2] and s["revisions"][0] == v1
    assert [r[0] for r in s["runs"]] == ["writer:v1:a1", "writer:v2:a1"]
    assert {c[3] for c in s["claims"]} and len({c[3] for c in s["claims"]}) == 2
    with pytest.raises(psycopg.errors.RestrictViolation):        # 0003 content trigger
        await pg.execute("UPDATE report_revisions SET markdown = 'x' WHERE report_id = %s "
                         "AND version = 1", (s["reports"][0][0],))
    await pg.rollback()


# ---------------------------------------------------------------- scoping and inputs


async def test_owner_scoping_refuses_before_any_run(pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    other = await World(database).build(pg, "x")
    d, provider = w.writer_deps([SECTIONS, SUMMARY])
    for inp in (w.winp(owner_id=other.owner), w.winp(job_id=other.job),
                w.winp(job_id=uuid.uuid4())):
        with pytest.raises(AgentError) as err:
            await writer.run(inp, deps=d)
        assert err.value.code == "job_not_found"
    assert provider.calls == []
    assert nothing_persisted(await report_state(pg, w.job)) and not \
        (await report_state(pg, w.job))["runs"]


async def test_the_newest_task_iteration_of_each_question_is_used(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    d, provider = w.writer_deps([SECTIONS, SUMMARY])
    await pg.execute("INSERT INTO research_tasks (job_id, question_key, question, iteration) "
                     "VALUES (%s, 'RQ-002', %s, 1)", (w.job, Q2))
    await pg.commit()
    with pytest.raises(AgentError) as err:                       # newer iteration: pending
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "task_not_finished"
    await pg.execute("UPDATE research_tasks SET status = 'completed', result_summary = "
                     "'{\"execution\": 1, \"state\": \"finished\"}' WHERE job_id = %s AND "
                     "iteration = 1", (w.job,))
    await pg.commit()
    with pytest.raises(AgentError) as err:                       # finished, not synthesized
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "synthesis_missing"
    assert provider.calls == [] and nothing_persisted(await report_state(pg, w.job))


async def test_the_synthesis_must_match_the_current_stage5_execution(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    d, provider = w.writer_deps([SECTIONS, SUMMARY])
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "'{execution}', '2') WHERE id = %s", (w.t2,))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "stale_synthesis"
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "'{execution}', '1') WHERE id = %s", (w.t2,))
    await pg.commit()
    await researcher.run(w.h.inp("RQ-002", rerun=True), deps=w.h.deps)   # drops synthesis
    with pytest.raises(AgentError) as err:
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "synthesis_missing"
    assert provider.calls == [] and nothing_persisted(await report_state(pg, w.job))


async def test_a_ref_map_pointing_at_another_tasks_evidence_is_refused_at_load(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    e1 = await w.synth_ref(pg, w.t1)
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "'{synthesis,refs,E1}', to_jsonb(%s::text)) WHERE id = %s",
                     (str(e1), w.t2))
    await pg.commit()
    d, provider = w.writer_deps([SECTIONS, SUMMARY])
    with pytest.raises(AgentError) as err:
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "ambiguous_evidence"       # same evidence in two tasks
    assert provider.calls == [] and nothing_persisted(await report_state(pg, w.job))


# ---------------------------------------------------------------- integrity aborts


async def test_tampered_passage_is_caught_in_the_finish_and_nothing_persists(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    e2 = await w.synth_ref(pg, w.t2)
    with pytest.raises(psycopg.errors.RestrictViolation):        # the trigger blocks it
        await pg.execute("UPDATE evidence SET passage = 'tampered' WHERE id = %s", (e2,))
    await pg.rollback()
    d, _ = w.writer_deps([SECTIONS, SUMMARY])
    real_load = SqlWriterStore.load

    async def tamper_after_load(self: SqlWriterStore, *a: Any) -> Any:
        view = await real_load(self, *a)
        # bypass the trigger for this ONE transaction only (simulates storage tampering)
        await pg.execute("SET LOCAL session_replication_role = replica")
        await pg.execute("UPDATE evidence SET passage = 'tampered text' WHERE id = %s", (e2,))
        await pg.commit()
        return view

    d = dataclasses.replace(d, store=type("S", (), {"load": tamper_after_load,
                                                     "session_factory":
                                                     database.session_factory})())
    with pytest.raises(EvidenceIntegrityError):
        await writer.run(w.winp(), deps=d)
    s = await report_state(pg, w.job)
    assert nothing_persisted(s)
    assert s["runs"] == [("writer:v1:a1", "failed", {"code": "evidence_hash_mismatch",
                                                     "reason": None, "retryable": False})]


async def test_foreign_task_evidence_is_caught_in_the_finish(pg: Any,
                                                             database: Database) -> None:
    """The in-memory view claims question 2's evidence belongs to a task it does not: the
    writer's own ref map refuses a task used twice, and the finish transaction's ownership
    check on the database refuses any other wrong task."""
    w = await World(database).build(pg)
    inner = SqlWriterStore(database.session_factory)

    def swapped(to: uuid.UUID | None) -> Any:
        class Swapped:
            async def load(self, owner: uuid.UUID, job: uuid.UUID) -> Any:
                view = await inner.load(owner, job)
                q1, q2 = view.questions
                return dataclasses.replace(view, questions=(q1, dataclasses.replace(
                    q2, task_id=to or q1.task_id)))
        return Swapped()

    d, provider = w.writer_deps([SECTIONS, SUMMARY], store=swapped(None))
    with pytest.raises(AgentError) as err:                     # q1's task used twice
        await writer.run(w.winp(), deps=d)
    assert err.value.code == "ambiguous_task" and provider.calls == []
    d, _ = w.writer_deps([SECTIONS, SUMMARY], store=swapped(uuid.uuid4()))
    with pytest.raises(ForeignRefError):                       # caught by WriterDomain
        await writer.run(w.winp(), deps=d)
    s = await report_state(pg, w.job)
    assert nothing_persisted(s) and s["runs"][0][2]["code"] == "foreign_ref"


async def test_fabricated_refs_never_persist(pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    forged = sections_reply([[("Made up.", ["T9-E1"])]], [])
    d, provider = w.writer_deps([forged])
    with pytest.raises(LLMOutputValidationError):
        await writer.run(w.winp(), deps=d)
    assert len(provider.calls) == 3
    s = await report_state(pg, w.job)
    assert nothing_persisted(s) and s["runs"][0][1] == "failed"


async def test_a_crash_inside_the_finish_rolls_everything_back(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    w = await World(database).build(pg)
    real = ReportRepository.insert_claim_evidence
    calls = {"n": 0}

    async def crash_on_second(self: ReportRepository, **kw: Any) -> None:
        calls["n"] += 1
        await real(self, **kw)
        if calls["n"] == 2:
            raise RuntimeError("crash after report, revision, claims and some links")

    monkeypatch.setattr(ReportRepository, "insert_claim_evidence", crash_on_second)
    d, _ = w.writer_deps([SECTIONS, SUMMARY])
    with pytest.raises(RuntimeError):
        await writer.run(w.winp(), deps=d)
    s = await report_state(pg, w.job)
    assert nothing_persisted(s)
    assert s["runs"] == [("writer:v1:a1", "running", None)]      # no finished run either


# ---------------------------------------------------------------- regression


async def test_cited_evidence_blocks_stage5_rerun_but_not_the_next_writer(
        pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    d, _ = w.writer_deps([SECTIONS, SUMMARY, SECTIONS, SUMMARY])
    await writer.run(w.winp(), deps=d)
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await researcher.run(w.h.inp("RQ-001", rerun=True), deps=w.h.deps)
    assert (await writer.run(w.winp(), deps=d)).version == 2
    planned = await fetch(pg, "SELECT question FROM research_tasks WHERE job_id = %s "
                              "ORDER BY question_key", w.job)
    assert [p[0] for p in planned] == [Q1, Q2]


async def test_writer_summaries_and_events_carry_no_text(pg: Any, database: Database) -> None:
    w = await World(database).build(pg)
    d, _ = w.writer_deps([SECTIONS, SUMMARY])
    await writer.run(w.winp(), deps=d)
    runs = await fetch(pg, "SELECT input_summary, output_summary, error FROM agent_runs WHERE "
                           "job_id = %s AND agent_name = 'writer'", w.job)
    events = await fetch(pg, "SELECT payload FROM research_events WHERE job_id = %s AND "
                             "agent_name = 'writer'", w.job)
    blob = json.dumps([list(r) for r in runs] + [e[0] for e in events]).lower()
    for text in ("solar", "efficiency", "tandem", "survey", "percent", "costs"):
        assert text not in blob
