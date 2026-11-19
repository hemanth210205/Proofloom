"""Researcher against the real PostgreSQL ``_test`` database (plan v6 §4, §8).

Real SQL paths end to end: Planner (``SqlAgentStore`` + ``PlannerDomain``) → ``materialize_plan``
→ ``SqlResearcherStore.load`` (owner-scoped) → Stage 5 ``TaskAcquisition`` over the real
``SqlAcquisitionStore`` → ``SqlResearcherStore.record`` (``ON CONFLICT DO NOTHING``).
Network stays offline: scripted LLM, scripted search provider and scripted fetcher
(tests/unit fakes). No Ollama, no live search.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import psycopg
import pytest
import sqlalchemy as sa

from proofloom.agents import planner, researcher
from proofloom.agents.errors import AgentError
from proofloom.agents.planner import (
    PlanLimits,
    PlannerDeps,
    PlannerDomain,
    PlannerInput,
    materialize_plan,
)
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.researcher import ResearcherDeps, ResearcherInput, SqlResearcherStore
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.core.config import (
    AgentSettings,
    EvidenceSettings,
    FetchSettings,
    LimitSettings,
    SearchSettings,
    Settings,
)
from proofloom.database.repositories.reports import ReportRepository
from proofloom.database.session import Database
from proofloom.research.pipeline import TaskAcquisition
from proofloom.research.sql_store import SqlAcquisitionStore
from proofloom.research.store import TaskNotRunnableError
from proofloom.search.errors import SearchUnavailableError
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchResult
from tests.integration.agent_seed import seed_job
from tests.unit.agents_fakes import llm_service, llm_settings
from tests.unit.research_fakes import Script, ScriptedFetcher
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

Q1 = "How did solar panel efficiency change in 2026?"
Q2 = "Which solar module types are most efficient?"
PLAN = json.dumps({"questions": [
    {"question": Q1, "queries": ["solar efficiency 2026", "solar module record"]},
    {"question": Q2, "queries": []}]})
PRIVATE = ("solar", "efficiency", "module", "2026?")


def url(i: int) -> str:
    return f"https://site{i}.example/report"


def page(i: int) -> FetchResult:
    body = (f"Solar panel efficiency report {i}\n\nCommercial solar panel modules reached "
            f"{20 + i} percent efficiency in 2026, according to survey {i}.").encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


def settings() -> Settings:
    return Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                    agents=AgentSettings())


class Harness:
    """One user's job, planned and materialized through the real SQL paths."""

    def __init__(self, db: Database, provider: ScriptedProvider | None = None) -> None:
        self.db = db
        self.provider = provider or ScriptedProvider([[RawHit(url(1)), RawHit(url(2))]])
        search = SearchService(self.provider,
                               SearchSettings(min_interval_seconds=0.0, max_retries=0),
                               allowed_ports=[80, 443])
        self.fetcher = ScriptedFetcher({url(i): Script(page(i)) for i in (1, 2)})
        self.acquisition = TaskAcquisition(
            SqlAcquisitionStore(db.session_factory), search, self.fetcher,
            fetch=FetchSettings(), evidence=EvidenceSettings(),
            limits=LimitSettings(max_sources_per_task=5), deadline_seconds=30.0)
        self.deps = ResearcherDeps(self.acquisition, SqlResearcherStore(db.session_factory),
                                   settings())

    async def plan_job(self, pg: psycopg.AsyncConnection[Any], tag: str = "r") -> None:
        world = await seed_job(pg, tag)
        await pg.execute("DELETE FROM research_tasks WHERE id = %s", (world.task,))
        await pg.commit()
        self.owner, self.job = world.user, world.job
        service, _ = llm_service([PLAN])
        store = SqlAgentStore(self.db.session_factory,
                              {"planner": PlannerDomain(PlanLimits.from_settings(settings()))})
        await planner.run(PlannerInput(job_id=self.job, topic="Solar panels"),
                          deps=PlannerDeps(service, AgentRunRecorder(store, lease_seconds=60),
                                           settings()))
        self.tasks = {t.key: t.task_id
                      for t in await materialize_plan(self.db.session_factory, self.job)}

    def inp(self, key: str = "RQ-001", **kw: Any) -> ResearcherInput:
        fields = {"owner_id": self.owner, "job_id": self.job, "task_id": self.tasks[key]} | kw
        return ResearcherInput(**fields)

    def queries_sent(self) -> list[str]:
        return [q for q, _ in self.provider.calls]


async def fetch(pg: psycopg.AsyncConnection[Any], sql: str, *args: Any) -> list[tuple[Any, ...]]:
    await pg.commit()
    rows = list(await (await pg.execute(sql, args)).fetchall())
    await pg.commit()
    return rows


async def researcher_runs(pg: psycopg.AsyncConnection[Any],
                          job: uuid.UUID) -> list[tuple[Any, ...]]:
    return await fetch(
        pg, "SELECT execution_key, node_name, agent_name, task_id, status::text, "
            "lease_token, lease_expires_at, input_summary, output_summary, error, "
            "started_at IS NOT NULL AND ended_at IS NOT NULL "
            "FROM agent_runs WHERE job_id = %s AND agent_name = 'researcher' "
            "ORDER BY execution_key", job)


# ---------------------------------------------------------------- success, reuse, rerun


async def test_success_is_recorded_once_with_the_stage5_report(pg: Any,
                                                               database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    out = await researcher.run(h.inp(), deps=h.deps)
    task = h.tasks["RQ-001"]
    assert h.queries_sent() == ["solar efficiency 2026", "solar module record"]
    assert (out.status, out.execution, out.reused, out.recorded) == ("completed", 1, False, True)
    (row,) = await researcher_runs(pg, h.job)
    key, node, agent, task_id, status, token, expires, inp, outp, err, timed = row
    assert (key, node, agent, task_id) == (f"research:{task}:x1:a1", f"research:{task}:x1",
                                           "researcher", task)
    assert (status, token, expires, err, timed) == ("succeeded", None, None, None, True)
    assert inp == {"version": "researcher.v1", "query_source": "planner", "queries": 2,
                   "rerun": False, "iteration": 0}
    assert outp["status"] == "completed" and outp["execution"] == 1
    assert outp["evidence_inserted"] == out.evidence_inserted > 0
    stage5 = await fetch(pg, "SELECT status::text, result_summary FROM research_tasks "
                             "WHERE id = %s", task)
    assert stage5[0][0] == "completed" and stage5[0][1]["execution"] == 1


async def test_question_fallback_task_searches_its_question(pg: Any,
                                                           database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    out = await researcher.run(h.inp("RQ-002"), deps=h.deps)
    assert h.queries_sent() == [Q2] and out.query_source == "question"


async def test_repeated_call_returns_the_stored_report_and_on_conflict_keeps_one_row(
        pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    first = await researcher.run(h.inp(), deps=h.deps)
    before = await researcher_runs(pg, h.job)
    again = await researcher.run(h.inp(), deps=h.deps)
    assert again.reused and not again.recorded and again.execution_key == first.execution_key
    assert (again.evidence_inserted, again.counts) == (first.evidence_inserted, first.counts)
    assert len(h.queries_sent()) == 2 and len(h.fetcher.started) == 2    # no new acquisition
    assert await researcher_runs(pg, h.job) == before


async def test_crash_between_stage5_finish_and_the_record_is_repaired(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    real = SqlResearcherStore.record

    async def crash(self: SqlResearcherStore, **kw: Any) -> bool:
        raise RuntimeError("process died before the record committed")

    monkeypatch.setattr(SqlResearcherStore, "record", crash)
    with pytest.raises(RuntimeError):
        await researcher.run(h.inp(), deps=h.deps)
    assert await researcher_runs(pg, h.job) == []
    status = await fetch(pg, "SELECT status::text FROM research_tasks WHERE id = %s",
                         h.tasks["RQ-001"])
    assert status == [("completed",)]                         # Stage 5 did commit
    monkeypatch.setattr(SqlResearcherStore, "record", real)
    out = await researcher.run(h.inp(), deps=h.deps)
    assert out.reused and out.recorded and out.execution == 1
    assert len(h.queries_sent()) == 2                          # no second search
    assert [r[0] for r in await researcher_runs(pg, h.job)] == [
        f"research:{h.tasks['RQ-001']}:x1:a1"]


async def test_rerun_is_a_distinct_execution_and_record(pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    await researcher.run(h.inp(), deps=h.deps)
    out = await researcher.run(h.inp(rerun=True), deps=h.deps)
    task = h.tasks["RQ-001"]
    assert (out.execution, out.reused, out.recorded) == (2, False, True)
    rows = await researcher_runs(pg, h.job)
    assert [(r[0], r[1], r[4]) for r in rows] == [
        (f"research:{task}:x1:a1", f"research:{task}:x1", "succeeded"),
        (f"research:{task}:x2:a1", f"research:{task}:x2", "succeeded")]
    assert rows[1][7]["rerun"] is True and rows[1][8]["execution"] == 2
    assert len(h.queries_sent()) == 4


# ---------------------------------------------------------------- failure


async def test_failed_research_is_recorded_as_failed_with_the_stage5_reason(
        pg: Any, database: Database) -> None:
    h = Harness(database, ScriptedProvider([SearchUnavailableError("connection_refused")]))
    await h.plan_job(pg)
    out = await researcher.run(h.inp(), deps=h.deps)
    (row,) = await researcher_runs(pg, h.job)
    stage5 = await fetch(pg, "SELECT status::text, result_summary->>'reason' "
                             "FROM research_tasks WHERE id = %s", h.tasks["RQ-001"])
    assert stage5 == [("failed", out.reason)] and out.reason
    assert row[4] == "failed" and row[5] is None and row[6] is None
    assert row[9] == {"code": "research_failed", "reason": out.reason, "retryable": False}
    assert row[8]["status"] == "failed"


async def test_evidence_cited_propagates_and_records_no_false_success(
        pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    first = await researcher.run(h.inp(), deps=h.deps)
    task = h.tasks["RQ-001"]
    (evidence_id,) = (await fetch(pg, "SELECT id FROM evidence WHERE task_id = %s "
                                      "ORDER BY id LIMIT 1", task))[0]
    async with database.session_factory() as s, s.begin():          # a Writer cited it
        repo = ReportRepository(s)
        report = await repo.insert_report(job_id=h.job, title="r")
        rev = await repo.insert_revision(report_id=report, version=1, content={},
                                         markdown="m")
        claim = await repo.insert_claim(job_id=h.job, report_id=report, revision_id=rev,
                                        section="s", claim_text="c")
        await repo.insert_claim_evidence(job_id=h.job, claim_id=claim,
                                         evidence_ids=[evidence_id])
        await repo.set_current_version(report, 1)
    before = await researcher_runs(pg, h.job)
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await researcher.run(h.inp(rerun=True), deps=h.deps)
    assert await researcher_runs(pg, h.job) == before
    assert [r[0] for r in before] == [first.execution_key]
    left = await fetch(pg, "SELECT count(*) FROM evidence WHERE task_id = %s", task)
    assert left[0][0] == first.evidence_inserted                     # nothing deleted


# ---------------------------------------------------------------- ownership and the plan


async def test_foreign_tasks_and_wrong_owners_are_refused_before_stage5(
        pg: Any, database: Database) -> None:
    a, b = Harness(database), Harness(database)
    await a.plan_job(pg, "a")
    await b.plan_job(pg, "b")
    cases = [
        (a.inp(owner_id=b.owner), "task_not_found"),               # B cannot use A's task
        (a.inp(job_id=b.job), "foreign_task"),                     # A's task under B's job
        (a.inp(owner_id=b.owner, job_id=b.job), "task_not_found"),
        (a.inp(task_id=uuid.uuid4()), "task_not_found"),
    ]
    for inp, code in cases:
        with pytest.raises(AgentError) as err:
            await researcher.run(inp, deps=a.deps)
        assert err.value.code == code
    assert a.provider.calls == [] and await researcher_runs(pg, a.job) == []
    assert await researcher_runs(pg, b.job) == []
    tasks = await fetch(pg, "SELECT status::text FROM research_tasks WHERE job_id = %s",
                        a.job)
    assert {t[0] for t in tasks} == {"pending"}


async def test_task_must_match_the_current_plan(pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    await pg.execute("UPDATE research_jobs SET plan = jsonb_set(plan, "
                     "'{questions,0,question}', '\"A different question?\"') WHERE id = %s",
                     (h.job,))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await researcher.run(h.inp(), deps=h.deps)
    assert err.value.code == "task_not_in_plan" and h.provider.calls == []
    await pg.execute("UPDATE research_jobs SET plan = NULL WHERE id = %s", (h.job,))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await researcher.run(h.inp(), deps=h.deps)
    assert err.value.code == "plan_missing"
    assert await researcher_runs(pg, h.job) == []


# ---------------------------------------------------------------- privacy and no lease


async def test_no_question_or_query_text_in_run_summaries_or_events(
        pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    await researcher.run(h.inp(), deps=h.deps)
    await researcher.run(h.inp("RQ-002"), deps=h.deps)
    runs = await fetch(pg, "SELECT input_summary, output_summary, error FROM agent_runs "
                           "WHERE job_id = %s AND agent_name = 'researcher'", h.job)
    events = await fetch(pg, "SELECT payload FROM research_events WHERE job_id = %s", h.job)
    assert len(runs) == 2 and events
    blob = json.dumps([list(r) for r in runs] + [e[0] for e in events]).lower()
    for text in PRIVATE:
        assert text not in blob


async def test_recording_adds_no_lease_and_no_second_execution_mechanism(
        pg: Any, database: Database) -> None:
    h = Harness(database)
    await h.plan_job(pg)
    await researcher.run(h.inp(), deps=h.deps)
    await researcher.run(h.inp(), deps=h.deps)
    leased = await fetch(pg, "SELECT count(*) FROM agent_runs WHERE job_id = %s AND "
                             "agent_name = 'researcher' AND (lease_token IS NOT NULL OR "
                             "lease_expires_at IS NOT NULL OR status = 'running')", h.job)
    assert leased == [(0,)]
    events = await fetch(pg, "SELECT event_type FROM research_events WHERE job_id = %s "
                             "AND event_type LIKE 'agent.%%' AND agent_name = 'researcher'",
                         h.job)
    assert events == []                       # only Stage 5's own task events exist for it
    keys = await fetch(pg, "SELECT execution_key FROM agent_runs WHERE job_id = %s",
                       h.job)
    assert sorted(k[0] for k in keys) == sorted(["planner:a1",
                                                 f"research:{h.tasks['RQ-001']}:x1:a1"])


async def test_record_statement_on_conflict_against_postgresql(database: Database,
                                                               pg: Any) -> None:
    """Direct repository check: the second insert of the same key returns no row."""
    from proofloom.database.models.enums import AgentRunStatus
    from proofloom.database.repositories.agent_runs import AgentRunRepository

    world = await seed_job(pg, "c")
    args = {"job_id": world.job, "task_id": world.task, "agent": "researcher",
            "scope": f"research:{world.task}:x1", "key": f"research:{world.task}:x1:a1",
            "status": AgentRunStatus.SUCCEEDED, "input_summary": {"n": 1},
            "output_summary": {"n": 2}, "error": None}
    async with database.session_factory() as s, s.begin():
        assert await AgentRunRepository(s).record_finished(**args) is True
    async with database.session_factory() as s, s.begin():
        assert await AgentRunRepository(s).record_finished(
            **{**args, "status": AgentRunStatus.FAILED, "output_summary": {"n": 3}}) is False
    rows = await fetch(pg, "SELECT status::text, output_summary FROM agent_runs "
                           "WHERE job_id = %s", world.job)
    assert rows == [("succeeded", {"n": 2})]                  # first write wins, unchanged
    async with database.session_factory() as s:
        n = (await s.execute(sa.text("SELECT count(*) FROM agent_runs"))).scalar_one()
    assert n == 1
