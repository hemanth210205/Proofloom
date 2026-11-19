"""Researcher agent, offline (plan v6 §4, §8): queries from the materialized plan (question
fallback), the REAL Stage 5 ``TaskAcquisition`` over FakeStore + scripted search + scripted
fetcher, the idempotent ``research:{task}:x{n}:a1`` run record, ownership, privacy, and the
SQL of the record statement. No database, no network, no LLM."""

from __future__ import annotations

import copy
import dataclasses
import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from proofloom.agents import researcher
from proofloom.agents.errors import AgentError
from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
from proofloom.agents.researcher import (
    QUERY_POLICY_VERSION,
    ResearcherDeps,
    ResearcherInput,
    SqlResearcherStore,
    TaskView,
    planned_queries,
    research_scope,
)
from proofloom.core.config import (
    AgentSettings,
    EvidenceSettings,
    FetchSettings,
    LimitSettings,
    SearchSettings,
    Settings,
)
from proofloom.database.models.enums import AgentRunStatus
from proofloom.database.repositories.agent_runs import record_finished_stmt
from proofloom.research.pipeline import TaskAcquisition
from proofloom.research.store import TaskNotRunnableError
from proofloom.search.errors import SearchUnavailableError
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchResult
from tests.unit.agents_fakes import llm_settings
from tests.unit.research_fakes import FakeStore, Script, ScriptedFetcher
from tests.unit.search_fakes import ScriptedProvider, no_external_dns  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_external_dns")

OWNER = uuid.UUID("00000000-0000-4000-8000-0000000000aa")
Q1 = "How did solar panel efficiency change in 2026?"
Q2 = "Which solar module types are most efficient?"


def url(i: int) -> str:
    return f"https://site{i}.example/report"


def page(i: int) -> FetchResult:
    body = (f"Solar panel efficiency report {i}\n\nCommercial solar panel modules reached "
            f"{20 + i} percent efficiency in 2026, according to survey {i}.").encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


def make_plan(q1_queries: list[str] | None = None) -> dict[str, Any]:
    raw = json.dumps({"questions": [
        {"question": Q1, "queries": q1_queries if q1_queries is not None
         else ["solar efficiency 2026", "solar module record"]},
        {"question": Q2, "queries": []}]})
    plan, _ = build_plan(draft_schema(PlanLimits(2, 5, 300, 9, 400)).model_validate_json(raw),
                         attempt=1, limits=PlanLimits(2, 5, 300, 9, 400))
    return plan.to_json()


def settings(**agents: Any) -> Settings:
    return Settings(_env_file=None, llm=llm_settings(),  # type: ignore[call-arg]
                    agents=AgentSettings(**agents))


class FakeResearcherStore:
    """``SqlResearcherStore`` semantics: owner-scoped load, idempotent record."""

    def __init__(self) -> None:
        self.views: dict[uuid.UUID, tuple[uuid.UUID, TaskView]] = {}   # task -> (owner, view)
        self.records: dict[tuple[uuid.UUID, str], dict[str, Any]] = {}
        self.calls: list[str] = []
        self.fail_record = 0

    def add(self, owner: uuid.UUID, view: TaskView) -> None:
        self.views[view.task_id] = (owner, view)

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task_id: uuid.UUID) -> TaskView:
        self.calls.append("load")
        found = self.views.get(task_id)
        if found is None or found[0] != owner_id:
            raise AgentError("task_not_found")
        if found[1].job_id != job_id:
            raise AgentError("foreign_task")
        return copy.deepcopy(found[1])

    async def record(self, *, job_id: uuid.UUID, task_id: uuid.UUID, scope: str, key: str,
                     status: AgentRunStatus, input_summary: dict[str, Any],
                     output_summary: dict[str, Any], error: dict[str, Any] | None) -> bool:
        self.calls.append("record")
        if self.fail_record:
            self.fail_record -= 1
            raise RuntimeError("injected crash before the record committed")
        if (job_id, key) in self.records:
            return False                                       # ON CONFLICT DO NOTHING
        self.records[(job_id, key)] = {"task_id": task_id, "scope": scope, "status": status,
                                       "input_summary": input_summary,
                                       "output_summary": output_summary, "error": error}
        return True


class World:
    def __init__(self, *, plan: dict[str, Any] | None = None, hits: list[Any] | None = None,
                 provider: ScriptedProvider | None = None, **agent_settings: Any) -> None:
        self.stage5 = FakeStore()
        self.task = self.stage5.add_task(OWNER, Q1)
        self.job = self.task.job_id
        self.store = FakeResearcherStore()
        self.view = TaskView(self.job, self.task.id, "RQ-001", Q1, 0,
                             plan if plan is not None else make_plan())
        self.store.add(OWNER, self.view)
        self.provider = provider or ScriptedProvider(
            [[RawHit(u) for u in (hits or [url(1), url(2)])]])
        search = SearchService(self.provider,
                               SearchSettings(min_interval_seconds=0.0, max_retries=0),
                               allowed_ports=[80, 443])
        self.fetcher = ScriptedFetcher({url(i): Script(page(i)) for i in (1, 2)},
                                       store=self.stage5)
        self.acquisition = TaskAcquisition(
            self.stage5, search, self.fetcher, fetch=FetchSettings(concurrency=2),
            evidence=EvidenceSettings(),
            limits=LimitSettings(max_sources_per_task=5, max_fetches_per_task=12),
            deadline_seconds=30.0)
        self.deps = ResearcherDeps(self.acquisition, self.store, settings(**agent_settings))

    def inp(self, **kw: Any) -> ResearcherInput:
        return ResearcherInput(owner_id=OWNER, job_id=self.job, task_id=self.task.id, **kw)

    def queries_sent(self) -> list[str]:
        return [q for q, _ in self.provider.calls]


# ---------------------------------------------------------------- planned_queries


def test_planner_queries_are_used_in_plan_order() -> None:
    queries, source = planned_queries(make_plan(), question_key="RQ-001", question=Q1,
                                      max_query_chars=400)
    assert (queries, source) == (["solar efficiency 2026", "solar module record"], "planner")


def test_question_is_the_fallback_when_no_planned_query_survives() -> None:
    assert planned_queries(make_plan(), question_key="RQ-002", question=Q2,
                           max_query_chars=400) == ([Q2], "question")
    plan = make_plan()
    plan["questions"][0]["queries"] = ["!w", ":en"]           # stored, but unusable now
    assert planned_queries(plan, question_key="RQ-001", question=Q1,
                           max_query_chars=400) == ([Q1], "question")


def test_planned_queries_are_renormalized_and_deduplicated() -> None:
    plan = make_plan()
    plan["questions"][0]["queries"] = ["!g solar  efficiency", "solar efficiency"]
    assert planned_queries(plan, question_key="RQ-001", question=Q1,
                           max_query_chars=400) == (["solar efficiency"], "planner")


@pytest.mark.parametrize(("key", "question", "code"), [
    ("RQ-009", Q1, "task_not_in_plan"),
    ("RQ-001", Q2, "task_not_in_plan"),
    ("RQ-001", Q1 + " ", "task_not_in_plan"),
])
def test_task_must_match_its_planned_question_exactly(key: str, question: str,
                                                      code: str) -> None:
    with pytest.raises(AgentError) as err:
        planned_queries(make_plan(), question_key=key, question=question, max_query_chars=400)
    assert err.value.code == code


def test_missing_or_invalid_plan() -> None:
    with pytest.raises(AgentError) as err:
        planned_queries(None, question_key="RQ-001", question=Q1, max_query_chars=400)
    assert err.value.code == "plan_missing"
    bad = make_plan()
    bad["questions"][0]["key"] = "RQ-005"
    with pytest.raises(AgentError) as err:
        planned_queries(bad, question_key="RQ-001", question=Q1, max_query_chars=400)
    assert err.value.code == "invalid_plan"


def test_overlong_queries_are_dropped_against_the_search_limit() -> None:
    queries, source = planned_queries(make_plan(["a" * 60, "short query"]),
                                      question_key="RQ-001", question=Q1,
                                      max_query_chars=len(Q1))
    assert (queries, source) == (["short query"], "planner")


def test_research_scope_and_key_shape() -> None:
    task = uuid.UUID("00000000-0000-4000-8000-000000000123")
    scope = research_scope(task, 3)
    assert scope == f"research:{task}:x3" and len(scope) <= 64
    with pytest.raises(ValueError):
        research_scope(task, 0)


# ---------------------------------------------------------------- run over the real Stage 5


async def test_run_searches_the_planner_queries_and_records_the_execution() -> None:
    w = World()
    out = await researcher.run(w.inp(), deps=w.deps)
    assert w.queries_sent() == ["solar efficiency 2026", "solar module record"]
    assert (out.status, out.execution, out.reused, out.recorded) == ("completed", 1, False, True)
    assert out.execution_key == f"research:{w.task.id}:x1:a1"
    assert out.query_source == "planner" and out.queries == 2 and out.question_key == "RQ-001"
    assert out.evidence_inserted > 0 and out.counts["fetched"] == 2
    rec = w.store.records[(w.job, out.execution_key)]
    assert rec["status"] is AgentRunStatus.SUCCEEDED and rec["error"] is None
    assert rec["scope"] == f"research:{w.task.id}:x1" and rec["task_id"] == w.task.id
    assert rec["input_summary"] == {"version": QUERY_POLICY_VERSION, "query_source": "planner",
                                    "queries": 2, "rerun": False, "iteration": 0}
    assert rec["output_summary"]["execution"] == 1
    assert rec["output_summary"]["evidence_inserted"] == out.evidence_inserted
    assert w.store.calls == ["load", "record"]


async def test_question_fallback_reaches_the_search_provider() -> None:
    w = World(plan=make_plan([]))
    out = await researcher.run(w.inp(), deps=w.deps)
    assert w.queries_sent() == [Q1] and out.query_source == "question"


async def test_second_run_reuses_the_stage5_outcome_and_records_nothing_new() -> None:
    w = World()
    first = await researcher.run(w.inp(), deps=w.deps)
    again = await researcher.run(w.inp(), deps=w.deps)
    assert again.reused and not again.recorded and again.execution == 1
    assert again.execution_key == first.execution_key and len(w.queries_sent()) == 2
    assert len(w.store.records) == 1 and len(w.fetcher.started) == 2


async def test_rerun_is_a_new_stage5_execution_with_its_own_record() -> None:
    w = World()
    await researcher.run(w.inp(), deps=w.deps)
    out = await researcher.run(w.inp(rerun=True), deps=w.deps)
    assert (out.execution, out.reused, out.recorded) == (2, False, True)
    assert out.execution_key == f"research:{w.task.id}:x2:a1"
    assert sorted(k for _, k in w.store.records) == [f"research:{w.task.id}:x1:a1",
                                                     f"research:{w.task.id}:x2:a1"]
    assert len(w.queries_sent()) == 4


async def test_a_crash_before_the_record_is_repaired_by_the_next_call() -> None:
    w = World()
    w.store.fail_record = 1
    with pytest.raises(RuntimeError):
        await researcher.run(w.inp(), deps=w.deps)
    assert w.store.records == {}
    out = await researcher.run(w.inp(), deps=w.deps)
    assert out.reused and out.recorded and out.execution == 1
    assert len(w.queries_sent()) == 2                        # Stage 5 did not search again
    assert (w.job, f"research:{w.task.id}:x1:a1") in w.store.records


async def test_failed_research_is_recorded_as_failed_with_its_reason() -> None:
    w = World(provider=ScriptedProvider([SearchUnavailableError("connection_refused")]))
    out = await researcher.run(w.inp(), deps=w.deps)
    assert out.status == "failed" and out.reason
    rec = w.store.records[(w.job, out.execution_key)]
    assert rec["status"] is AgentRunStatus.FAILED
    assert rec["error"] == {"code": "research_failed", "reason": out.reason,
                            "retryable": False}


async def test_summaries_never_contain_question_or_query_text() -> None:
    w = World()
    await researcher.run(w.inp(), deps=w.deps)
    blob = json.dumps([{k: v for k, v in r.items() if k != "task_id" and k != "status"}
                       for r in w.store.records.values()], default=str).lower()
    for text in ("solar", "efficiency", "module", "2026?"):
        assert text not in blob


async def test_query_refinement_switched_on_is_refused_before_any_work() -> None:
    w = World(refine_queries=True)
    with pytest.raises(AgentError) as err:
        await researcher.run(w.inp(), deps=w.deps)
    assert err.value.code == "refine_queries_unsupported"
    assert w.store.calls == [] and w.provider.calls == []


@pytest.mark.parametrize(("change", "code"), [
    ({"owner_id": uuid.uuid4()}, "task_not_found"),
    ({"job_id": uuid.uuid4()}, "foreign_task"),
    ({"task_id": uuid.uuid4()}, "task_not_found"),
])
async def test_ownership_is_checked_before_stage5_runs(change: dict[str, Any],
                                                       code: str) -> None:
    w = World()
    fields = {"owner_id": OWNER, "job_id": w.job, "task_id": w.task.id} | change
    with pytest.raises(AgentError) as err:
        await researcher.run(ResearcherInput(**fields), deps=w.deps)
    assert err.value.code == code
    assert w.provider.calls == [] and w.store.records == {}


async def test_task_not_in_the_current_plan_is_refused_before_stage5() -> None:
    other = make_plan()
    other["questions"][0]["question"] = "A different question?"
    w = World(plan=other)
    with pytest.raises(AgentError) as err:
        await researcher.run(w.inp(), deps=w.deps)
    assert err.value.code == "task_not_in_plan" and w.provider.calls == []


async def test_stage5_errors_propagate_and_nothing_is_recorded() -> None:
    w = World()

    class Refusing:
        async def run(self, *a: Any, **kw: Any) -> Any:
            raise TaskNotRunnableError("evidence_cited")

    deps = ResearcherDeps(Refusing(), w.store, w.deps.settings)  # type: ignore[arg-type]
    with pytest.raises(TaskNotRunnableError):
        await researcher.run(w.inp(), deps=deps)
    assert w.store.records == {}


async def test_a_report_for_another_task_is_rejected() -> None:
    w = World()
    real = w.acquisition

    class Wrong:
        async def run(self, owner: uuid.UUID, task: uuid.UUID, **kw: Any) -> Any:
            report = await real.run(owner, task, **kw)
            return dataclasses.replace(report, task_id=uuid.uuid4())

    deps = ResearcherDeps(Wrong(), w.store, w.deps.settings)  # type: ignore[arg-type]
    with pytest.raises(AgentError) as err:
        await researcher.run(w.inp(), deps=deps)
    assert err.value.code == "invalid_report" and w.store.records == {}


# ---------------------------------------------------------------- SqlResearcherStore (offline)


class _Session:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def begin(self) -> _Session:
        self.log.append("begin")
        return self

    async def connection(self, *, execution_options: dict[str, Any]) -> None:
        self.log.append(f"isolation:{execution_options['isolation_level']}")


def _patch_repos(monkeypatch: pytest.MonkeyPatch, task: Any, plan: Any,
                 log: list[str]) -> None:
    class Research:
        def __init__(self, session: Any) -> None:
            pass

        async def get_task_for_owner(self, owner: uuid.UUID, task_id: uuid.UUID) -> Any:
            log.append("get_task_for_owner")
            return task if task is not None and owner == OWNER else None

    class Plans:
        def __init__(self, session: Any) -> None:
            pass

        async def get_plan(self, job_id: uuid.UUID) -> Any:
            log.append("get_plan")
            return plan

    monkeypatch.setattr(researcher, "ResearchRepository", Research)
    monkeypatch.setattr(researcher, "PlanRepository", Plans)


async def test_sql_store_load_is_owner_scoped_and_checks_the_job(
        monkeypatch: pytest.MonkeyPatch) -> None:
    job, task_id = uuid.uuid4(), uuid.uuid4()
    task = SimpleNamespace(id=task_id, job_id=job, question_key="RQ-001", question=Q1,
                           iteration=0)
    log: list[str] = []
    _patch_repos(monkeypatch, task, make_plan(), log)
    store = SqlResearcherStore(lambda: _Session(log))  # type: ignore[arg-type,return-value]
    view = await store.load(OWNER, job, task_id)
    assert (view.question_key, view.question, view.plan is not None) == ("RQ-001", Q1, True)
    assert log == ["begin", "isolation:READ COMMITTED", "get_task_for_owner", "get_plan"]
    with pytest.raises(AgentError) as err:
        await store.load(uuid.uuid4(), job, task_id)
    assert err.value.code == "task_not_found"
    with pytest.raises(AgentError) as err:
        await store.load(OWNER, uuid.uuid4(), task_id)
    assert err.value.code == "foreign_task"


def test_record_statement_is_idempotent_and_lease_free() -> None:
    from sqlalchemy.dialects import postgresql

    stmt = record_finished_stmt(job_id=uuid.uuid4(), task_id=uuid.uuid4(), agent="researcher",
                                scope="research:t:x1", key="research:t:x1:a1",
                                status=AgentRunStatus.SUCCEEDED, input_summary={},
                                output_summary={}, error=None)
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "ON CONFLICT (job_id, execution_key) DO NOTHING" in sql
    assert "lease_token" not in sql and "lease_expires_at" not in sql
    assert "clock_timestamp()" in sql and "RETURNING agent_runs.id" in sql
    with pytest.raises(ValueError):
        record_finished_stmt(job_id=uuid.uuid4(), task_id=None, agent="researcher",
                             scope="s", key="s:a1", status=AgentRunStatus.RUNNING,
                             input_summary={}, output_summary={}, error=None)
