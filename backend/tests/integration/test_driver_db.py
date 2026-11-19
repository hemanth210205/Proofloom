"""Stage 4.7 against the real PostgreSQL ``_test`` database: plan approvals
(``SqlApprovalStore`` + ``ApprovalRepository``), the sequential driver over the REAL agents
(``LiveAgents``) and the CLI commands.

The LLM, search provider and fetcher are scripted (no Ollama, no network). The LLM fake
answers by output-schema title, so a run is independent of call order and resumable.
CLI tests replace ``get_settings`` with settings whose DB URL is the guarded ``_test`` URL and
the LLM/search/fetch factories with the scripted ones.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from typing import Any

import psycopg
import pytest
from sqlalchemy.engine import make_url

from proofloom import cli
from proofloom.agents import planner
from proofloom.agents.driver import (
    AUTO_APPROVE_FEEDBACK,
    DriverDeps,
    LiveAgents,
    SqlApprovalStore,
    run_job,
)
from proofloom.agents.errors import AgentError
from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.core.config import AgentSettings, DatabaseSettings, SearchSettings, Settings
from proofloom.database.repositories.approvals import ApprovalRepository
from proofloom.database.session import Database
from proofloom.llm.errors import LLMUnavailableError
from proofloom.llm.service import LLMService
from proofloom.llm.types import ChatMessage, GenerationOptions, LLMResponse
from proofloom.research.pipeline import TaskAcquisition
from proofloom.research.sql_store import SqlAcquisitionStore
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from tests.integration.agent_seed import seed_job
from tests.integration.test_researcher_db import PLAN, Q1, Q2, fetch, page, url
from tests.integration.test_writer_db import SECTIONS, SUMMARY
from tests.unit.agents_fakes import llm_settings
from tests.unit.research_fakes import Script, ScriptedFetcher
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

SYNTH = {Q1: json.dumps({"findings": [{"statement": "Modules reached record efficiency.",
                                       "refs": ["E1"]}], "conflicts": [],
                         "gaps": ["Costs are not covered."]}),
         Q2: json.dumps({"findings": [{"statement": "Tandem cells lead.", "refs": ["E1"]}],
                         "conflicts": [], "gaps": []})}


class SchemaProvider:
    """Scripted LLM: the reply is chosen by the requested output schema's title."""

    name, model = "fake", "fake-model"

    def __init__(self, *, verdict: str = "supported",
                 fail: dict[str, BaseException] | None = None,
                 plans: Sequence[str] = (PLAN,)) -> None:
        self.verdict = verdict
        self.fail = dict(fail or {})
        self.plans = list(plans)
        self.calls: list[str] = []

    async def chat(self, messages: Sequence[ChatMessage], *, options: GenerationOptions,
                   json_schema: dict[str, Any] | None = None,
                   timeout_seconds: float | None = None) -> LLMResponse:
        title = (json_schema or {}).get("title", "")
        self.calls.append(title)
        await asyncio.sleep(0)
        if title in self.fail:
            raise self.fail[title]
        if title == "PlannerDraft":
            content = self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
        elif title == "SynthDraft":
            user = messages[-1].content
            content = SYNTH[Q1] if Q1 in user else SYNTH[Q2]
        elif title == "WriterSectionsDraft":
            content = SECTIONS
        elif title == "WriterSummaryDraft":
            content = SUMMARY
        elif title == "CriticVerdicts":
            n = json_schema["properties"]["verdicts"]["minItems"]  # type: ignore[index]
            content = json.dumps({"verdicts": [{"claim": f"C{i}", "verdict": self.verdict}
                                               for i in range(1, n + 1)]})
        else:
            raise AssertionError(f"unexpected schema {title!r}")
        return LLMResponse(content=content, model=self.model, done_reason="stop",
                           prompt_tokens=10, completion_tokens=10, total_seconds=0.01)

    async def health(self) -> Any:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None

    def count(self, title: str) -> int:
        return self.calls.count(title)


def settings(db_url: str | None = None, **agents: Any) -> Settings:
    kw: dict[str, Any] = {"llm": llm_settings(), "agents": AgentSettings(**agents)}
    if db_url is not None:
        assert (make_url(db_url).database or "").endswith("_test")        # never the dev DB
        kw["db"] = DatabaseSettings(url=db_url)
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


def search_service() -> SearchService:
    provider = ScriptedProvider([[RawHit(url(1)), RawHit(url(2))]] * 2
                                + [[RawHit(url(3)), RawHit(url(4))]])
    return SearchService(provider, SearchSettings(min_interval_seconds=0.0, max_retries=0),
                         allowed_ports=[80, 443])


def scripted_fetcher() -> ScriptedFetcher:
    return ScriptedFetcher({url(i): Script(page(i)) for i in (1, 2, 3, 4)})


class Rig:
    def __init__(self, db: Database, provider: SchemaProvider | None = None,
                 **agent_settings: Any) -> None:
        self.db = db
        self.provider = provider or SchemaProvider()
        self.settings = settings(**agent_settings)
        self.llm = LLMService(self.provider, self.settings.llm)
        acquisition = TaskAcquisition(SqlAcquisitionStore(db.session_factory), search_service(),
                                      scripted_fetcher(), fetch=self.settings.fetch,
                                      evidence=self.settings.evidence,
                                      limits=self.settings.limits, deadline_seconds=30.0)
        self.agents = LiveAgents(session_factory=db.session_factory, settings=self.settings,
                                 llm=self.llm, acquisition=acquisition)
        self.approvals = SqlApprovalStore(db.session_factory)
        self.deps = DriverDeps(self.agents, self.approvals)


async def new_job(pg: Any, tag: str = "d", *, with_plan: dict[str, Any] | None = None,
                  ) -> tuple[uuid.UUID, uuid.UUID]:
    world = await seed_job(pg, tag)
    await pg.execute("DELETE FROM research_tasks WHERE id = %s", (world.task,))
    await pg.execute("UPDATE research_jobs SET topic = 'Solar panels in 2026' WHERE id = %s",
                     (world.job,))
    if with_plan is not None:
        await pg.execute("UPDATE research_jobs SET plan = %s::jsonb WHERE id = %s",
                         (json.dumps(with_plan), world.job))
    await pg.commit()
    return world.user, world.job


def plan_json(attempt: int, questions: tuple[str, ...] = (Q1, Q2)) -> dict[str, Any]:
    raw = json.dumps({"questions": [{"question": q, "queries": []} for q in questions]})
    limits = PlanLimits(2, 5, 300, 2, 400)
    return build_plan(draft_schema(limits).model_validate_json(raw), attempt=attempt,
                      limits=limits)[0].to_json()


async def approvals(pg: Any, job: uuid.UUID) -> list[dict[str, Any]]:
    rows = await fetch(pg, "SELECT id, status::text, plan_snapshot, edited_plan, feedback, "
                           "interrupt_id, decided_by, decided_at FROM approvals WHERE "
                           "job_id = %s ORDER BY created_at, id", job)
    keys = ("id", "status", "plan_snapshot", "edited_plan", "feedback", "interrupt_id",
            "decided_by", "decided_at")
    return [dict(zip(keys, r, strict=True)) for r in rows]


async def job_row(pg: Any, job: uuid.UUID) -> tuple[Any, ...]:
    return (await fetch(pg, "SELECT status::text, error, plan FROM research_jobs "
                            "WHERE id = %s", job))[0]


async def approval_events(pg: Any, job: uuid.UUID) -> list[tuple[Any, ...]]:
    return await fetch(pg, "SELECT event_type, payload FROM research_events WHERE "
                           "job_id = %s AND agent_name = 'driver' ORDER BY seq", job)


async def set_plan(pg: Any, job: uuid.UUID, plan: dict[str, Any]) -> None:
    await pg.execute("UPDATE research_jobs SET plan = %s::jsonb WHERE id = %s",
                     (json.dumps(plan), job))
    await pg.commit()


async def waiting_on_locks(pg: Any) -> int:
    return int((await fetch(pg, "SELECT count(*) FROM pg_stat_activity WHERE "
                                "wait_event_type = 'Lock' AND datname = "
                                "current_database()"))[0][0])


# ================================================================ approval store


async def test_request_and_approve_record_every_audit_column(pg: Any,
                                                             database: Database) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    view = await store.request(owner, job)
    (row,) = await approvals(pg, job)
    assert (row["id"], row["status"], row["interrupt_id"]) == (view.id, "pending", "plan:a1")
    assert row["plan_snapshot"] == (await job_row(pg, job))[2]
    assert (row["edited_plan"], row["feedback"], row["decided_by"], row["decided_at"]) == (
        None, None, None, None)
    assert (await job_row(pg, job))[0] == "awaiting_approval"
    await store.decide(owner, job, approve=True, decided_by=owner, feedback="  Fine   by me ")
    (row,) = await approvals(pg, job)
    assert (row["status"], row["feedback"], row["decided_by"]) == ("approved", "Fine by me",
                                                                   owner)
    assert row["decided_at"] is not None and row["edited_plan"] is None
    assert (await job_row(pg, job))[0] == "running"
    evts = await approval_events(pg, job)
    assert [e[0] for e in evts] == ["approval.requested", "approval.decided"]
    assert evts[1][1] == {"approval_id": str(view.id), "plan_attempt": 1, "status": "approved",
                          "auto": False}
    assert "fine" not in json.dumps([e[1] for e in evts]).lower()


async def test_reject_repeat_opposite_and_missing(pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    with pytest.raises(AgentError) as err:
        await store.decide(owner, job, approve=True, decided_by=owner)
    assert err.value.code == "approval_missing"
    await store.request(owner, job)
    first = await store.decide(owner, job, approve=False, decided_by=owner, feedback="No")
    status, error, _ = await job_row(pg, job)
    assert (status, error) == ("failed", {"code": "plan_rejected", "reason": None,
                                          "retryable": False})
    before = await approvals(pg, job)
    assert await store.decide(owner, job, approve=False, decided_by=owner) == first
    with pytest.raises(AgentError) as err:
        await store.decide(owner, job, approve=True, decided_by=owner)
    assert err.value.code == "approval_already_decided"
    assert await approvals(pg, job) == before


async def test_replanning_supersedes_only_pending_never_decided_rows(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    await store.request(owner, job)
    await set_plan(pg, job, plan_json(2, ("What is A?", "What is B?")))
    await store.request(owner, job)
    rows = await approvals(pg, job)
    assert [(r["status"], r["interrupt_id"]) for r in rows] == [("superseded", "plan:a1"),
                                                                ("pending", "plan:a2")]
    assert rows[0]["decided_by"] is None and rows[0]["decided_at"] is not None
    await store.decide(owner, job, approve=True, decided_by=owner)
    await set_plan(pg, job, plan_json(3, ("What is C?", "What is D?")))
    await store.request(owner, job)
    rows = await approvals(pg, job)
    assert [r["status"] for r in rows] == ["superseded", "approved", "pending"]


async def test_a_stale_pending_approval_is_superseded_and_never_approved(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    await store.request(owner, job)
    await set_plan(pg, job, plan_json(2, ("What is A?", "What is B?")))
    with pytest.raises(AgentError) as err:
        await store.decide(owner, job, approve=True, decided_by=owner)
    assert err.value.code == "stale_approval"
    (row,) = await approvals(pg, job)
    assert row["status"] == "superseded" and row["decided_by"] is None       # committed
    assert (await job_row(pg, job))[0] == "awaiting_approval"


@pytest.mark.parametrize(("plan", "code"), [(None, "plan_missing"),
                                            ({"format": "x"}, "invalid_plan")])
async def test_missing_or_invalid_plans_and_wrong_owners(pg: Any, database: Database,
                                                         plan: Any, code: str) -> None:
    owner, job = await new_job(pg, with_plan=plan)
    store = SqlApprovalStore(database.session_factory)
    with pytest.raises(AgentError) as err:
        await store.request(owner, job)
    assert err.value.code == code
    with pytest.raises(AgentError) as err:
        await store.request(uuid.uuid4(), job)
    assert err.value.code == "job_not_found"
    assert await approvals(pg, job) == []


async def test_concurrent_requests_create_exactly_one_pending_row(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    views = await asyncio.gather(*[store.request(owner, job) for _ in range(6)])
    assert len({v.id for v in views}) == 1
    rows = await approvals(pg, job)
    assert [r["status"] for r in rows] == ["pending"]
    assert [e[0] for e in await approval_events(pg, job)] == ["approval.requested"]
    with pytest.raises(psycopg.errors.UniqueViolation):            # the index itself
        await pg.execute("INSERT INTO approvals (job_id, status, plan_snapshot) "
                         "VALUES (%s, 'pending', '{}')", (job,))
    await pg.rollback()


@pytest.mark.parametrize("opposite", [False, True])
async def test_concurrent_decisions_resolve_to_exactly_one_outcome(
        pg: Any, database: Database, opposite: bool) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    await store.request(owner, job)
    choices = [True, False] * 3 if opposite else [True] * 6
    results = await asyncio.gather(*[store.decide(owner, job, approve=a, decided_by=owner)
                                     for a in choices], return_exceptions=True)
    (row,) = await approvals(pg, job)
    status = (await job_row(pg, job))[0]
    assert (row["status"], status) in (("approved", "running"), ("rejected", "failed"))
    won = row["status"] == "approved"
    for choice, result in zip(choices, results, strict=True):
        if choice == won:
            assert not isinstance(result, BaseException) and result.id == row["id"]
        else:
            assert isinstance(result, AgentError)
            assert result.code == "approval_already_decided"
    decided = [e for e in await approval_events(pg, job) if e[0] == "approval.decided"]
    assert len(decided) == 1


async def test_a_held_job_row_lock_makes_a_request_wait(pg: Any, database: Database,
                                                        psycopg_url: str) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    async with await psycopg.AsyncConnection.connect(psycopg_url) as other:
        await other.execute("SELECT id FROM research_jobs WHERE id = %s FOR NO KEY UPDATE",
                            (job,))
        pending = asyncio.create_task(store.request(owner, job))
        for _ in range(200):
            if await waiting_on_locks(pg):
                break
            await asyncio.sleep(0.025)
        assert await waiting_on_locks(pg) == 1 and not pending.done()
        await other.rollback()
    assert (await pending).status.value == "pending"


@pytest.mark.parametrize("boundary", ["set_status", "set_job_status"])
async def test_an_injected_failure_rolls_the_decision_back(
        pg: Any, database: Database, monkeypatch: pytest.MonkeyPatch, boundary: str) -> None:
    owner, job = await new_job(pg, with_plan=plan_json(1))
    store = SqlApprovalStore(database.session_factory)
    await store.request(owner, job)
    real = getattr(ApprovalRepository, boundary)

    async def crash(self: ApprovalRepository, *a: Any, **kw: Any) -> None:
        await real(self, *a, **kw)
        raise RuntimeError(f"crash after {boundary}")

    monkeypatch.setattr(ApprovalRepository, boundary, crash)
    with pytest.raises(RuntimeError):
        await store.decide(owner, job, approve=True, decided_by=owner)
    (row,) = await approvals(pg, job)
    assert (row["status"], row["decided_by"], row["decided_at"]) == ("pending", None, None)
    assert (await job_row(pg, job))[0] == "awaiting_approval"
    assert [e[0] for e in await approval_events(pg, job)] == ["approval.requested"]


# ================================================================ driver (real agents)


async def counts(pg: Any, job: uuid.UUID) -> dict[str, Any]:
    q = {"tasks": "SELECT count(*) FROM research_tasks WHERE job_id = %s",
         "reports": "SELECT count(*) FROM reports WHERE job_id = %s",
         "revisions": "SELECT count(*) FROM report_revisions rv JOIN reports r ON "
                      "r.id = rv.report_id WHERE r.job_id = %s",
         "approvals": "SELECT count(*) FROM approvals WHERE job_id = %s",
         "runs": "SELECT count(*) FROM agent_runs WHERE job_id = %s"}
    return {k: (await fetch(pg, sql, job))[0][0] for k, sql in q.items()}


async def agent_order(pg: Any, job: uuid.UUID) -> list[str]:
    rows = await fetch(pg, "SELECT agent_name FROM agent_runs WHERE job_id = %s "
                           "ORDER BY started_at, execution_key", job)
    return [r[0] for r in rows]


async def test_manual_approval_then_resume_runs_every_agent_in_order(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database)
    first = await run_job(owner, job, deps=rig.deps)
    assert first.stage == "awaiting_approval" and rig.provider.calls == ["PlannerDraft"]
    assert (await counts(pg, job))["tasks"] == 0                   # nothing materialized
    await rig.approvals.decide(owner, job, approve=True, decided_by=owner)
    result = await run_job(owner, job, deps=rig.deps)
    assert (result.stage, result.tasks, result.version, result.score) == ("approved", 2, 1, 100)
    assert await agent_order(pg, job) == ["planner", "researcher", "researcher", "synthesizer",
                                          "synthesizer", "writer", "critic"]
    assert rig.provider.count("PlannerDraft") == 1                 # reused on resume
    rep = await fetch(pg, "SELECT status::text, approved_version, current_version FROM "
                          "reports WHERE job_id = %s", job)
    assert rep == [("approved", 1, 1)]
    (row,) = await approvals(pg, job)
    assert (row["status"], row["decided_by"], row["feedback"]) == ("approved", owner, None)


async def test_auto_approve_uses_the_same_path_and_resume_duplicates_nothing(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database)
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert result.stage == "approved"
    (row,) = await approvals(pg, job)
    assert (row["status"], row["decided_by"], row["feedback"]) == (
        "approved", owner, AUTO_APPROVE_FEEDBACK)
    decided = [e for e in await approval_events(pg, job) if e[0] == "approval.decided"]
    assert decided[0][1]["auto"] is True
    before, calls = await counts(pg, job), list(rig.provider.calls)
    again = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert again.stage == "approved" and await counts(pg, job) == before
    assert rig.provider.calls == calls                             # no LLM call at all


async def test_a_new_plan_attempt_supersedes_the_old_pending_approval(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    other_plan = json.dumps({"questions": [{"question": "What is A?", "queries": []},
                                           {"question": "What is B?", "queries": []}]})
    rig = Rig(database, SchemaProvider(plans=(PLAN, other_plan)))
    await run_job(owner, job, deps=rig.deps)
    store = SqlAgentStore(database.session_factory,
                          {"planner": planner.PlannerDomain(PlanLimits.from_settings(
                              rig.settings))})
    await planner.run(planner.PlannerInput(job_id=job, topic="Solar"), force=True,
                      deps=planner.PlannerDeps(rig.llm, AgentRunRecorder(store, lease_seconds=60),
                                               rig.settings))
    result = await run_job(owner, job, deps=rig.deps)
    assert (result.stage, result.plan_attempt) == ("awaiting_approval", 2)
    rows = await approvals(pg, job)
    assert [(r["status"], r["interrupt_id"]) for r in rows] == [("superseded", "plan:a1"),
                                                                ("pending", "plan:a2")]


async def test_rejection_stops_the_driver_and_fails_the_job(pg: Any,
                                                            database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database)
    await run_job(owner, job, deps=rig.deps)
    await rig.approvals.decide(owner, job, approve=False, decided_by=owner)
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert result.stage == "plan_rejected" and (await job_row(pg, job))[0] == "failed"
    assert (await counts(pg, job))["tasks"] == 0 and rig.provider.calls == ["PlannerDraft"]


async def test_the_driver_stops_at_the_critic_decision_without_a_revision_loop(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database, SchemaProvider(verdict="unsupported"))
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert result.stage == "revision_requested" and result.version == 1
    again = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert again.stage == "revision_requested"
    c = await counts(pg, job)
    assert (c["reports"], c["revisions"]) == (1, 1)
    assert rig.provider.count("WriterSectionsDraft") == 1
    assert rig.provider.count("CriticVerdicts") == 1               # final review reused


async def test_a_competing_runner_gets_lease_held_until_the_lease_expires(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database)
    store = SqlAgentStore(database.session_factory,
                          {"planner": planner.PlannerDomain(PlanLimits.from_settings(
                              rig.settings))})
    held = await store.start(job_id=job, agent="planner", scope="planner",
                             lease_token=uuid.uuid4(), lease_seconds=1.0, input_summary={})
    assert not hasattr(held, "result")
    result = await run_job(owner, job, deps=rig.deps)
    assert (result.stage, result.code) == ("lease_held", "lease_held")
    expires = (await fetch(pg, "SELECT extract(epoch FROM lease_expires_at) FROM agent_runs "
                               "WHERE job_id = %s", job))[0][0]
    assert result.lease_expires_at == pytest.approx(float(expires), abs=0.01)
    assert rig.provider.calls == []
    await asyncio.sleep(1.2)                                       # the lease expires
    taken = await run_job(owner, job, deps=rig.deps)
    assert taken.stage == "awaiting_approval"                      # takeover, same attempt
    keys = await fetch(pg, "SELECT execution_key, status::text FROM agent_runs WHERE "
                           "job_id = %s", job)
    assert keys == [("planner:a1", "succeeded")]


async def test_agent_failures_and_wrong_owners_are_reported_as_codes(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg)
    rig = Rig(database, SchemaProvider(fail={"SynthDraft": LLMUnavailableError("x")}))
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert (result.stage, result.code) == ("failed", "llm_unavailable")
    failed = await fetch(pg, "SELECT status::text FROM agent_runs WHERE job_id = %s AND "
                             "agent_name = 'synthesizer'", job)
    assert failed == [("failed",)]
    assert (await counts(pg, job))["reports"] == 0
    wrong = await run_job(uuid.uuid4(), job, deps=rig.deps, auto_approve=True)
    assert (wrong.stage, wrong.code) == ("failed", "job_not_found")


# ================================================================ CLI (test DB only)


class _FakeSafeFetcher:
    def __init__(self, *a: Any, **kw: Any) -> None:
        self.inner = scripted_fetcher()

    async def __aenter__(self) -> ScriptedFetcher:
        return self.inner

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, clean_db: str, psycopg_url: str) -> Any:
    from proofloom.core import config
    from proofloom.llm import factory as llm_factory
    from proofloom.search import factory as search_factory
    from proofloom.tools import fetcher as fetcher_module

    test_settings = settings(clean_db)
    provider = SchemaProvider()
    monkeypatch.setattr(config, "get_settings", lambda: test_settings)
    monkeypatch.setattr(llm_factory, "create_llm_service",
                        lambda s: LLMService(provider, s.llm))
    monkeypatch.setattr(search_factory, "build_search_service", lambda s: search_service())
    monkeypatch.setattr(fetcher_module, "SafeFetcher", _FakeSafeFetcher)
    emails: dict[str, uuid.UUID] = {}
    with psycopg.connect(psycopg_url, autocommit=True) as conn:
        for tag in ("alice", "bob"):
            email = f"{tag}-{uuid.uuid4().hex[:6]}@test.dev"
            emails[tag] = conn.execute("INSERT INTO users (email, password_hash) VALUES "
                                       "(%s, 'x') RETURNING id", (email,)).fetchone()[0]
            emails[f"{tag}_email"] = email  # type: ignore[assignment]
    yield emails, provider, psycopg_url
    with psycopg.connect(psycopg_url, autocommit=True) as conn:
        conn.execute("TRUNCATE users, audit_logs, research_projects, research_jobs, sources "
                     "RESTART IDENTITY CASCADE")


def run_cli(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, Any, str]:
    from proofloom.core import config
    url = config.get_settings().db.url.get_secret_value()
    assert make_url(url).database == "proofloom_test"             # asserted before EVERY run
    code = cli.main(argv)
    out = capsys.readouterr()
    body = json.loads(out.out) if out.out.strip().startswith("{") else None
    return code, body, out.err


def test_cli_run_job_decide_plan_and_resume_job(cli_env: Any,
                                                capsys: pytest.CaptureFixture[str]) -> None:
    users, provider, psycopg_url = cli_env
    alice = users["alice_email"]
    code, body, _ = run_cli(capsys, ["run-job", "--user", alice, "--topic", "Solar panels"])
    assert code == 0 and body["stage"] == "awaiting_approval"
    job = body["job_id"]
    with psycopg.connect(psycopg_url) as conn:
        owner = conn.execute("SELECT owner_id::text, status::text FROM research_jobs WHERE "
                             "id = %s", (job,)).fetchone()
    assert owner == (str(users["alice"]), "awaiting_approval")
    code, _, err = run_cli(capsys, ["decide-plan", "--user", users["bob_email"], job,
                                    "--approve"])
    assert (code, err.strip()) == (2, "error: job_not_found")      # owner-scoped
    code, _, err = run_cli(capsys, ["decide-plan", "--user", "nobody@test.dev", job,
                                    "--approve"])
    assert (code, err.strip()) == (2, "error: unknown user")
    code, body, _ = run_cli(capsys, ["decide-plan", "--user", alice, job, "--approve",
                                     "--feedback", "ok"])
    assert code == 0 and (body["status"], body["plan_attempt"]) == ("approved", 1)
    code, _, err = run_cli(capsys, ["decide-plan", "--user", alice, job, "--reject"])
    assert (code, err.strip()) == (1, "error: approval_already_decided")
    code, body, _ = run_cli(capsys, ["resume-job", "--user", alice, job])
    assert code == 0 and (body["stage"], body["version"], body["tasks"]) == ("approved", 1, 2)
    code, body, _ = run_cli(capsys, ["resume-job", "--user", users["bob_email"], job])
    assert (code, body["stage"], body["code"]) == (1, "failed", "job_not_found")
    assert provider.count("PlannerDraft") == 1


def test_cli_run_job_auto_approve(cli_env: Any, capsys: pytest.CaptureFixture[str]) -> None:
    users, _, psycopg_url = cli_env
    code, body, _ = run_cli(capsys, ["run-job", "--user", users["alice_email"], "--topic",
                                     "Solar panels", "--auto-approve"])
    assert code == 0 and body["stage"] == "approved" and body["score"] == 100
    with psycopg.connect(psycopg_url) as conn:
        row = conn.execute("SELECT status::text, feedback FROM approvals WHERE job_id = %s",
                           (body["job_id"],)).fetchone()
    assert row == ("approved", AUTO_APPROVE_FEEDBACK)
    code, _, err = run_cli(capsys, ["run-job", "--user", "nobody@test.dev", "--topic", "X"])
    assert (code, err.strip()) == (2, "error: unknown user")
