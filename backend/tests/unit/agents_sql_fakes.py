"""Offline doubles for exercising ``SqlAgentStore`` / ``WriterDomain`` control flow WITHOUT a
database: an in-memory "database" with transactional rollback, a session factory that records
isolation levels and statement order, and repository fakes with the SAME method signatures and
lease semantics as ``AgentRunRepository`` / ``EventRepository`` / ``ReportRepository``.

The SQL itself is covered statically (compiled statements) and against PostgreSQL by the
integration tests. ``install(monkeypatch)`` swaps the repositories inside agents.sql_store.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest

from proofloom.agents import sql_store
from proofloom.agents.citations import provenance
from proofloom.database.models.enums import AgentRunStatus, ReportStatus, TaskStatus
from proofloom.database.repositories.agent_runs import ScopeRun
from proofloom.database.repositories.plans import PlanTask
from proofloom.database.repositories.reports import ReportState
from proofloom.database.repositories.synthesis import EvidenceItem, TaskState
from proofloom.research.types import EventRow
from tests.unit.agents_fakes import FakeClock


@dataclass
class FakeDB:
    clock: FakeClock = field(default_factory=FakeClock)
    jobs: set[uuid.UUID] = field(default_factory=set)
    tasks: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)        # task -> job
    runs: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    sources: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    reports: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    revisions: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    claims: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    claim_evidence: list[dict[str, Any]] = field(default_factory=list)
    plans: dict[uuid.UUID, dict[str, Any] | None] = field(default_factory=dict)  # job -> plan
    plan_attempts: dict[uuid.UUID, int] = field(default_factory=dict)
    plan_tasks: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)  # research_tasks
    task_states: dict[uuid.UUID, tuple[uuid.UUID, Any, dict[str, Any]]] = field(
        default_factory=dict)                                   # task -> (job, status, summary)
    job_owner: dict[uuid.UUID, uuid.UUID] = field(default_factory=dict)
    job_status: dict[uuid.UUID, Any] = field(default_factory=dict)
    job_error: dict[uuid.UUID, Any] = field(default_factory=dict)
    approvals: list[dict[str, Any]] = field(default_factory=list)     # insertion order
    # binding inputs: job topic / description, and the question metadata of the tasks in
    # ``task_states`` (``plan_tasks`` rows are used when a task has no entry here)
    job_topic: dict[uuid.UUID, str] = field(default_factory=dict)
    job_description: dict[uuid.UUID, str | None] = field(default_factory=dict)
    task_meta: dict[uuid.UUID, dict[str, Any]] = field(default_factory=dict)
    log: list[tuple[Any, ...]] = field(default_factory=list)                # NOT rolled back
    transactions: list[str] = field(default_factory=list)                    # isolation per tx

    _STATE = ("jobs", "tasks", "runs", "events", "evidence", "sources", "reports", "revisions",
              "claims", "claim_evidence", "plans", "plan_attempts", "plan_tasks",
              "task_states", "job_owner", "job_status", "job_error", "approvals",
              "job_topic", "job_description", "task_meta")

    def snapshot(self) -> dict[str, Any]:
        return {k: copy.deepcopy(getattr(self, k)) for k in self._STATE}

    def restore(self, snap: dict[str, Any]) -> None:
        for k, v in snap.items():
            setattr(self, k, v)

    def now(self) -> float:
        return self.clock()

    def keys(self, job_id: uuid.UUID) -> list[str]:
        return [e["key"] for e in self.events if e["job_id"] == job_id]


class FakeSession:
    def __init__(self, db: FakeDB) -> None:
        self.db = db
        self.isolation: str | None = None
        self.statements = 0
        self.read_only = False

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[None]:
        snap = self.db.snapshot()
        self.db.log.append(("begin",))
        try:
            yield
        except BaseException:
            self.db.restore(snap)
            self.db.log.append(("rollback",))
            raise
        self.db.log.append(("commit",))

    async def connection(self, *, execution_options: dict[str, Any]) -> None:
        assert self.statements == 0, "isolation must be set before the first statement"
        self.isolation = execution_options["isolation_level"]
        self.db.transactions.append(self.isolation)
        self.db.log.append(("isolation", self.isolation))

    def stmt(self, name: str, *args: Any) -> None:
        assert self.isolation is not None, f"{name} ran before the isolation level was set"
        self.statements += 1
        self.db.log.append((name, *args))

    async def execute(self, statement: Any, *args: Any) -> None:
        """Only ``SET TRANSACTION READ ONLY`` is executed directly by agent code."""
        text = str(statement)
        assert text == "SET TRANSACTION READ ONLY", text
        assert self.statements == 0, "READ ONLY must precede the first data statement"
        self.stmt("set_read_only")
        self.read_only = True

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class FakeSessionFactory:
    def __init__(self, db: FakeDB) -> None:
        self.db = db

    def __call__(self) -> FakeSession:
        return FakeSession(self.db)


def _dt(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, UTC)


class FakeAgentRunRepository:
    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def lock_job(self, job_id: uuid.UUID) -> bool:
        self.s.stmt("lock_job", job_id)
        return job_id in self.db.jobs

    async def lock_task(self, task_id: uuid.UUID, job_id: uuid.UUID) -> bool:
        self.s.stmt("lock_task", task_id)
        return self.db.tasks.get(task_id) == job_id

    async def runs_for_scope(self, job_id: uuid.UUID, scope: str) -> list[ScopeRun]:
        self.s.stmt("runs_for_scope", scope)
        return [ScopeRun(i, r["key"], r["status"], r["task_id"]) for i, r in self.db.runs.items()
                if r["job_id"] == job_id and r["scope"] == scope and r["key"] is not None]

    async def insert(self, *, job_id: uuid.UUID, task_id: uuid.UUID | None, agent: str,
                     scope: str, key: str, lease_token: uuid.UUID, lease_seconds: float,
                     input_summary: dict[str, Any], model_name: str | None = None) -> uuid.UUID:
        self.s.stmt("insert_run", key)
        assert not any(r["job_id"] == job_id and r["key"] == key for r in self.db.runs.values()), \
            "UNIQUE(job_id, execution_key)"
        run_id = uuid.uuid4()
        self.db.runs[run_id] = {"job_id": job_id, "task_id": task_id, "agent": agent,
                                "scope": scope, "key": key, "status": AgentRunStatus.RUNNING,
                                "token": lease_token, "expires": self.db.now() + lease_seconds,
                                "input_summary": copy.deepcopy(input_summary), "outcome": None}
        return run_id

    async def lease_live(self, run_id: uuid.UUID) -> tuple[bool, datetime | None]:
        self.s.stmt("lease_live", run_id)
        r = self.db.runs.get(run_id)
        if r is None or r["status"] is not AgentRunStatus.RUNNING or r["expires"] is None:
            return False, None
        return r["expires"] > self.db.now(), _dt(r["expires"])

    async def takeover(self, run_id: uuid.UUID, *, new_token: uuid.UUID,
                       lease_seconds: float) -> int | None:
        self.s.stmt("takeover", run_id)
        r = self.db.runs.get(run_id)
        if (r is None or r["status"] is not AgentRunStatus.RUNNING or r["expires"] is None
                or r["expires"] > self.db.now()):
            return None
        r["token"], r["expires"] = new_token, self.db.now() + lease_seconds
        n = int(r["input_summary"].get("takeovers", 0)) + 1
        r["input_summary"]["takeovers"] = n
        return n

    def _guard(self, run_id: uuid.UUID, token: uuid.UUID) -> dict[str, Any] | None:
        r = self.db.runs.get(run_id)
        if (r is None or r["status"] is not AgentRunStatus.RUNNING or r["token"] != token
                or r["expires"] is None or not r["expires"] > self.db.now()):
            return None
        return r

    async def renew(self, run_id: uuid.UUID, *, lease_token: uuid.UUID,
                    lease_seconds: float) -> bool:
        self.s.stmt("renew", run_id)
        r = self._guard(run_id, lease_token)
        if r is None:
            return False
        r["expires"] = self.db.now() + lease_seconds
        return True

    async def finish(self, run_id: uuid.UUID, *, lease_token: uuid.UUID,
                     status: AgentRunStatus, duration_ms: int, retry_count: int,
                     token_usage: dict[str, Any] | None, output_summary: dict[str, Any],
                     error: dict[str, Any] | None) -> bool:
        self.s.stmt("finish", status.value)
        r = self._guard(run_id, lease_token)
        if r is None:
            return False
        r["status"], r["token"], r["expires"] = status, None, None
        r["outcome"] = {"duration_ms": duration_ms, "retry_count": retry_count,
                        "token_usage": token_usage, "output_summary": output_summary,
                        "error": error}
        return True


class FakeEventRepository:
    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def append(self, job_id: uuid.UUID, rows: Sequence[EventRow]) -> int:
        inserted = 0
        for row in rows:
            self.s.stmt("event", row.idempotency_key)
            if any(e["job_id"] == job_id and e["key"] == row.idempotency_key
                   for e in self.db.events):
                continue
            self.db.events.append({"job_id": job_id, "type": row.event_type,
                                   "key": row.idempotency_key,
                                   "payload": copy.deepcopy(row.payload),
                                   "agent": row.agent_name})
            inserted += 1
        return inserted


class FakeReportRepository:
    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def lock_cited_evidence(self, evidence_ids: Sequence[uuid.UUID],
                                  ) -> list[tuple[uuid.UUID, uuid.UUID]]:
        self.s.stmt("lock_evidence", tuple(evidence_ids))
        return [(i, self.db.evidence[i]["source_id"]) for i in sorted(evidence_ids)
                if i in self.db.evidence]

    async def lock_sources(self, source_ids: Sequence[uuid.UUID]) -> list[uuid.UUID]:
        present = [i for i in source_ids if i in self.db.sources]
        ordered = sorted(present, key=lambda i: self.db.sources[i]["url_hash"])
        self.s.stmt("lock_sources", tuple(ordered))
        return ordered

    async def citation_rows(self, evidence_ids: Sequence[uuid.UUID]) -> list[dict[str, Any]]:
        self.s.stmt("citation_rows", tuple(evidence_ids))
        rows = []
        for i in sorted(evidence_ids):
            e = self.db.evidence.get(i)
            if e is None:
                continue
            src = self.db.sources[e["source_id"]]
            ehash = e["extraction_metadata"].get("source_content_hash")
            ehash = ehash if isinstance(ehash, str) else None
            rows.append({"evidence_id": i, "job_id": e["job_id"], "task_id": e["task_id"],
                         "source_id": e["source_id"], "passage": e["passage"],
                         "passage_hash": e["passage_hash"],
                         "evidence_collected_at": _dt(1_700_000_000.0),
                         "evidence_source_hash": ehash,
                         "source_content_hash_at_write": src["content_hash"],
                         "url": src["url"], "title": src["title"], "domain": src["domain"],
                         "publication_date": None, "retrieved_at": _dt(1_700_000_100.0),
                         "provenance": provenance(ehash, src["content_hash"]).value})
        return rows

    async def report_for_job(self, job_id: uuid.UUID) -> ReportState | None:
        self.s.stmt("report_for_job")
        for i, r in self.db.reports.items():
            if r["job_id"] == job_id:
                return ReportState(i, r["current_version"], r["approved_version"], r["status"])
        return None

    async def revision_ref(self, job_id: uuid.UUID, version: int,
                           ) -> tuple[uuid.UUID, uuid.UUID] | None:
        self.s.stmt("revision_ref", version)
        for rid, rev in self.db.revisions.items():
            rep = self.db.reports[rev["report_id"]]
            if rep["job_id"] == job_id and rev["version"] == version:
                return rev["report_id"], rid
        return None

    async def insert_report(self, *, job_id: uuid.UUID, title: str) -> uuid.UUID:
        self.s.stmt("insert_report")
        assert not any(r["job_id"] == job_id for r in self.db.reports.values()), "UNIQUE(job)"
        i = uuid.uuid4()
        self.db.reports[i] = {"job_id": job_id, "title": title, "current_version": 0,
                              "approved_version": None, "status": ReportStatus.DRAFT}
        return i

    async def insert_revision(self, *, report_id: uuid.UUID, version: int,
                              content: dict[str, Any], markdown: str) -> uuid.UUID:
        self.s.stmt("insert_revision", version)
        assert not any(r["report_id"] == report_id and r["version"] == version
                       for r in self.db.revisions.values()), "UNIQUE(report, version)"
        i = uuid.uuid4()
        self.db.revisions[i] = {"report_id": report_id, "version": version,
                                "content": copy.deepcopy(dict(content)), "markdown": markdown}
        return i

    async def insert_claim(self, *, job_id: uuid.UUID, report_id: uuid.UUID,
                           revision_id: uuid.UUID, section: str, claim_text: str) -> uuid.UUID:
        self.s.stmt("insert_claim")
        assert self.db.reports[report_id]["job_id"] == job_id, "fk_research_claims_report_job"
        assert self.db.revisions[revision_id]["report_id"] == report_id
        i = uuid.uuid4()
        self.db.claims[i] = {"job_id": job_id, "report_id": report_id,
                             "revision_id": revision_id, "section": section,
                             "claim_text": claim_text}
        return i

    async def insert_claim_evidence(self, *, job_id: uuid.UUID, claim_id: uuid.UUID,
                                    evidence_ids: Sequence[uuid.UUID]) -> None:
        self.s.stmt("insert_claim_evidence", len(evidence_ids))
        for e in evidence_ids:
            assert self.db.evidence[e]["job_id"] == job_id, "fk_claim_evidence_evidence_job"
            self.db.claim_evidence.append({"claim_id": claim_id, "evidence_id": e,
                                           "job_id": job_id})

    async def set_current_version(self, report_id: uuid.UUID, version: int) -> None:
        self.s.stmt("set_current_version", version)
        self.db.reports[report_id]["current_version"] = version
        self.db.reports[report_id]["status"] = ReportStatus.DRAFT


class FakeBindingRepository:
    """Same signatures/semantics as ``database.repositories.binding.BindingRepository`` over
    the FakeDB (job inputs, every job task with its question metadata, evidence rows, the
    guarded withdrawal)."""

    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def job_inputs(self, job_id: uuid.UUID, owner_id: uuid.UUID | None = None, *,
                         lock: bool = False) -> Any:
        from proofloom.database.repositories.binding import JobInputs
        self.s.stmt("job_inputs", job_id, lock)
        if job_id not in self.db.jobs:
            return None
        owner = self.db.job_owner.get(job_id)
        if owner_id is not None and owner != owner_id:
            return None
        return JobInputs(job_id, owner, self.db.job_topic.get(job_id, ""),
                         self.db.job_description.get(job_id),
                         copy.deepcopy(self.db.plans.get(job_id)))

    async def tasks(self, job_id: uuid.UUID, *, lock: bool) -> list[Any]:
        from proofloom.database.repositories.binding import TaskInput
        self.s.stmt("binding_tasks", job_id, lock)
        out = []
        for t, (job, status, summary) in self.db.task_states.items():
            if job != job_id:
                continue
            meta = self.db.task_meta.get(t) or self.db.plan_tasks.get(t)
            if meta is None:
                continue
            out.append(TaskInput(t, meta.get("question_key", meta.get("key")),
                                 meta["question"], int(meta.get("iteration", 0)),
                                 str(getattr(status, "value", status)),
                                 copy.deepcopy(dict(summary or {}))))
        return sorted(out, key=lambda x: x.id)

    async def evidence(self, evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Any]:
        from proofloom.database.repositories.critic import EvidenceRow
        self.s.stmt("binding_evidence", len(evidence_ids))
        wanted = set(evidence_ids)
        return {i: EvidenceRow(i, e["job_id"], e["task_id"], e["passage"], e["passage_hash"],
                               e.get("source_id"))
                for i, e in self.db.evidence.items() if i in wanted}

    async def withdraw(self, report_id: uuid.UUID, version: int) -> bool:
        self.s.stmt("withdraw_approval", version)
        report = self.db.reports.get(report_id)
        if report is None or report["approved_version"] != version \
                or report["current_version"] != version:
            return False
        report["approved_version"] = None
        report["status"] = ReportStatus.DRAFT
        return True


def seed_binding(db: FakeDB, job_id: uuid.UUID, *, owner: uuid.UUID | None = None,
                 plan: dict[str, Any] | None = None, topic: str = "",
                 description: str | None = None,
                 tasks: dict[uuid.UUID, tuple[str, str, int]] | None = None) -> None:
    """Seed the binding inputs: job owner / plan / topic / description and, per task in
    ``task_states``, its (question_key, question, iteration)."""
    db.jobs.add(job_id)
    if owner is not None:
        db.job_owner[job_id] = owner
    if plan is not None:
        db.plans[job_id] = plan
    db.job_topic[job_id] = topic
    db.job_description[job_id] = description
    for task_id, (key, question, iteration) in (tasks or {}).items():
        db.task_meta[task_id] = {"question_key": key, "question": question,
                                 "iteration": iteration}


def seed_valid_binding(db: FakeDB, job_id: uuid.UUID, tasks: Sequence[uuid.UUID], *,
                       owner: uuid.UUID | None = None, topic: str = "Topic") -> dict[str, Any]:
    """A minimal VALID binding for ``tasks``: a plan with one question per task (at least two;
    extra tasks are added), each task finished with a current no-evidence synthesis unless
    ``task_states`` already holds one. Returns the plan."""
    import json

    from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
    from proofloom.agents.prompts.synthesizer import PROMPT_VERSION
    from proofloom.agents.synthesizer import Synthesis
    ids = list(tasks)
    while len(ids) < 2:
        ids.append(uuid.uuid4())
    questions = [f"What is question {i}?" for i in range(1, len(ids) + 1)]
    limits = PlanLimits(2, 5, 300, 2, 400)
    raw = json.dumps({"questions": [{"question": q, "queries": []} for q in questions]})
    plan = build_plan(draft_schema(limits).model_validate_json(raw), attempt=1,
                      limits=limits)[0].to_json()
    empty = Synthesis(prompt_version=PROMPT_VERSION, for_execution=1, attempt=1, refs={},
                      no_evidence=True, evidence_available=0, evidence_packed=0).to_json()
    for task_id in ids:
        db.task_states.setdefault(task_id, (job_id, TaskStatus.COMPLETED, {
            "execution": 1, "state": "finished", "status": "completed", "synthesis": empty}))
    seed_binding(db, job_id, owner=owner, plan=plan, topic=topic,
                 tasks={t: (q["key"], q["question"], 0)
                        for t, q in zip(ids, plan["questions"], strict=True)})
    return plan


def install_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.agents import approval

    monkeypatch.setattr(approval, "BindingRepository", FakeBindingRepository)
    monkeypatch.setattr(approval, "ReportRepository", FakeReportRepository)
    monkeypatch.setattr(approval, "CriticRepository", FakeCriticRepository)
    monkeypatch.setattr(approval, "EventRepository", FakeEventRepository)


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sql_store, "AgentRunRepository", FakeAgentRunRepository)
    monkeypatch.setattr(sql_store, "EventRepository", FakeEventRepository)
    monkeypatch.setattr(sql_store, "ReportRepository", FakeReportRepository)
    monkeypatch.setattr(sql_store, "BindingRepository", FakeBindingRepository)
    install_approval(monkeypatch)


class NullDomain:
    """A job-parented READ COMMITTED domain storing its result in memory (tests only)."""

    parent = sql_store.PARENT_JOB
    isolation = sql_store.READ_COMMITTED

    def __init__(self, isolation: str = sql_store.READ_COMMITTED,
                 parent: str = sql_store.PARENT_JOB) -> None:
        self.isolation = isolation
        self.parent = parent
        self.stored: dict[tuple[uuid.UUID, str, int], dict[str, Any]] = {}
        self.apply_calls = 0
        self.fail_with: list[BaseException] = []

    async def on_start(self, session: Any, execution: Any) -> None:
        session.stmt("on_start", execution.key)

    async def load(self, session: Any, *, job_id: uuid.UUID, scope: str, attempt: int,
                   task_id: uuid.UUID | None) -> dict[str, Any]:
        session.stmt("load", scope, attempt)
        return copy.deepcopy(self.stored[(job_id, scope, attempt)])

    async def apply(self, session: Any, execution: Any, result: dict[str, Any]) -> None:
        self.apply_calls += 1
        session.stmt("apply", execution.key)
        if self.fail_with:
            raise self.fail_with.pop(0)
        self.stored[(execution.job_id, execution.scope, execution.attempt)] = \
            copy.deepcopy(dict(result))


class FakePlanRepository:
    """Same signatures/semantics as ``database.repositories.plans.PlanRepository``."""

    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def lock_job(self, job_id: uuid.UUID) -> tuple[bool, dict[str, Any] | None]:
        self.s.stmt("lock_job_plan", job_id)
        if job_id not in self.db.jobs:
            return False, None
        return True, copy.deepcopy(self.db.plans.get(job_id))

    async def get_plan(self, job_id: uuid.UUID) -> dict[str, Any] | None:
        self.s.stmt("get_plan", job_id)
        return copy.deepcopy(self.db.plans.get(job_id))

    async def set_plan_attempts(self, job_id: uuid.UUID, attempt: int) -> None:
        self.s.stmt("set_plan_attempts", attempt)
        self.db.plan_attempts[job_id] = attempt

    async def set_plan(self, job_id: uuid.UUID, plan: dict[str, Any]) -> None:
        self.s.stmt("set_plan", plan["attempt"])
        self.db.plans[job_id] = copy.deepcopy(plan)

    async def tasks_for_job(self, job_id: uuid.UUID) -> list[PlanTask]:
        self.s.stmt("tasks_for_job", job_id)
        rows = [PlanTask(i, t["key"], t["question"], t["iteration"], t["status"], t["links"])
                for i, t in self.db.plan_tasks.items() if t["job_id"] == job_id]
        return sorted(rows, key=lambda t: (t.question_key, t.iteration))

    async def delete_tasks(self, task_ids: Sequence[uuid.UUID]) -> None:
        self.s.stmt("delete_tasks", len(task_ids))
        for task_id in task_ids:
            assert self.db.plan_tasks[task_id]["links"] == 0, "task_sources would cascade"
            del self.db.plan_tasks[task_id]

    async def insert_tasks(self, job_id: uuid.UUID,
                           rows: Sequence[tuple[str, str]]) -> dict[str, uuid.UUID]:
        self.s.stmt("insert_tasks", len(rows))
        out: dict[str, uuid.UUID] = {}
        for key, question in rows:
            assert not any(t["job_id"] == job_id and t["key"] == key and t["iteration"] == 0
                           for t in self.db.plan_tasks.values()), "UNIQUE(job, key, iteration)"
            task_id = uuid.uuid4()
            self.db.plan_tasks[task_id] = {"job_id": job_id, "key": key, "question": question,
                                           "iteration": 0, "status": TaskStatus.PENDING,
                                           "links": 0}
            out[key] = task_id
        return out


def install_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.agents import planner

    monkeypatch.setattr(planner, "PlanRepository", FakePlanRepository)
    install_approval(monkeypatch)


class FakeSynthesisRepository:
    """Same signatures/semantics as ``database.repositories.synthesis.SynthesisRepository``.
    State: ``db.task_states[task] = (job, TaskStatus, result_summary)``; evidence rows in
    ``db.evidence`` (``job_id``, ``task_id``, ``passage``, ``passage_hash``, ``domain``,
    ``relevance_score``, ``ranking_score``)."""

    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def evidence_for_task(self, job_id: uuid.UUID,
                                task_id: uuid.UUID) -> list[EvidenceItem]:
        self.s.stmt("evidence_for_task", task_id)
        rows = [(i, e) for i, e in self.db.evidence.items()
                if e["job_id"] == job_id and e["task_id"] == task_id]
        rows.sort(key=lambda p: (-(p[1].get("relevance_score") or -1e9),
                                 -(p[1].get("ranking_score") or -1e9), str(p[0])))
        return [EvidenceItem(i, e["passage"], e["passage_hash"], e.get("relevance_score"),
                             e.get("ranking_score"), e.get("domain", "example.test"))
                for i, e in rows]

    async def task_state(self, job_id: uuid.UUID, task_id: uuid.UUID) -> TaskState | None:
        self.s.stmt("task_state", task_id)
        found = self.db.task_states.get(task_id)
        if found is None or found[0] != job_id:
            return None
        return TaskState(found[1], copy.deepcopy(found[2]))

    async def owned_evidence(self, job_id: uuid.UUID, task_id: uuid.UUID,
                             evidence_ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        self.s.stmt("owned_evidence", len(evidence_ids))
        return {i for i in evidence_ids if i in self.db.evidence
                and self.db.evidence[i]["job_id"] == job_id
                and self.db.evidence[i]["task_id"] == task_id}

    async def set_synthesis(self, task_id: uuid.UUID, summary: dict[str, Any],
                            synthesis: dict[str, Any]) -> None:
        self.s.stmt("set_synthesis", task_id)
        job, status, _ = self.db.task_states[task_id]
        self.db.task_states[task_id] = (job, status,
                                        {**copy.deepcopy(summary), "synthesis":
                                         copy.deepcopy(synthesis)})


def install_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.agents import synthesizer

    monkeypatch.setattr(synthesizer, "SynthesisRepository", FakeSynthesisRepository)


class FakeCriticRepository:
    """Same signatures/semantics as ``database.repositories.critic.CriticRepository`` over the
    FakeDB report tables written by ``FakeReportRepository``."""

    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def revision(self, job_id: uuid.UUID, version: int) -> Any:
        from proofloom.database.repositories.critic import RevisionRow
        self.s.stmt("critic_revision", version)
        for rid, rev in self.db.revisions.items():
            if self.db.reports[rev["report_id"]]["job_id"] == job_id and rev["version"] == version:
                return RevisionRow(rid, rev["report_id"], copy.deepcopy(rev["content"]),
                                   copy.deepcopy(rev.get("critic_review")),
                                   copy.deepcopy(rev.get("unresolved_issues", [])))
        return None

    async def claims(self, job_id: uuid.UUID, revision_id: uuid.UUID) -> list[Any]:
        from proofloom.database.repositories.critic import ClaimRow
        self.s.stmt("critic_claims", revision_id)
        out = []
        for cid, c in self.db.claims.items():
            if c["job_id"] == job_id and c["revision_id"] == revision_id:
                ev = frozenset(link["evidence_id"] for link in self.db.claim_evidence
                               if link["claim_id"] == cid and link["job_id"] == job_id)
                out.append(ClaimRow(cid, c["section"], c["claim_text"], ev))
        return sorted(out, key=lambda c: str(c.id))

    async def evidence(self, evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Any]:
        from proofloom.database.repositories.critic import EvidenceRow
        self.s.stmt("critic_evidence", len(evidence_ids))
        return {i: EvidenceRow(i, e["job_id"], e["task_id"], e["passage"], e["passage_hash"],
                               e.get("source_id"))
                for i, e in self.db.evidence.items() if i in set(evidence_ids)}

    async def owned_evidence(self, job_id: uuid.UUID, task_ids: Sequence[uuid.UUID],
                             evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Any]:
        from proofloom.database.repositories.critic import EvidenceRow
        self.s.stmt("critic_owned_evidence", len(evidence_ids))
        tasks, wanted = set(task_ids), set(evidence_ids)
        return {i: EvidenceRow(i, e["job_id"], e["task_id"], e["passage"], e["passage_hash"],
                               e.get("source_id"))
                for i, e in self.db.evidence.items()
                if i in wanted and e["job_id"] == job_id and e["task_id"] in tasks}

    async def task_summaries(self, job_id: uuid.UUID,
                             task_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, dict[str, Any]]:
        self.s.stmt("critic_task_summaries", len(task_ids))
        wanted = set(task_ids)
        return {t: copy.deepcopy(dict(summary or {}))
                for t, (job, _, summary) in self.db.task_states.items()
                if job == job_id and t in wanted}

    async def set_review(self, revision_id: uuid.UUID, *, review: dict[str, Any], score: int,
                         unresolved: list[dict[str, Any]]) -> None:
        self.s.stmt("set_review", revision_id)
        assert 0 <= score <= 100, "critic_score_range"
        rev = self.db.revisions[revision_id]
        rev.update(critic_review=copy.deepcopy(review), critic_score=score,
                   unresolved_issues=copy.deepcopy(unresolved))

    async def set_claim_verdict(self, claim_id: uuid.UUID, *, status: Any,
                                confidence: float | None) -> None:
        self.s.stmt("set_claim_verdict", claim_id)
        assert confidence is None or 0 <= confidence <= 1, "confidence_score_range"
        self.db.claims[claim_id].update(verification_status=status, confidence_score=confidence)

    async def set_report_decision(self, report_id: uuid.UUID, *, status: Any,
                                  approved_version: int | None) -> None:
        self.s.stmt("set_report_decision", status)
        report = self.db.reports[report_id]
        if approved_version is not None:
            assert 1 <= approved_version <= report["current_version"], "approved_version_valid"
            report["approved_version"] = approved_version
        report["status"] = status


def install_critic(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.agents import critic

    monkeypatch.setattr(critic, "CriticRepository", FakeCriticRepository)
    monkeypatch.setattr(critic, "ReportRepository", FakeReportRepository)
    monkeypatch.setattr(critic, "BindingRepository", FakeBindingRepository)
    install_approval(monkeypatch)


class FakeApprovalRepository:
    """Same signatures/semantics as ``database.repositories.approvals.ApprovalRepository``,
    including the partial unique index ``uq_approvals_one_pending_per_job``."""

    def __init__(self, session: FakeSession) -> None:
        self.s = session
        self.db = session.db

    async def lock_job_for_owner(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> Any:
        from proofloom.database.models.enums import JobStatus
        from proofloom.database.repositories.approvals import JobRow
        self.s.stmt("lock_job_for_owner", job_id)
        if job_id not in self.db.jobs or self.db.job_owner.get(job_id) != owner_id:
            return None
        return JobRow(job_id, copy.deepcopy(self.db.plans.get(job_id)),
                      self.db.job_status.get(job_id, JobStatus.QUEUED))

    async def for_job(self, job_id: uuid.UUID) -> list[Any]:
        from proofloom.database.repositories.approvals import ApprovalRow
        self.s.stmt("approvals_for_job", job_id)
        return [ApprovalRow(a["id"], a["status"], copy.deepcopy(a["plan_snapshot"]),
                            a["interrupt_id"], a["decided_by"], a["decided_at"])
                for a in self.db.approvals if a["job_id"] == job_id]

    async def insert_pending(self, job_id: uuid.UUID, *, plan_snapshot: dict[str, Any],
                             interrupt_id: str) -> uuid.UUID:
        from proofloom.database.models.enums import ApprovalStatus
        self.s.stmt("insert_approval", interrupt_id)
        assert not any(a["job_id"] == job_id and a["status"] is ApprovalStatus.PENDING
                       for a in self.db.approvals), "uq_approvals_one_pending_per_job"
        approval_id = uuid.uuid4()
        self.db.approvals.append({"id": approval_id, "job_id": job_id,
                                  "status": ApprovalStatus.PENDING,
                                  "plan_snapshot": copy.deepcopy(plan_snapshot),
                                  "interrupt_id": interrupt_id, "decided_by": None,
                                  "decided_at": None, "feedback": None,
                                  "edited_plan": None})
        return approval_id

    async def set_status(self, approval_id: uuid.UUID, *, status: Any,
                         decided_by: uuid.UUID | None, feedback: str | None) -> None:
        from proofloom.database.models.enums import ApprovalStatus
        self.s.stmt("set_approval_status", status)
        row = next(a for a in self.db.approvals if a["id"] == approval_id)
        row.update(status=status, decided_by=decided_by, feedback=feedback)
        if status is not ApprovalStatus.PENDING:
            row["decided_at"] = _dt(self.db.now())

    async def set_job_status(self, job_id: uuid.UUID, *, status: Any,
                             error: dict[str, Any] | None = None) -> None:
        self.s.stmt("set_job_status", status)
        self.db.job_status[job_id] = status
        self.db.job_error[job_id] = copy.deepcopy(error)


def install_approvals(monkeypatch: pytest.MonkeyPatch) -> None:
    from proofloom.agents import driver

    monkeypatch.setattr(driver, "ApprovalRepository", FakeApprovalRepository)
    monkeypatch.setattr(driver, "EventRepository", FakeEventRepository)
