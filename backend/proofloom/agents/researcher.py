"""Researcher agent (plan v6 §4, §8): one materialized research task → Stage 5 acquisition.

    result = await run(ResearcherInput(owner_id=..., job_id=..., task_id=...), deps=...)

No LLM call and no prompt: ``agents.refine_queries`` is False (v6) and the researcher refuses
to run if it is switched on. ``QUERY_POLICY_VERSION`` versions the deterministic query
derivation instead.

Pipeline
    1. One short read transaction (``ResearcherStore.load``): the task, scoped to its owner
       (D11) and checked against the stated job, plus the job's plan.
    2. Queries (``planned_queries``): the planned question with the task's ``question_key``
       must exist in the stored plan with exactly the task's question (else
       ``task_not_in_plan``). Its queries go through the search layer's ``normalize_query``
       again (invalid → dropped, case-folded dedup). None left → the question itself.
    3. Stage 5 ``TaskAcquisition.run(owner, task, queries=…, rerun=…)``, unchanged. Its
       executions, idempotent events, ``evidence_cited`` guard, deadlines and transactions
       are Stage 5's (no lease, no parent lock: v6 §4).
    4. The finished execution is recorded as ONE ``agent_runs`` row, key
       ``research:{task}:x{n}:a1`` (node ``research:{task}:x{n}``), in its own short
       transaction with ``ON CONFLICT (job_id, execution_key) DO NOTHING``. A crash between
       3 and 4 is repaired by the next call: Stage 5 returns the stored ``TaskReport`` of the
       finished execution and the insert is retried (it is idempotent).

Summaries carry counts, codes and the policy version only: never the question or queries.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.errors import AgentError, PlanError
from proofloom.agents.planner import dedup_key, validate_plan
from proofloom.agents.recorder import safe_summary
from proofloom.agents.sql_store import READ_COMMITTED
from proofloom.agents.store import execution_key
from proofloom.core.config import Settings
from proofloom.database.models.enums import AgentRunStatus, TaskStatus
from proofloom.database.repositories.agent_runs import AgentRunRepository
from proofloom.database.repositories.plans import PlanRepository
from proofloom.database.repositories.research import ResearchRepository
from proofloom.research.types import TaskReport
from proofloom.search.errors import SearchQueryError
from proofloom.search.normalize import normalize_query

AGENT = "researcher"
QUERY_POLICY_VERSION = "researcher.v1"
RECORD_ATTEMPT = 1                          # Stage 5 executions are recorded once, at finish
QuerySource = Literal["planner", "question"]


def research_scope(task_id: uuid.UUID, execution: int) -> str:
    if execution < 1:
        raise ValueError("execution must be >= 1")
    return f"research:{task_id}:x{execution}"


# ====================================================================== schemas


class ResearcherInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: uuid.UUID
    job_id: uuid.UUID
    task_id: uuid.UUID
    rerun: bool = False                  # Stage 5: start execution n + 1 deliberately


class ResearcherOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: uuid.UUID
    task_id: uuid.UUID
    question_key: str
    execution: int
    execution_key: str
    status: Literal["completed", "failed"]
    reason: str | None
    partial: bool
    counts: dict[str, int]
    evidence_inserted: int
    shared_passages: int
    query_source: QuerySource
    queries: int
    reused: bool                         # Stage 5 returned the stored outcome (no new work)
    recorded: bool                       # this call inserted the agent_runs row


@dataclass(frozen=True, slots=True)
class TaskView:
    job_id: uuid.UUID
    task_id: uuid.UUID
    question_key: str
    question: str
    iteration: int
    plan: Mapping[str, Any] | None


# ====================================================================== queries


def planned_queries(plan: Mapping[str, Any] | None, *, question_key: str, question: str,
                    max_query_chars: int) -> tuple[list[str], QuerySource]:
    """The search queries for one task, deterministically, from the stored plan."""
    if plan is None:
        raise AgentError("plan_missing")
    try:
        parsed = validate_plan(plan)
    except PlanError:
        raise AgentError("invalid_plan") from None
    planned = next((q for q in parsed.questions if q.key == question_key), None)
    if planned is None or planned.question != question:
        raise AgentError("task_not_in_plan")
    queries: list[str] = []
    seen: set[str] = set()
    for raw in planned.queries:
        try:
            query = normalize_query(raw, max_chars=max_query_chars)
        except SearchQueryError:
            continue
        if dedup_key(query) not in seen:
            seen.add(dedup_key(query))
            queries.append(query)
    if queries:
        return queries, "planner"
    try:
        return [normalize_query(question, max_chars=max_query_chars)], "question"
    except SearchQueryError:
        raise AgentError("invalid_question") from None


# ====================================================================== persistence


class ResearcherStore(Protocol):
    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task_id: uuid.UUID) -> TaskView: ...

    async def record(self, *, job_id: uuid.UUID, task_id: uuid.UUID, scope: str, key: str,
                     status: AgentRunStatus, input_summary: dict[str, Any],
                     output_summary: dict[str, Any], error: dict[str, Any] | None) -> bool: ...


class SqlResearcherStore:
    """Each method is ONE short READ COMMITTED transaction (no network inside)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task_id: uuid.UUID) -> TaskView:
        async with self.session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": READ_COMMITTED})
            task = await ResearchRepository(session).get_task_for_owner(owner_id, task_id)
            if task is None:
                raise AgentError("task_not_found")       # missing or not this owner's
            if task.job_id != job_id:
                raise AgentError("foreign_task")
            plan = await PlanRepository(session).get_plan(job_id)
            return TaskView(task.job_id, task.id, task.question_key, task.question,
                            task.iteration, plan)

    async def record(self, *, job_id: uuid.UUID, task_id: uuid.UUID, scope: str, key: str,
                     status: AgentRunStatus, input_summary: dict[str, Any],
                     output_summary: dict[str, Any], error: dict[str, Any] | None) -> bool:
        async with self.session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": READ_COMMITTED})
            return await AgentRunRepository(session).record_finished(
                job_id=job_id, task_id=task_id, agent=AGENT, scope=scope, key=key,
                status=status, input_summary=input_summary, output_summary=output_summary,
                error=error)


class Acquisition(Protocol):
    """Stage 5 ``research.pipeline.TaskAcquisition``."""

    async def run(self, owner_id: uuid.UUID, task_id: uuid.UUID, *,
                  queries: Sequence[str] | None = None, rerun: bool = False) -> TaskReport: ...


@dataclass(frozen=True, slots=True)
class ResearcherDeps:
    acquisition: Acquisition
    store: ResearcherStore
    settings: Settings


# ====================================================================== agent


_RUN_STATUS = {TaskStatus.COMPLETED: AgentRunStatus.SUCCEEDED,
               TaskStatus.FAILED: AgentRunStatus.FAILED}


async def run(inp: ResearcherInput, *, deps: ResearcherDeps) -> ResearcherOutput:
    if deps.settings.agents.refine_queries:
        raise AgentError("refine_queries_unsupported")    # v6: refinement stays off
    view = await deps.store.load(inp.owner_id, inp.job_id, inp.task_id)
    queries, source = planned_queries(view.plan, question_key=view.question_key,
                                      question=view.question,
                                      max_query_chars=deps.settings.search.max_query_chars)
    report = await deps.acquisition.run(inp.owner_id, inp.task_id, queries=queries,
                                        rerun=inp.rerun)
    if report.task_id != inp.task_id or report.status not in _RUN_STATUS:
        raise AgentError("invalid_report")
    scope = research_scope(inp.task_id, report.execution)
    key = execution_key(scope, RECORD_ATTEMPT)
    input_summary = safe_summary({"version": QUERY_POLICY_VERSION, "query_source": source,
                                  "queries": len(queries), "rerun": inp.rerun,
                                  "iteration": view.iteration})
    output_summary = safe_summary(report.as_summary())
    error = (None if report.status is TaskStatus.COMPLETED else
             safe_summary({"code": "research_failed", "reason": report.reason,
                           "retryable": False}))
    recorded = await deps.store.record(job_id=inp.job_id, task_id=inp.task_id, scope=scope,
                                       key=key, status=_RUN_STATUS[report.status],
                                       input_summary=input_summary,
                                       output_summary=output_summary, error=error)
    return ResearcherOutput(
        job_id=inp.job_id, task_id=inp.task_id, question_key=view.question_key,
        execution=report.execution, execution_key=key,
        status="completed" if report.status is TaskStatus.COMPLETED else "failed",
        reason=report.reason, partial=report.partial, counts=dict(report.counts),
        evidence_inserted=report.evidence_inserted, shared_passages=report.shared_passages,
        query_source=source, queries=len(queries), reused=report.already_finished,
        recorded=recorded)
