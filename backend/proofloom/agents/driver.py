"""Sequential development driver and plan approval (plan v6 §8, Stage 4.7).

    result = await run_job(owner_id, job_id, deps=deps, auto_approve=False)

One pass over the agents, each idempotent and resumable through its own execution records
(v6 §4), so ``resume-job`` is simply ``run_job`` again:

    Planner → plan approval → materialize_plan → Researcher (every task) → Synthesizer (every
    task) → Writer (only while the job has no report) → Critic (current revision)

and it STOPS at the first result that needs someone else:

    awaiting_approval    a pending plan approval (decide it, or pass ``auto_approve``)
    plan_rejected        the plan was rejected (the job is ``failed``)
    approved / unresolved / revision_requested / verification_pending
                         the Critic's decision for the current revision
    lease_held           another runner holds an execution lease (``lease_expires_at``)
    failed               an agent refused or failed (``code`` only, never text)

There is no revision loop (writing v+1 after ``revise``) in Stage 4.7.

Plan approval (``SqlApprovalStore``; job row locked ``FOR NO KEY UPDATE`` in every method)
    * ``request``: the job's CURRENT plan (``plan.attempt = k``) gets one approval row with
      ``plan_snapshot`` = that plan and ``interrupt_id = plan:a{k}``. Idempotent: an existing
      row for attempt k is returned. A PENDING row of an older attempt is marked
      ``superseded`` first (re-planning). New pending → job ``awaiting_approval``.
    * ``decide``: the single pending row, which must still snapshot the current plan (else it
      is superseded and ``stale_approval`` is raised). Approve → row ``approved`` and job
      ``running``; reject → row ``rejected`` and job ``failed`` (``error.code = plan_rejected``).
      ``decided_by``/``decided_at`` and the optional ``feedback`` make it auditable. A repeated
      identical decision is a no-op; the opposite decision is ``approval_already_decided``.
      Edited plans are NOT supported (``edited_plan`` stays NULL).
    * ``auto_approve`` goes through exactly the same ``decide`` (it bypasses no validation);
      its row records ``decided_by`` = the owner and the feedback ``auto-approved``.
    Events ``approval.requested`` / ``approval.decided`` / ``approval.superseded`` carry ids,
    the plan attempt and the status only (never the feedback or plan text).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.decide import Decision
from proofloom.agents.errors import AgentError, ExecutionBusyError, PlanError
from proofloom.agents.planner import validate_plan
from proofloom.agents.sql_store import READ_COMMITTED
from proofloom.database.models.enums import ApprovalStatus, JobStatus
from proofloom.database.repositories.approvals import ApprovalRepository, ApprovalRow
from proofloom.database.repositories.events import EventRepository
from proofloom.llm.errors import LLMError, error_summary
from proofloom.research.store import StoreError
from proofloom.research.types import EventRow
from proofloom.tools.text import normalise_inline

APPROVAL_REQUESTED = "approval.requested"
APPROVAL_DECIDED = "approval.decided"
APPROVAL_SUPERSEDED = "approval.superseded"
AUTO_APPROVE_FEEDBACK = "auto-approved"
MAX_FEEDBACK_CHARS = 2_000
AGENT = "driver"


# ====================================================================== plan approval


@dataclass(frozen=True, slots=True)
class ApprovalView:
    id: uuid.UUID
    status: ApprovalStatus
    plan_attempt: int


class ApprovalStore(Protocol):
    async def request(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalView: ...

    async def decide(self, owner_id: uuid.UUID, job_id: uuid.UUID, *, approve: bool,
                     decided_by: uuid.UUID, feedback: str | None = None,
                     auto: bool = False) -> ApprovalView: ...


def _attempt(row: ApprovalRow) -> int:
    try:
        return int(row.plan_snapshot.get("attempt", 0))
    except (TypeError, ValueError):
        return 0


def _event(job_id: uuid.UUID, etype: str, approval_id: uuid.UUID, slot: str,
           payload: dict[str, Any]) -> EventRow:
    return EventRow(etype, f"{job_id}:approval:{approval_id}:{slot}",
                    {"approval_id": str(approval_id), **payload}, AGENT)


class SqlApprovalStore:
    """Each method = ONE short READ COMMITTED transaction with the job row locked."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    @staticmethod
    async def _locked(session: AsyncSession, owner_id: uuid.UUID,
                      job_id: uuid.UUID) -> tuple[ApprovalRepository, dict[str, Any], int]:
        await session.connection(execution_options={"isolation_level": READ_COMMITTED})
        repo = ApprovalRepository(session)
        job = await repo.lock_job_for_owner(owner_id, job_id)
        if job is None:
            raise AgentError("job_not_found")                # missing or not this owner's
        if job.plan is None:
            raise AgentError("plan_missing")
        try:
            plan = validate_plan(job.plan)
        except PlanError:
            raise AgentError("invalid_plan") from None
        return repo, plan.to_json(), plan.attempt

    async def request(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalView:
        async with self.session_factory() as session, session.begin():
            repo, plan, attempt = await self._locked(session, owner_id, job_id)
            events = EventRepository(session)
            rows = await repo.for_job(job_id)
            for row in rows:
                if row.status is ApprovalStatus.PENDING and row.plan_snapshot != plan:
                    await repo.set_status(row.id, status=ApprovalStatus.SUPERSEDED,
                                          decided_by=None, feedback=None)
                    await events.append(job_id, [_event(job_id, APPROVAL_SUPERSEDED, row.id,
                                                        "superseded",
                                                        {"plan_attempt": _attempt(row)})])
            current = [r for r in rows if r.plan_snapshot == plan
                       and r.status is not ApprovalStatus.SUPERSEDED]
            if current:
                last = current[-1]
                return ApprovalView(last.id, last.status, attempt)
            approval_id = await repo.insert_pending(job_id, plan_snapshot=plan,
                                                    interrupt_id=f"plan:a{attempt}")
            await repo.set_job_status(job_id, status=JobStatus.AWAITING_APPROVAL)
            await events.append(job_id, [_event(job_id, APPROVAL_REQUESTED, approval_id,
                                                "requested", {"plan_attempt": attempt})])
            return ApprovalView(approval_id, ApprovalStatus.PENDING, attempt)

    async def decide(self, owner_id: uuid.UUID, job_id: uuid.UUID, *, approve: bool,
                     decided_by: uuid.UUID, feedback: str | None = None,
                     auto: bool = False) -> ApprovalView:
        wanted = ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED
        note = normalise_inline(feedback)[:MAX_FEEDBACK_CHARS] if feedback else None
        stale = False
        async with self.session_factory() as session, session.begin():
            repo, plan, attempt = await self._locked(session, owner_id, job_id)
            rows = await repo.for_job(job_id)
            pending = [r for r in rows if r.status is ApprovalStatus.PENDING]
            if not pending:
                decided = [r for r in rows if r.plan_snapshot == plan and r.status in (
                    ApprovalStatus.APPROVED, ApprovalStatus.REJECTED)]
                if not decided:
                    raise AgentError("approval_missing")
                if decided[-1].status is not wanted:
                    raise AgentError("approval_already_decided")
                return ApprovalView(decided[-1].id, wanted, attempt)    # idempotent repeat
            row = pending[0]
            events = EventRepository(session)
            if row.plan_snapshot != plan:
                # re-planned since the request: never approve a plan that is not current
                await repo.set_status(row.id, status=ApprovalStatus.SUPERSEDED,
                                      decided_by=None, feedback=None)
                await events.append(job_id, [_event(job_id, APPROVAL_SUPERSEDED, row.id,
                                                    "superseded",
                                                    {"plan_attempt": _attempt(row)})])
                stale = True
            else:
                await repo.set_status(row.id, status=wanted, decided_by=decided_by,
                                      feedback=note)
                if approve:
                    await repo.set_job_status(job_id, status=JobStatus.RUNNING)
                else:
                    await repo.set_job_status(job_id, status=JobStatus.FAILED, error={
                        "code": "plan_rejected", "reason": None, "retryable": False})
                await events.append(job_id, [_event(job_id, APPROVAL_DECIDED, row.id,
                                                    "decided",
                                                    {"plan_attempt": attempt,
                                                     "status": wanted.value, "auto": auto})])
        if stale:
            raise AgentError("stale_approval")      # after COMMIT: the supersede is kept
        return ApprovalView(row.id, wanted, attempt)


# ====================================================================== the driver


class Agents(Protocol):
    """The agents as the driver calls them (``LiveAgents`` wires the real ones)."""

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> None: ...

    async def plan(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int: ...

    async def materialize(self, job_id: uuid.UUID) -> Sequence[uuid.UUID]: ...

    async def research(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                       task_id: uuid.UUID) -> str: ...

    async def synthesize(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                         task_id: uuid.UUID) -> None: ...

    async def current_version(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int: ...

    async def write(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int: ...

    async def critique(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> tuple[Decision, int]: ...


@dataclass(frozen=True, slots=True)
class DriverDeps:
    agents: Agents
    approvals: ApprovalStore


@dataclass(frozen=True, slots=True)
class DriverResult:
    stage: str
    job_id: uuid.UUID
    approval_id: uuid.UUID | None = None
    plan_attempt: int | None = None
    tasks: int = 0
    version: int | None = None
    score: int | None = None
    code: str | None = None
    lease_expires_at: float | None = None

    def as_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"stage": self.stage, "job_id": str(self.job_id),
                               "tasks": self.tasks}
        for key in ("plan_attempt", "version", "score", "code", "lease_expires_at"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.approval_id is not None:
            out["approval_id"] = str(self.approval_id)
        return out


STAGE_OF = {Decision.APPROVE: "approved", Decision.UNRESOLVED: "unresolved",
            Decision.REVISE: "revision_requested",
            Decision.RETRY_VERIFICATION: "verification_pending"}


async def run_job(owner_id: uuid.UUID, job_id: uuid.UUID, *, deps: DriverDeps,
                  auto_approve: bool = False) -> DriverResult:
    agents = deps.agents
    approval: ApprovalView | None = None
    attempt: int | None = None
    tasks: Sequence[uuid.UUID] = ()
    try:
        # P7: withdraw a stored approval whose inputs changed since it was given, COMMITTED
        # before any stage runs (so a later stage failure cannot leave a stale approval)
        await agents.reconcile(owner_id, job_id)
        attempt = await agents.plan(owner_id, job_id)
        approval = await deps.approvals.request(owner_id, job_id)
        if approval.status is ApprovalStatus.PENDING and auto_approve:
            approval = await deps.approvals.decide(owner_id, job_id, approve=True,
                                                   decided_by=owner_id,
                                                   feedback=AUTO_APPROVE_FEEDBACK, auto=True)
        if approval.status is ApprovalStatus.PENDING:
            return DriverResult("awaiting_approval", job_id, approval.id, attempt)
        if approval.status is not ApprovalStatus.APPROVED:
            return DriverResult("plan_rejected", job_id, approval.id, attempt)
        tasks = await agents.materialize(job_id)
        for task_id in tasks:
            await agents.research(owner_id, job_id, task_id)
        for task_id in tasks:
            await agents.synthesize(owner_id, job_id, task_id)
        version = await agents.current_version(owner_id, job_id)
        if version == 0:
            version = await agents.write(owner_id, job_id)
        decision, score = await agents.critique(owner_id, job_id)
        return DriverResult(STAGE_OF[decision], job_id, approval.id, attempt, len(tasks),
                            version, score)
    except ExecutionBusyError as exc:
        return DriverResult("lease_held", job_id, approval.id if approval else None, attempt,
                            len(tasks), code=exc.code, lease_expires_at=exc.lease_expires_at)
    except AgentError as exc:
        return DriverResult("failed", job_id, approval.id if approval else None, attempt,
                            len(tasks), code=exc.code)
    except LLMError as exc:
        return DriverResult("failed", job_id, approval.id if approval else None, attempt,
                            len(tasks), code=error_summary(exc)["code"])
    except StoreError as exc:                          # Stage 5 refusals carry a fixed code
        return DriverResult("failed", job_id, approval.id if approval else None, attempt,
                            len(tasks), code=str(exc)[:64] or type(exc).__name__)


# ====================================================================== live wiring


class LiveAgents:
    """The real agents over the real stores (the dev CLI's ``run-job`` / ``resume-job``).
    Constructing it touches nothing; every call is a real run (DB, Ollama, network)."""

    def __init__(self, *, session_factory: async_sessionmaker[AsyncSession], settings: Any,
                 llm: Any, acquisition: Any) -> None:
        from proofloom.agents.critic import CriticDomain, SqlCriticStore
        from proofloom.agents.planner import PlanLimits, PlannerDomain
        from proofloom.agents.recorder import AgentRunRecorder
        from proofloom.agents.researcher import SqlResearcherStore
        from proofloom.agents.sql_store import SqlAgentStore, WriterDomain
        from proofloom.agents.synthesizer import SqlSynthesizerStore, SynthesizerDomain
        from proofloom.agents.writer import SqlWriterStore
        from proofloom.core.config import effective_lease_seconds

        self.session_factory = session_factory
        self.settings = settings
        self.llm = llm
        self.acquisition = acquisition
        store = SqlAgentStore(session_factory, {
            "planner": PlannerDomain(PlanLimits.from_settings(settings)),
            "synthesizer": SynthesizerDomain(), "writer": WriterDomain(),
            "critic": CriticDomain()}, model_name=settings.llm.chat_model)
        self.recorder = AgentRunRecorder(
            store, lease_seconds=effective_lease_seconds(settings.agents, settings.llm))
        self.researcher_store = SqlResearcherStore(session_factory)
        self.synth_store = SqlSynthesizerStore(session_factory)
        self.writer_store = SqlWriterStore(session_factory)
        self.critic_store = SqlCriticStore(session_factory)

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> None:
        from proofloom.agents.approval import SqlApprovalStore

        await SqlApprovalStore(self.session_factory).reconcile(owner_id, job_id)

    async def _job(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> Any:
        from proofloom.database.repositories.writer import WriterInputRepository

        async with self.session_factory() as session, session.begin():
            job = await WriterInputRepository(session).job_for_owner(owner_id, job_id)
        if job is None:
            raise AgentError("job_not_found")
        return job

    async def plan(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        from proofloom.agents import planner

        job = await self._job(owner_id, job_id)
        result = await planner.run(planner.PlannerInput(job_id=job_id, topic=job.topic),
                                   deps=planner.PlannerDeps(self.llm, self.recorder,
                                                            self.settings))
        return result.plan.attempt

    async def materialize(self, job_id: uuid.UUID) -> Sequence[uuid.UUID]:
        from proofloom.agents.planner import materialize_plan

        return [t.task_id for t in await materialize_plan(self.session_factory, job_id)]

    async def research(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                       task_id: uuid.UUID) -> str:
        from proofloom.agents import researcher

        out = await researcher.run(
            researcher.ResearcherInput(owner_id=owner_id, job_id=job_id, task_id=task_id),
            deps=researcher.ResearcherDeps(self.acquisition, self.researcher_store,
                                           self.settings))
        return out.status

    async def synthesize(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                         task_id: uuid.UUID) -> None:
        from proofloom.agents import synthesizer

        await synthesizer.run(
            synthesizer.SynthesizerInput(owner_id=owner_id, job_id=job_id, task_id=task_id),
            deps=synthesizer.SynthesizerDeps(self.llm, self.recorder, self.synth_store,
                                             self.settings))

    async def current_version(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        from proofloom.database.repositories.reports import ReportRepository

        await self._job(owner_id, job_id)
        async with self.session_factory() as session, session.begin():
            report = await ReportRepository(session).report_for_job(job_id)
        return report.current_version if report else 0

    async def write(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        from proofloom.agents import writer

        out = await writer.run(writer.WriterInput(owner_id=owner_id, job_id=job_id),
                               deps=writer.WriterDeps(self.llm, self.recorder,
                                                      self.writer_store, self.settings))
        return out.version

    async def critique(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> tuple[Decision, int]:
        from proofloom.agents import critic

        out = await critic.run(critic.CriticInput(owner_id=owner_id, job_id=job_id),
                               deps=critic.CriticDeps(self.llm, self.recorder,
                                                      self.critic_store, self.settings))
        return out.decision, int(out.review.metrics["score"])
