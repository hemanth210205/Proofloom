"""Research jobs for the product API: creation, reads, safe cancellation and the in-process
runner that executes the EXISTING sequential driver (``agents.driver.run_job``).

Nothing here re-implements agent logic. A run is exactly what ``resume-job`` does: plan →
plan approval → research → synthesis → write (first revision only) → critique. Plan approval
goes through ``driver.SqlApprovalStore`` (locked, idempotent, stale-plan-safe); approval
validity through ``agents.approval`` (``approval_state``).

Job lifecycle events (``research_events``, idempotent keys, only for things that HAPPENED):

    job.created      the API created the job
    job.started      a run began (payload: run id)
    job.completed    the driver returned a Critic decision (stage, version, score)
    job.failed       the driver refused or failed (fixed code), or the plan was rejected
    job.interrupted  the review is pending a retry (``verification_pending``); resumable
    job.cancelled    the job was cancelled while no run was active

Concurrency. One active run per job in this process (``JobRunner``: asyncio lock + task
registry → a duplicate start is a ``409 job_running``). Across processes the agents' own
execution leases prevent duplicate work (the driver returns ``lease_held``). Every state
change is a short transaction that locks the job row ``FOR NO KEY UPDATE`` first, the same
lock the approval store and every agent finish take.

Cancellation is supported only while NO run is active: the driver has no cooperative
cancellation point, and interrupting an agent mid-transaction is not safe. Cancelling
supersedes a pending plan approval in the same transaction, so a later approve cannot revive
the job. A cancelled job is never started again.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.core.errors import AppError, NotFoundError
from proofloom.database.models import (
    Approval,
    Report,
    ResearchEvent,
    ResearchJob,
    ResearchProject,
    ResearchTask,
)
from proofloom.database.models.enums import ApprovalStatus, JobStatus
from proofloom.database.repositories.events import EventRepository
from proofloom.research.types import EventRow

logger = logging.getLogger(__name__)

READ_COMMITTED = "READ COMMITTED"
JOB_CREATED = "job.created"
JOB_STARTED = "job.started"
JOB_COMPLETED = "job.completed"
JOB_FAILED = "job.failed"
JOB_INTERRUPTED = "job.interrupted"
JOB_CANCELLED = "job.cancelled"
AGENT = "api"
TERMINAL = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
DECIDED_STAGES = {"approved", "unresolved", "revision_requested"}
PROJECT_NAME = "Research"

AgentsFactory = Callable[[], AbstractAsyncContextManager[Any]]


class InvalidJobState(AppError):
    """A workflow operation that the job's current state does not allow (HTTP 409)."""

    status_code = 409
    code = "invalid_job_state"

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message, details={"reason": code})
        self.reason = code


def _event(job_id: uuid.UUID, etype: str, slot: str, payload: dict[str, Any]) -> EventRow:
    return EventRow(etype, f"{job_id}:job:{slot}"[:200], payload, AGENT)


async def _rc(session: AsyncSession) -> None:
    await session.connection(execution_options={"isolation_level": READ_COMMITTED})


def _lock_job(owner_id: uuid.UUID, job_id: uuid.UUID) -> sa.Select[Any]:
    return (sa.select(ResearchJob).where(ResearchJob.id == job_id,
                                         ResearchJob.owner_id == owner_id)
            .with_for_update(key_share=True))                    # FOR NO KEY UPDATE


class JobService:
    """Owner-scoped job operations. Every read and write filters by ``owner_id``: another
    user's job is indistinguishable from a missing one (404)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def create(self, owner_id: uuid.UUID, *, topic: str, description: str | None,
                     idempotency_key: str | None) -> tuple[ResearchJob, bool]:
        """(job, created). The same ``Idempotency-Key`` from the same owner returns the
        existing job instead of creating a duplicate (serialized by a transaction-scoped
        advisory lock on the owner)."""
        async with self.session_factory() as session, session.begin():
            await _rc(session)
            lock_key = int.from_bytes(hashlib.sha256(
                f"jobs:{owner_id}".encode()).digest()[:8], "big", signed=True)
            await session.execute(sa.select(sa.func.pg_advisory_xact_lock(lock_key)))
            if idempotency_key is not None:
                existing = (await session.execute(
                    sa.select(ResearchJob).where(
                        ResearchJob.owner_id == owner_id,
                        ResearchJob.config["idempotency_key"].astext == idempotency_key))
                ).scalar_one_or_none()
                if existing is not None:
                    return existing, False
            project = (await session.execute(
                sa.select(ResearchProject).where(ResearchProject.owner_id == owner_id,
                                                 ResearchProject.name == PROJECT_NAME)
                .order_by(ResearchProject.created_at).limit(1))).scalar_one_or_none()
            if project is None:
                project = ResearchProject(owner_id=owner_id, name=PROJECT_NAME)
                session.add(project)
                await session.flush()
            config: dict[str, Any] = {"source": "api"}
            if idempotency_key is not None:
                config["idempotency_key"] = idempotency_key
            job = ResearchJob(project_id=project.id, owner_id=owner_id, topic=topic,
                              description=description, thread_id=f"api-{uuid.uuid4()}",
                              status=JobStatus.QUEUED, config=config)
            session.add(job)
            await session.flush()
            await EventRepository(session).append(job.id, [_event(
                job.id, JOB_CREATED, "created", {"status": JobStatus.QUEUED.value})])
            return job, True

    async def get(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ResearchJob:
        async with self.session_factory() as session:
            job = (await session.execute(sa.select(ResearchJob).where(
                ResearchJob.id == job_id, ResearchJob.owner_id == owner_id))
            ).scalar_one_or_none()
        if job is None:
            raise NotFoundError("Job not found")
        return job

    async def list(self, owner_id: uuid.UUID, *, limit: int, offset: int,
                   status: JobStatus | None = None) -> tuple[list[ResearchJob], int]:
        where = [ResearchJob.owner_id == owner_id]
        if status is not None:
            where.append(ResearchJob.status == status)
        async with self.session_factory() as session:
            total = (await session.execute(
                sa.select(sa.func.count()).select_from(ResearchJob).where(*where))).scalar_one()
            rows = (await session.execute(
                sa.select(ResearchJob).where(*where)
                .order_by(ResearchJob.created_at.desc(), ResearchJob.id)
                .limit(limit).offset(offset))).scalars().all()
        return list(rows), int(total)

    async def reports_of(self, job_ids: list[uuid.UUID]) -> dict[uuid.UUID, tuple[uuid.UUID, int]]:
        if not job_ids:
            return {}
        async with self.session_factory() as session:
            rows = (await session.execute(sa.select(Report.job_id, Report.id,
                                                    Report.current_version)
                                          .where(Report.job_id.in_(job_ids)))).all()
        return {r.job_id: (r.id, r.current_version) for r in rows}

    async def task_counts(self, job_id: uuid.UUID) -> dict[str, int]:
        async with self.session_factory() as session:
            rows = (await session.execute(
                sa.select(ResearchTask.status, sa.func.count())
                .where(ResearchTask.job_id == job_id).group_by(ResearchTask.status))).all()
        return {str(getattr(s, "value", s)): int(n) for s, n in rows}

    async def last_event_id(self, job_id: uuid.UUID) -> int | None:
        async with self.session_factory() as session:
            return (await session.execute(sa.select(sa.func.max(ResearchEvent.seq))
                                          .where(ResearchEvent.job_id == job_id))).scalar()

    async def latest_approval(self, job_id: uuid.UUID) -> Approval | None:
        async with self.session_factory() as session:
            return (await session.execute(
                sa.select(Approval).where(Approval.job_id == job_id)
                .order_by(Approval.created_at.desc(), Approval.id).limit(1))
            ).scalar_one_or_none()

    async def cancel(self, owner_id: uuid.UUID, job_id: uuid.UUID, *,
                     active: Callable[[uuid.UUID], bool]) -> ResearchJob:
        async with self.session_factory() as session, session.begin():
            await _rc(session)
            job = (await session.execute(_lock_job(owner_id, job_id))).scalar_one_or_none()
            if job is None:
                raise NotFoundError("Job not found")
            if job.status is JobStatus.CANCELLED:
                return job                                       # idempotent
            if active(job_id):
                raise InvalidJobState("job_running",
                                      "A run of this job is in progress; it cannot be "
                                      "cancelled safely until it stops.")
            if job.status is JobStatus.COMPLETED:
                raise InvalidJobState("job_completed", "A completed job cannot be cancelled.")
            pending = (await session.execute(sa.select(Approval).where(
                Approval.job_id == job_id, Approval.status == ApprovalStatus.PENDING))
            ).scalars().all()
            for row in pending:
                row.status = ApprovalStatus.SUPERSEDED
                row.decided_at = sa.func.clock_timestamp()
            previous = job.status
            job.status = JobStatus.CANCELLED
            job.completed_at = sa.func.now()
            await session.flush()
            await EventRepository(session).append(job_id, [_event(
                job_id, JOB_CANCELLED, "cancelled",
                {"previous_status": previous.value,
                 "approvals_superseded": len(pending)})])
        return await self.get(owner_id, job_id)


# ====================================================================== the runner


def driver_status(stage: str) -> JobStatus | None:
    """The job status after the driver returned ``stage`` (None: leave it unchanged)."""
    if stage in DECIDED_STAGES:
        return JobStatus.COMPLETED
    if stage in ("failed", "plan_rejected"):
        return JobStatus.FAILED
    if stage == "verification_pending":
        return JobStatus.INTERRUPTED
    return None                     # awaiting_approval (set by the approval store), lease_held


class JobRunner:
    """Runs ``agents.driver.run_job`` for a job as an asyncio task of this process."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession],
                 agents_factory: AgentsFactory) -> None:
        self.session_factory = session_factory
        self.agents_factory = agents_factory
        self._tasks: dict[uuid.UUID, asyncio.Task[Any]] = {}
        self._lock = asyncio.Lock()

    def active(self, job_id: uuid.UUID) -> bool:
        task = self._tasks.get(job_id)
        return task is not None and not task.done()

    async def start(self, owner_id: uuid.UUID, job_id: uuid.UUID, *, mode: str) -> bool:
        """Begin a run. ``mode``: ``create`` (new job), ``resume`` (explicit resume / retry),
        ``approved`` (continue after a plan approval). Returns False if a run is already
        active here (``approved``) and raises ``409 job_running`` for ``resume``."""
        async with self._lock:
            if self.active(job_id):
                if mode == "resume":
                    raise InvalidJobState("job_running", "A run of this job is in progress.")
                return False
            run_id = uuid.uuid4().hex[:12]
            await self._begin(owner_id, job_id, run_id, mode)
            self._tasks[job_id] = asyncio.create_task(
                self._run(owner_id, job_id, run_id), name=f"job-run-{job_id}")
            return True

    async def wait(self, job_id: uuid.UUID) -> None:
        """Await the active run of ``job_id`` (tests and shutdown)."""
        task = self._tasks.get(job_id)
        if task is not None:
            await asyncio.shield(task)

    async def shutdown(self) -> None:
        tasks = [t for t in self._tasks.values() if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _begin(self, owner_id: uuid.UUID, job_id: uuid.UUID, run_id: str,
                     mode: str) -> None:
        async with self.session_factory() as session, session.begin():
            await _rc(session)
            job = (await session.execute(_lock_job(owner_id, job_id))).scalar_one_or_none()
            if job is None:
                raise NotFoundError("Job not found")
            if job.status is JobStatus.CANCELLED:
                raise InvalidJobState("job_cancelled", "The job was cancelled.")
            if mode == "resume":
                if job.status is JobStatus.COMPLETED:
                    raise InvalidJobState(
                        "job_completed", "The job has completed; there is no revision loop.")
                if job.status is JobStatus.AWAITING_APPROVAL:
                    raise InvalidJobState("approval_pending",
                                          "The plan is waiting for approval or rejection.")
                if (job.error or {}).get("code") == "plan_rejected":
                    raise InvalidJobState("plan_rejected", "The plan was rejected.")
            if job.status is not JobStatus.AWAITING_APPROVAL or mode == "approved":
                job.status = JobStatus.PLANNING if job.plan is None else JobStatus.RUNNING
                job.error = None                     # a new run clears the previous failure
            if job.started_at is None:
                job.started_at = sa.func.now()
            await session.flush()
            await EventRepository(session).append(job_id, [_event(
                job_id, JOB_STARTED, f"{run_id}:started", {"run": run_id, "mode": mode})])

    async def _run(self, owner_id: uuid.UUID, job_id: uuid.UUID, run_id: str) -> None:
        from proofloom.agents.driver import DriverDeps, DriverResult, SqlApprovalStore, run_job
        result: DriverResult
        try:
            try:
                cm = self.agents_factory(owner_id)  # type: ignore[call-arg]
            except TypeError:
                cm = self.agents_factory()
            async with cm as agents:
                result = await run_job(owner_id, job_id, deps=DriverDeps(
                    agents, SqlApprovalStore(self.session_factory)), auto_approve=False)
        except asyncio.CancelledError:
            # process shutdown: the agents' leases expire; a later resume takes over
            await asyncio.shield(self._finish(owner_id, job_id, run_id, DriverResult(
                "verification_pending", job_id, code="shutdown")))
            raise
        except Exception as exc:                    # never leaks out of the task
            logger.exception("job run failed", extra={"job_id": str(job_id)})
            result = DriverResult("failed", job_id, code=(type(exc).__name__[:48]
                                                          or "internal_error"))
        await self._finish(owner_id, job_id, run_id, result)

    async def _finish(self, owner_id: uuid.UUID, job_id: uuid.UUID, run_id: str,
                      result: Any) -> None:
        try:
            async with self.session_factory() as session, session.begin():
                await _rc(session)
                job = (await session.execute(_lock_job(owner_id, job_id))).scalar_one_or_none()
                if job is None or job.status is JobStatus.CANCELLED:
                    return
                status = driver_status(result.stage)
                payload: dict[str, Any] = {"run": run_id, "stage": result.stage}
                for key in ("version", "score", "code"):
                    if getattr(result, key) is not None:
                        payload[key] = getattr(result, key)
                if status is JobStatus.COMPLETED:
                    job.status, job.error = status, None
                    job.completed_at = sa.func.now()
                    etype = JOB_COMPLETED
                elif status is JobStatus.FAILED:
                    job.status = status
                    if result.stage == "failed":
                        job.error = {"code": result.code or "failed", "reason": None,
                                     "retryable": True}
                    etype = JOB_FAILED
                elif status is JobStatus.INTERRUPTED:
                    job.status = status
                    etype = JOB_INTERRUPTED
                else:
                    if result.stage == "lease_held" and job.status in (JobStatus.PLANNING,
                                                                       JobStatus.RUNNING):
                        job.status = JobStatus.INTERRUPTED
                    return
                await session.flush()
                await EventRepository(session).append(job_id, [_event(
                    job_id, etype, f"{run_id}:finished", payload)])
        except Exception:
            logger.exception("job finish bookkeeping failed", extra={"job_id": str(job_id)})


# ====================================================================== live wiring


def live_agents_factory(app_state: Any) -> AgentsFactory:
    """The real agents over the real stores, resolving a per-user BYOK Gemini LLM service
    when the job owner has saved their own API key (falling back to ``app_state.llm``)."""

    @asynccontextmanager
    async def factory(owner_id: uuid.UUID | None = None) -> AsyncIterator[Any]:
        from pydantic import SecretStr

        from proofloom.agents.driver import LiveAgents
        from proofloom.core.byok import decrypt_secret
        from proofloom.database.models.user import User
        from proofloom.llm.factory import create_llm_service
        from proofloom.research.pipeline import TaskAcquisition
        from proofloom.research.sql_store import SqlAcquisitionStore
        from proofloom.search.factory import build_search_service
        from proofloom.tools.fetcher import SafeFetcher

        settings = app_state.settings
        session_factory = app_state.db.session_factory
        llm = app_state.llm
        user_llm = None

        if owner_id is not None:
            async with session_factory() as session:
                row = (
                    await session.execute(
                        sa.select(User.gemini_api_key_encrypted, User.llm_chat_model).where(
                            User.id == owner_id
                        )
                    )
                ).one_or_none()
            if row is not None and row[0]:
                api_key = decrypt_secret(row[0], settings)
                if api_key:
                    llm_cfg = settings.llm.model_copy(
                        update={
                            "provider": "gemini",
                            "api_key": SecretStr(api_key),
                            "chat_model": row[1] or "gemini-3.5-flash-lite",
                        }
                    )
                    user_settings = settings.model_copy(update={"llm": llm_cfg})
                    user_llm = create_llm_service(user_settings)
                    llm = user_llm

        search = build_search_service(settings)
        try:
            async with SafeFetcher(settings.fetch) as fetcher:
                acquisition = TaskAcquisition(
                    SqlAcquisitionStore(session_factory), search, fetcher,
                    fetch=settings.fetch, evidence=settings.evidence, limits=settings.limits)
                yield LiveAgents(session_factory=session_factory, settings=settings,
                                 llm=llm, acquisition=acquisition)
        finally:
            await search.aclose()
            if user_llm is not None:
                await user_llm.aclose()

    return factory


def terminal(status: JobStatus) -> bool:
    return status in TERMINAL

