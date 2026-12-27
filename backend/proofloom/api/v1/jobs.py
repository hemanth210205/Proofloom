"""Research jobs: create, list, read, status, tasks and sources, plan, plan approval, resume,
cancel, the job's report and the live event stream (SSE). All routes are owner-scoped."""

from __future__ import annotations

import re
import uuid
from typing import Annotated, Any

import sqlalchemy as sa
from fastapi import APIRouter, Header, Query, Request, Response, status
from fastapi.responses import StreamingResponse

from proofloom.agents.errors import AgentError, PlanError
from proofloom.agents.planner import validate_plan
from proofloom.api.deps import (
    CurrentUser,
    JobServiceDep,
    ReportServiceDep,
    RunnerDep,
    SseSettingsDep,
    get_database,
)
from proofloom.api.sse import parse_last_event_id, stream_events
from proofloom.core.errors import AppError, ConflictError, NotFoundError
from proofloom.database.models import Approval, ResearchJob, ResearchTask
from proofloom.database.models.enums import JobStatus
from proofloom.database.repositories.task_sources import TaskSourceRepository
from proofloom.schemas.common import ERROR_RESPONSES, Page
from proofloom.schemas.research import (
    ApprovalInfo,
    JobCreateRequest,
    JobDetail,
    JobError,
    JobStatusResponse,
    JobSummary,
    PlanDecisionRequest,
    PlanDecisionResponse,
    PlanQuestion,
    PlanResponse,
    ReportDetail,
    TaskInfo,
    TaskProgress,
    TaskSourceInfo,
)

router = APIRouter(prefix="/jobs", tags=["jobs"], responses=ERROR_RESPONSES)
_IDEMPOTENCY = re.compile(r"^[A-Za-z0-9._:-]{1,100}$")

# AgentError codes of the plan-approval store → client-facing 404 / 409
_APPROVAL_ERRORS = {
    "job_not_found": (NotFoundError, "Job not found"),
    "plan_missing": (ConflictError, "The job has no plan yet"),
    "invalid_plan": (ConflictError, "The stored plan is invalid"),
    "approval_missing": (ConflictError, "There is no pending plan approval"),
    "approval_already_decided": (ConflictError, "The plan was already decided the other way"),
    "stale_approval": (ConflictError, "The plan changed since the approval was requested"),
}


def _approval_error(exc: AgentError) -> AppError:
    cls, message = _APPROVAL_ERRORS.get(exc.code, (ConflictError, "Plan decision refused"))
    err = cls(message, details={"reason": exc.code})
    return err


def _error(job: ResearchJob) -> JobError | None:
    if not job.error:
        return None
    return JobError(code=str(job.error.get("code", "error"))[:64],
                    retryable=job.error.get("retryable"))


def _summary(job: ResearchJob, report: tuple[uuid.UUID, int] | None) -> dict[str, Any]:
    return {"id": job.id, "topic": job.topic, "status": job.status.value,
            "created_at": job.created_at, "updated_at": job.updated_at,
            "started_at": job.started_at, "completed_at": job.completed_at,
            "error": _error(job), "report_id": report[0] if report else None,
            "report_version": report[1] if report else None}


async def _detail(jobs: JobServiceDep, runner: RunnerDep, job: ResearchJob) -> JobDetail:
    report = (await jobs.reports_of([job.id])).get(job.id)
    return JobDetail(**_summary(job, report), description=job.description,
                     plan_attempts=job.plan_attempts, has_plan=job.plan is not None,
                     running=runner.active(job.id))


def _approval(row: Approval) -> ApprovalInfo:
    attempt = row.plan_snapshot.get("attempt") if isinstance(row.plan_snapshot, dict) else None
    return ApprovalInfo(id=row.id, status=row.status.value,
                        plan_attempt=attempt if isinstance(attempt, int) else None,
                        created_at=row.created_at, decided_at=row.decided_at)


# ====================================================================== jobs


@router.post("", status_code=status.HTTP_201_CREATED, response_model=JobDetail,
             summary="Create a research job",
             description="Creates a job for the topic and (by default) starts the existing "
                         "agent driver in the background: it plans, then stops at the plan "
                         "approval. Send ``Idempotency-Key`` to make retries safe: the same "
                         "key returns the existing job (200) instead of a duplicate.")
async def create_job(body: JobCreateRequest, user: CurrentUser, jobs: JobServiceDep,
                     runner: RunnerDep, response: Response,
                     idempotency_key: Annotated[str | None, Header(
                         alias="Idempotency-Key")] = None) -> JobDetail:
    if idempotency_key is not None and not _IDEMPOTENCY.match(idempotency_key):
        raise AppError("Idempotency-Key must be 1-100 characters of [A-Za-z0-9._:-]",
                       details={"reason": "invalid_idempotency_key"})
    job, created = await jobs.create(user.id, topic=body.topic, description=body.description,
                                     idempotency_key=idempotency_key)
    if not created:
        response.status_code = status.HTTP_200_OK
    elif body.start:
        await runner.start(user.id, job.id, mode="create")
    return await _detail(jobs, runner, await jobs.get(user.id, job.id))


@router.get("", response_model=Page[JobSummary], summary="List the user's jobs",
            description="Newest first. Optional ``status`` filter.")
async def list_jobs(user: CurrentUser, jobs: JobServiceDep,
                    limit: Annotated[int, Query(ge=1, le=100)] = 20,
                    offset: Annotated[int, Query(ge=0)] = 0,
                    status_filter: Annotated[JobStatus | None, Query(alias="status")] = None,
                    ) -> Page[JobSummary]:
    rows, total = await jobs.list(user.id, limit=limit, offset=offset, status=status_filter)
    reports = await jobs.reports_of([j.id for j in rows])
    return Page[JobSummary](items=[JobSummary(**_summary(j, reports.get(j.id))) for j in rows],
                            total=total, limit=limit, offset=offset)


@router.get("/{job_id}", response_model=JobDetail, summary="Job details")
async def get_job(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                  runner: RunnerDep) -> JobDetail:
    return await _detail(jobs, runner, await jobs.get(user.id, job_id))


@router.get("/{job_id}/status", response_model=JobStatusResponse,
            summary="Execution status",
            description="Job status, task progress, the latest plan approval, the report "
                        "version and its AUTHORITATIVE approval state (``approval_state``).")
async def job_status(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                     reports: ReportServiceDep, runner: RunnerDep) -> JobStatusResponse:
    job = await jobs.get(user.id, job_id)
    report = (await jobs.reports_of([job.id])).get(job.id)
    approval = await jobs.latest_approval(job.id)
    return JobStatusResponse(
        job_id=job.id, status=job.status.value, running=runner.active(job.id),
        error=_error(job), plan_attempts=job.plan_attempts,
        approval=_approval(approval) if approval else None,
        tasks=TaskProgress(**await jobs.task_counts(job.id)),
        report_id=report[0] if report else None,
        report_version=report[1] if report else None,
        report_approval=await reports.approval(user.id, job.id) if report else None,
        last_event_id=await jobs.last_event_id(job.id))


@router.get("/{job_id}/tasks", response_model=list[TaskInfo],
            summary="Research tasks and their sources",
            description="Every task (question) of the job with its sources as Stage 5 "
                        "recorded them (search rank, fetch status, evidence count).")
async def job_tasks(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                    request: Request) -> list[TaskInfo]:
    job = await jobs.get(user.id, job_id)
    db = get_database(request)
    async with db.session_factory() as session:
        tasks = (await session.execute(
            sa.select(ResearchTask).where(ResearchTask.job_id == job.id)
            .order_by(ResearchTask.question_key, ResearchTask.iteration))).scalars().all()
        out = []
        for t in tasks:
            links = await TaskSourceRepository(session).list_for_task(t.id)
            error_reason = t.error.get("reason") if isinstance(t.error, dict) else None
            out.append(TaskInfo(
                id=t.id, question_key=t.question_key, question=t.question,
                iteration=t.iteration, status=t.status.value,
                error_reason=error_reason if isinstance(error_reason, str) else None,
                sources=[TaskSourceInfo(url=s.url, status=s.status.value, reason=s.reason,
                                        search_rank=s.search_rank,
                                        evidence_count=getattr(s, "evidence_count", None))
                         for s in links]))
    return out


@router.post("/{job_id}/resume", status_code=status.HTTP_202_ACCEPTED,
             response_model=JobDetail, summary="Resume or retry a job",
             description="Runs the existing driver again (it reuses every finished step). "
                         "409 when a run is active, the plan awaits a decision, the plan was "
                         "rejected, the job completed (there is no revision loop) or was "
                         "cancelled.")
async def resume_job(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                     runner: RunnerDep) -> JobDetail:
    await runner.start(user.id, job_id, mode="resume")
    return await _detail(jobs, runner, await jobs.get(user.id, job_id))


@router.post("/{job_id}/cancel", response_model=JobDetail, summary="Cancel a job",
             description="Allowed only while no run is active (409 ``job_running``): the "
                         "driver cannot be interrupted safely mid-step. Supersedes a pending "
                         "plan approval. Idempotent for an already cancelled job.")
async def cancel_job(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                     runner: RunnerDep) -> JobDetail:
    job = await jobs.cancel(user.id, job_id, active=runner.active)
    return await _detail(jobs, runner, job)


# ====================================================================== plan and approval


@router.get("/{job_id}/plan", response_model=PlanResponse, summary="The research plan",
            description="404 ``plan_not_ready`` until the Planner has stored a plan.")
async def get_plan(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep) -> PlanResponse:
    job = await jobs.get(user.id, job_id)
    if job.plan is None:
        raise NotFoundError("The plan is not ready", details={"reason": "plan_not_ready"})
    try:
        plan = validate_plan(job.plan)
    except PlanError:
        raise ConflictError("The stored plan is invalid",
                            details={"reason": "invalid_plan"}) from None
    data = plan.to_json()
    return PlanResponse(job_id=job.id, attempt=plan.attempt,
                        prompt_version=data.get("prompt_version"),
                        questions=[PlanQuestion(key=q.key, question=q.question,
                                                queries=list(q.queries))
                                   for q in plan.questions])


@router.get("/{job_id}/approval", response_model=ApprovalInfo,
            summary="The latest plan approval",
            description="``pending`` means the user must approve or reject the plan.")
async def get_approval(job_id: uuid.UUID, user: CurrentUser,
                       jobs: JobServiceDep) -> ApprovalInfo:
    job = await jobs.get(user.id, job_id)
    row = await jobs.latest_approval(job.id)
    if row is None:
        raise NotFoundError("No plan approval exists yet",
                            details={"reason": "approval_not_requested"})
    return _approval(row)


async def _decide(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                  runner: RunnerDep, request: Request, *, approve: bool,
                  feedback: str | None) -> PlanDecisionResponse:
    from proofloom.agents.driver import SqlApprovalStore
    job = await jobs.get(user.id, job_id)
    if job.status is JobStatus.CANCELLED:
        raise ConflictError("The job was cancelled", details={"reason": "job_cancelled"})
    store = SqlApprovalStore(get_database(request).session_factory)
    try:
        await store.decide(user.id, job_id, approve=approve, decided_by=user.id,
                           feedback=feedback)
    except AgentError as exc:
        raise _approval_error(exc) from None
    if approve:
        await runner.start(user.id, job_id, mode="approved")   # no-op if already running
    row = await jobs.latest_approval(job_id)
    assert row is not None
    return PlanDecisionResponse(approval=_approval(row),
                                job=await _detail(jobs, runner, await jobs.get(user.id, job_id)))


@router.post("/{job_id}/plan/approve", response_model=PlanDecisionResponse,
             summary="Approve the pending plan",
             description="Decides the pending approval through the existing approval store "
                         "(locked; a repeated approve is idempotent; a plan that changed since "
                         "the request is refused) and continues the driver in the background.")
async def approve_plan(job_id: uuid.UUID, body: PlanDecisionRequest, user: CurrentUser,
                       jobs: JobServiceDep, runner: RunnerDep,
                       request: Request) -> PlanDecisionResponse:
    return await _decide(job_id, user, jobs, runner, request, approve=True,
                         feedback=body.feedback)


@router.post("/{job_id}/plan/reject", response_model=PlanDecisionResponse,
             summary="Reject the pending plan",
             description="The job fails with ``plan_rejected``; it is not resumable.")
async def reject_plan(job_id: uuid.UUID, body: PlanDecisionRequest, user: CurrentUser,
                      jobs: JobServiceDep, runner: RunnerDep,
                      request: Request) -> PlanDecisionResponse:
    return await _decide(job_id, user, jobs, runner, request, approve=False,
                         feedback=body.feedback)


# ====================================================================== report and events


@router.get("/{job_id}/report", response_model=ReportDetail, summary="The job's report",
            description="404 until the Writer has stored a first revision.")
async def job_report(job_id: uuid.UUID, user: CurrentUser,
                     reports: ReportServiceDep) -> ReportDetail:
    report_id = await reports.report_id_for_job(user.id, job_id)
    return await reports.detail(user.id, report_id)


@router.get("/{job_id}/events", summary="Live job events (Server-Sent Events)",
            response_class=StreamingResponse,
            responses={200: {"content": {"text/event-stream": {}},
                             "description": "An SSE stream; see docs/frontend-api-contract.md"}},
            description="Streams the job's persisted events in order. Reconnect with "
                        "``Last-Event-ID`` (or ``?last_event_id=``) to replay what was missed. "
                        "Heartbeat comments keep the connection alive; ``stream.end`` closes "
                        "the stream after a terminal job state.")
async def job_events(job_id: uuid.UUID, user: CurrentUser, jobs: JobServiceDep,
                     request: Request, sse: SseSettingsDep,
                     last_event_header: Annotated[str | None, Header(
                         alias="Last-Event-ID")] = None,
                     last_event_id: Annotated[str | None, Query()] = None,
                     ) -> StreamingResponse:
    await jobs.get(user.id, job_id)                  # 404 for another user's job
    after = parse_last_event_id(last_event_header, last_event_id)
    body = stream_events(get_database(request).session_factory, job_id, after=after,
                         disconnected=request.is_disconnected, settings=sse)
    return StreamingResponse(body, media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no",
        "Connection": "keep-alive"})
