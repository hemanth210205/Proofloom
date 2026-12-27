"""Product-facing API schemas: research jobs, plans, approvals, reports, revisions, citations,
reviews, approval state and the SSE event envelope.

Framework-neutral JSON contracts (see docs/frontend-api-contract.md). Request bodies forbid
unknown fields; nothing a client sends can carry agent output or approval state.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from proofloom.tools.text import normalise_inline

JobStatusName = Literal["queued", "planning", "awaiting_approval", "running", "completed",
                        "failed", "cancelled", "interrupted"]


# ====================================================================== jobs


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=3, max_length=500,
                       description="The research topic; the Planner derives questions from it.")
    description: str | None = Field(default=None, max_length=4000,
                                    description="Optional scope notes stored with the job.")
    start: bool = Field(default=True, description="Start planning immediately.")

    @field_validator("topic")
    @classmethod
    def _topic(cls, v: str) -> str:
        v = normalise_inline(v)
        if len(v) < 3:
            raise ValueError("topic must contain at least 3 characters")
        return v

    @field_validator("description")
    @classmethod
    def _description(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None


class JobError(BaseModel):
    code: str
    retryable: bool | None = None


class JobSummary(BaseModel):
    id: uuid.UUID
    topic: str
    status: JobStatusName
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error: JobError | None
    report_id: uuid.UUID | None = None
    report_version: int | None = None


class JobDetail(JobSummary):
    description: str | None
    plan_attempts: int
    has_plan: bool
    running: bool = Field(description="A run of this job is active in this API process.")


class TaskProgress(BaseModel):
    pending: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    skipped: int = 0


class JobStatusResponse(BaseModel):
    job_id: uuid.UUID
    status: JobStatusName
    running: bool
    error: JobError | None
    plan_attempts: int
    approval: ApprovalInfo | None
    tasks: TaskProgress
    report_id: uuid.UUID | None
    report_version: int | None
    report_approval: ApprovalStateResponse | None
    last_event_id: int | None = Field(description="Highest event id currently stored.")


class TaskSourceInfo(BaseModel):
    url: str
    status: str
    reason: str | None
    search_rank: int | None
    evidence_count: int | None


class TaskInfo(BaseModel):
    id: uuid.UUID
    question_key: str
    question: str
    iteration: int
    status: str
    error_reason: str | None = None
    sources: list[TaskSourceInfo]


# ====================================================================== plan and approval


class PlanQuestion(BaseModel):
    key: str
    question: str
    queries: list[str]


class PlanResponse(BaseModel):
    job_id: uuid.UUID
    attempt: int
    prompt_version: str | None
    questions: list[PlanQuestion]


class ApprovalInfo(BaseModel):
    id: uuid.UUID
    status: Literal["pending", "approved", "rejected", "superseded"]
    plan_attempt: int | None
    created_at: datetime
    decided_at: datetime | None


class PlanDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback: str | None = Field(default=None, max_length=2000,
                                 description="Optional note stored on the approval row only.")


class PlanDecisionResponse(BaseModel):
    approval: ApprovalInfo
    job: JobDetail


# ====================================================================== reports


class ApprovalStateResponse(BaseModel):
    """Authoritative approval validity (``approval_state``: one consistent read-only
    snapshot). ``approved`` is the ONLY field a client may use to show "approved"."""

    approved: bool
    reason: str | None = Field(description="Why the report is not (validly) approved.")
    current_version: int | None
    approved_version: int | None = Field(
        description="Stored value; informational. A non-null value does NOT mean approved.")


class ReportSummary(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    title: str
    topic: str
    current_version: int
    created_at: datetime
    updated_at: datetime
    approval: ApprovalStateResponse


class RevisionSummary(BaseModel):
    version: int
    created_at: datetime
    critic_score: int | None
    decision: str | None
    final: bool | None
    issue_counts: dict[str, int]


class SentenceOut(BaseModel):
    text: str
    refs: list[str]


class SectionOut(BaseModel):
    heading: str
    paragraphs: list[list[SentenceOut]]


class ClaimOut(BaseModel):
    id: uuid.UUID
    section: str | None
    text: str
    verification_status: str
    confidence: float | None
    evidence_ids: list[uuid.UUID]


class RevisionDetail(BaseModel):
    report_id: uuid.UUID
    version: int
    created_at: datetime
    title: str
    summary: list[list[SentenceOut]]
    sections: list[SectionOut]
    limitations: list[str]
    open_questions: list[str]
    markdown: str | None
    claims: list[ClaimOut]
    critic_score: int | None


class ReportDetail(ReportSummary):
    revisions: int
    current_revision: RevisionDetail


class CitationOut(BaseModel):
    ref: str = Field(description="The inline citation token used in sentences, e.g. T1-E2.")
    evidence_id: uuid.UUID
    task_id: uuid.UUID
    source_id: uuid.UUID
    url: str
    title: str | None
    domain: str
    publication_date: str | None
    retrieved_at: str | None
    provenance: str
    passage: str | None = Field(description="The cited evidence passage (snapshot-bound).")
    passage_hash: str
    integrity: Literal["ok", "mismatch", "missing"]


class IssueOut(BaseModel):
    id: str
    code: str
    severity: str
    target: str
    first_seen_version: int
    infrastructure: bool


class ReviewResponse(BaseModel):
    version: int
    reviewed: bool
    decision: str | None = None
    reason: str | None = None
    final: bool | None = None
    critic_attempt: int | None = None
    score: int | None = None
    metrics: dict[str, Any] | None = None
    issues: list[IssueOut] = Field(default_factory=list)
    conflict_coverage: dict[str, int] = Field(default_factory=dict)
    coverage_status: str | None = None
    feedback: list[dict[str, Any]] = Field(default_factory=list)
    verdicts: dict[str, str] = Field(default_factory=dict,
                                     description="claim id → verdict")


# ====================================================================== events


class EventOut(BaseModel):
    """One persisted research event, as sent in an SSE ``data:`` line."""

    id: int = Field(description="Event sequence id; also the SSE ``id:``.")
    job_id: uuid.UUID
    type: str
    agent: str | None
    created_at: datetime
    payload: dict[str, Any]


JobStatusResponse.model_rebuild()
