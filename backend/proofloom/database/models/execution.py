"""Execution records: agent runs, human approvals and the replayable workflow event log."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from proofloom.database.base import (
    Base,
    CreatedAtMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
    str_enum,
)
from proofloom.database.models.enums import AgentRunStatus, ApprovalStatus

_EMPTY_JSON = sa.text("'{}'::jsonb")


class AgentRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One attempt of one logical agent execution (plan v6 §4).

    ``execution_key = "{scope}:a{attempt}"`` is unique per job, and ``node_name`` holds the
    scope. A running attempt holds a lease: ``lease_token`` and ``lease_expires_at`` are both set
    or both NULL, and expiry is compared with the database's ``clock_timestamp()``.
    ``execution_key`` is nullable only so that rows written before migration 0003 need no
    invented keys.
    """

    __tablename__ = "agent_runs"
    __table_args__ = (
        sa.Index("ix_agent_runs_job_started", "job_id", "started_at"),
        sa.UniqueConstraint("job_id", "execution_key"),
        sa.CheckConstraint("(lease_token IS NULL) = (lease_expires_at IS NULL)",
                           name="lease_pair"),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("research_tasks.id", ondelete="SET NULL"), index=True
    )
    agent_name: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    node_name: Mapped[str | None] = mapped_column(sa.String(64))
    execution_key: Mapped[str | None] = mapped_column(sa.String(200))
    lease_token: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid)
    lease_expires_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    status: Mapped[AgentRunStatus] = mapped_column(
        str_enum(AgentRunStatus, "agent_run_status"),
        nullable=False,
        default=AgentRunStatus.RUNNING,
        server_default=AgentRunStatus.RUNNING.value,
    )
    model_name: Mapped[str | None] = mapped_column(sa.String(128))
    retry_count: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    # Summaries only (redacted/truncated) — never full prompts with sensitive data.
    input_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
    output_summary: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
    tool_calls: Mapped[list[Any]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=sa.text("'[]'::jsonb")
    )
    token_usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
    )
    ended_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    duration_ms: Mapped[int | None] = mapped_column(sa.Integer)


class Approval(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "approvals"
    __table_args__ = (
        # At most one open approval per job — prevents double-resume of a paused graph.
        sa.Index(
            "uq_approvals_one_pending_per_job",
            "job_id",
            unique=True,
            postgresql_where=sa.text("status = 'pending'"),
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[ApprovalStatus] = mapped_column(
        str_enum(ApprovalStatus, "approval_status"),
        nullable=False,
        default=ApprovalStatus.PENDING,
        server_default=ApprovalStatus.PENDING.value,
    )
    plan_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    edited_plan: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    feedback: Mapped[str | None] = mapped_column(sa.Text)
    interrupt_id: Mapped[str | None] = mapped_column(sa.String(128))
    decided_by: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("users.id", ondelete="SET NULL")
    )
    decided_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))


class ResearchEvent(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """Durable, ordered workflow event log backing SSE streaming and replay.

    ``seq`` is a monotonically increasing identity used as the SSE ``id`` so a reconnecting
    client can send ``Last-Event-ID`` and receive exactly the events it missed.
    """

    __tablename__ = "research_events"
    __table_args__ = (
        sa.Index("ix_research_events_job_seq", "job_id", "seq"),
        # Lets a node that re-executes (resume after interrupt, retry) emit idempotently.
        sa.UniqueConstraint("job_id", "idempotency_key"),
    )

    seq: Mapped[int] = mapped_column(
        sa.BigInteger, sa.Identity(always=True), nullable=False, unique=True
    )
    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    agent_name: Mapped[str | None] = mapped_column(sa.String(64))
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
    idempotency_key: Mapped[str | None] = mapped_column(sa.String(200))
