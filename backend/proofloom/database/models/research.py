"""Projects, jobs and the per-question research tasks inside a job."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from proofloom.database.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, str_enum
from proofloom.database.models.enums import JobStatus, TaskStatus

_EMPTY_JSON = sa.text("'{}'::jsonb")


class ResearchProject(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "research_projects"

    owner_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(sa.String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(sa.Text)


class ResearchJob(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "research_jobs"
    __table_args__ = (
        sa.Index("ix_research_jobs_owner_created", "owner_id", sa.text("created_at DESC")),
        sa.CheckConstraint("revision_count >= 0", name="revision_count_non_negative"),
        sa.CheckConstraint("plan_attempts >= 0", name="plan_attempts_non_negative"),
    )

    project_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_projects.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    # Denormalised owner for cheap, index-backed ownership checks on every request.
    owner_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    # LangGraph checkpoint thread for this job; one thread per job, never reused.
    thread_id: Mapped[str] = mapped_column(sa.String(64), nullable=False, unique=True)
    topic: Mapped[str] = mapped_column(sa.Text, nullable=False)
    description: Mapped[str | None] = mapped_column(sa.Text)
    status: Mapped[JobStatus] = mapped_column(
        str_enum(JobStatus, "job_status"),
        nullable=False,
        default=JobStatus.QUEUED,
        server_default=JobStatus.QUEUED.value,
        index=True,
    )
    config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    plan_attempts: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    revision_count: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))


class ResearchTask(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One research question assigned to the researcher agent in a given iteration."""

    __tablename__ = "research_tasks"
    __table_args__ = (
        # Guarantees the same question is never executed twice in the same iteration.
        sa.UniqueConstraint("job_id", "question_key", "iteration"),
        # Target of composite FKs (task_sources) that prove a task belongs to the stated job.
        sa.UniqueConstraint("id", "job_id"),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question_key: Mapped[str] = mapped_column(sa.String(32), nullable=False)  # e.g. RQ-001
    question: Mapped[str] = mapped_column(sa.Text, nullable=False)
    category: Mapped[str | None] = mapped_column(sa.String(64))
    priority: Mapped[str | None] = mapped_column(sa.String(16))
    iteration: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    status: Mapped[TaskStatus] = mapped_column(
        str_enum(TaskStatus, "task_status"),
        nullable=False,
        default=TaskStatus.PENDING,
        server_default=TaskStatus.PENDING.value,
    )
    result_summary: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
