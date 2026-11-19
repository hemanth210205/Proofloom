"""Sources (fetched web documents), their per-task links, and evidence passages.

Ownership chain (enforced by the database, not only by code):

    research_tasks (UNIQUE id, job_id)
        ▲ (task_id, job_id)
    task_sources (UNIQUE task_id, job_id, source_id) ──► sources (global, deduplicated)
        ▲ (task_id, job_id, source_id)
    evidence

``sources`` are shared across users and jobs for deduplication. They are only ever reachable
through a job's own ``task_sources``/``evidence`` rows, and an evidence row can only quote a
source that is linked to ITS OWN task of ITS OWN job.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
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
from proofloom.database.models.enums import EvidenceType, SourceType, TaskSourceStatus

# Hard DB ceiling for stored extracted text; FetchSettings.max_text_chars may not exceed it.
SOURCE_TEXT_MAX_CHARS = 500_000
_EMPTY_JSON = sa.text("'{}'::jsonb")


class Source(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A real, fetched document. Deduplicated globally by normalised URL hash."""

    __tablename__ = "sources"
    __table_args__ = (
        sa.CheckConstraint(
            f"content_text IS NULL OR char_length(content_text) <= {SOURCE_TEXT_MAX_CHARS}",
            name="content_text_max_length",
        ),
    )

    url: Mapped[str] = mapped_column(sa.Text, nullable=False)
    normalized_url: Mapped[str] = mapped_column(sa.Text, nullable=False)
    url_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False, unique=True)  # sha256
    title: Mapped[str | None] = mapped_column(sa.Text)
    domain: Mapped[str] = mapped_column(sa.String(255), nullable=False, index=True)
    publication_date: Mapped[date | None] = mapped_column(sa.Date)
    retrieved_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True), nullable=False)
    content_hash: Mapped[str | None] = mapped_column(sa.String(64), index=True)  # sha256
    source_type: Mapped[SourceType] = mapped_column(
        str_enum(SourceType, "source_type"),
        nullable=False,
        default=SourceType.OTHER,
        server_default=SourceType.OTHER.value,
    )
    source_quality_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
    # Extracted plain text of the latest fetch (no HTML). A provenance cache: evidence offsets
    # refer to it. May be purged (set NULL) without losing evidence, whose passages are copies.
    content_text: Mapped[str | None] = mapped_column(sa.Text)
    # final_url, http_status, content_type, bytes, extractor, extractor_version, language, ...
    fetch_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )


class TaskSource(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """One candidate URL considered by one research task, and what happened to it.

    Records rejected and failed candidates too, so "why wasn't this source used?" is answerable.
    It is also the ONLY path by which a (global) source is attached to a job.
    """

    __tablename__ = "task_sources"
    __table_args__ = (
        # Idempotent re-runs: one row per candidate URL per task.
        sa.UniqueConstraint("task_id", "url_hash"),
        # One row per source per task; target of evidence's composite FK. NULL source_ids
        # (unfetched candidates) never collide.
        sa.UniqueConstraint("task_id", "job_id", "source_id"),
        # The task must belong to the stated job.
        sa.ForeignKeyConstraint(
            ["task_id", "job_id"], ["research_tasks.id", "research_tasks.job_id"],
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("search_rank IS NULL OR search_rank >= 1", name="search_rank_positive"),
        sa.CheckConstraint("evidence_count >= 0", name="evidence_count_non_negative"),
        sa.CheckConstraint(
            "status NOT IN ('fetched', 'cached') OR source_id IS NOT NULL",
            name="fetched_requires_source",
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    source_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("sources.id", ondelete="RESTRICT"), index=True
    )
    url: Mapped[str] = mapped_column(sa.Text, nullable=False)  # as returned by search
    url_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)  # of the normalised URL
    provider: Mapped[str | None] = mapped_column(sa.String(32))
    search_query: Mapped[str | None] = mapped_column(sa.Text)
    search_rank: Mapped[int | None] = mapped_column(sa.Integer)
    status: Mapped[TaskSourceStatus] = mapped_column(
        str_enum(TaskSourceStatus, "task_source_status"),
        nullable=False,
        default=TaskSourceStatus.CANDIDATE,
        server_default=TaskSourceStatus.CANDIDATE.value,
    )
    reason: Mapped[str | None] = mapped_column(sa.String(64))  # e.g. blocked_ssrf, http_404
    # Best chunk's RAW BM25 score for this task (comparable only within this task's ranking).
    relevance_raw: Mapped[float | None] = mapped_column(sa.Float)
    evidence_count: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )


class Evidence(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """A verbatim passage from a source, tied to the job and task that collected it.

    Immutable once written (trigger ``evidence_immutable``, migration 0003): its content, linkage
    and score columns cannot be UPDATEd. Cited evidence cannot be deleted (claim_evidence FK).
    """

    __tablename__ = "evidence"
    __table_args__ = (
        # Same passage from the same source is stored once per job.
        sa.UniqueConstraint("job_id", "source_id", "passage_hash"),
        # Target of claim_evidence's composite FK (claims cite evidence of their own job).
        sa.UniqueConstraint("id", "job_id"),
        sa.CheckConstraint(
            "relevance_score >= 0 AND relevance_score <= 1", name="relevance_score_range"
        ),
        # The quoted source must be linked to THIS task of THIS job via task_sources.
        sa.ForeignKeyConstraint(
            ["task_id", "job_id", "source_id"],
            ["task_sources.task_id", "task_sources.job_id", "task_sources.source_id"],
            ondelete="CASCADE",
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False, index=True)
    # Direct FK kept on purpose: explicit RESTRICT on deleting a quoted source (also implied via
    # task_sources) and the join path for ix_evidence_source_id.
    source_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("sources.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    passage: Mapped[str] = mapped_column(sa.Text, nullable=False)
    passage_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    summary: Mapped[str | None] = mapped_column(sa.Text)
    # Within-task rank: ranking_score / best ranking_score in the task. NOT a probability.
    relevance_score: Mapped[float] = mapped_column(sa.Float, nullable=False)
    # RAW ranking score (e.g. BM25); comparable only within one task's ranking.
    ranking_score: Mapped[float | None] = mapped_column(sa.Float)
    ranking_method: Mapped[str | None] = mapped_column(sa.String(32))  # e.g. "bm25-v1"
    evidence_type: Mapped[EvidenceType] = mapped_column(
        str_enum(EvidenceType, "evidence_type"),
        nullable=False,
        default=EvidenceType.FACT,
        server_default=EvidenceType.FACT.value,
    )
    extraction_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=_EMPTY_JSON
    )
