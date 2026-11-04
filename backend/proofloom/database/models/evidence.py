"""Sources (fetched web documents) and evidence passages extracted from them."""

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
from proofloom.database.models.enums import EvidenceType, SourceType


class Source(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A real, fetched document. Deduplicated globally by normalised URL hash."""

    __tablename__ = "sources"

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
        JSONB, nullable=False, default=dict, server_default=sa.text("'{}'::jsonb")
    )


class Evidence(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    """A verbatim passage from a source, tied to the job and task that collected it."""

    __tablename__ = "evidence"
    __table_args__ = (
        # Same passage from the same source is stored once per job.
        sa.UniqueConstraint("job_id", "source_id", "passage_hash"),
        sa.CheckConstraint(
            "relevance_score >= 0 AND relevance_score <= 1", name="relevance_score_range"
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("sources.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    passage: Mapped[str] = mapped_column(sa.Text, nullable=False)
    passage_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    summary: Mapped[str | None] = mapped_column(sa.Text)
    relevance_score: Mapped[float] = mapped_column(sa.Float, nullable=False)
    evidence_type: Mapped[EvidenceType] = mapped_column(
        str_enum(EvidenceType, "evidence_type"),
        nullable=False,
        default=EvidenceType.FACT,
        server_default=EvidenceType.FACT.value,
    )
    extraction_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sa.text("'{}'::jsonb")
    )
