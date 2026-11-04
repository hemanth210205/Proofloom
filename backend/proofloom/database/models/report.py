"""Reports, immutable report revisions, claims and claim→evidence links."""

from __future__ import annotations

import uuid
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
from proofloom.database.models.enums import (
    ClaimEvidenceRelation,
    ReportStatus,
    VerificationStatus,
)


class Report(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """The report for a job. Content lives in ``report_revisions`` (never overwritten)."""

    __tablename__ = "reports"

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    current_version: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    status: Mapped[ReportStatus] = mapped_column(
        str_enum(ReportStatus, "report_status"),
        nullable=False,
        default=ReportStatus.DRAFT,
        server_default=ReportStatus.DRAFT.value,
    )


class ReportRevision(UUIDPrimaryKeyMixin, CreatedAtMixin, Base):
    __tablename__ = "report_revisions"
    __table_args__ = (
        sa.UniqueConstraint("report_id", "version"),
        sa.CheckConstraint("version >= 1", name="version_positive"),
        sa.CheckConstraint(
            "critic_score IS NULL OR (critic_score >= 0 AND critic_score <= 100)",
            name="critic_score_range",
        ),
    )

    report_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    content: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)  # structured sections
    markdown: Mapped[str | None] = mapped_column(sa.Text)
    critic_review: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    critic_score: Mapped[int | None] = mapped_column(sa.Integer)
    unresolved_issues: Mapped[list[Any]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=sa.text("'[]'::jsonb")
    )


class ResearchClaim(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "research_claims"
    __table_args__ = (
        sa.CheckConstraint(
            "confidence_score IS NULL OR (confidence_score >= 0 AND confidence_score <= 1)",
            name="confidence_score_range",
        ),
    )

    report_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # Claims are extracted per revision, so verification history is preserved per version.
    revision_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("report_revisions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    section: Mapped[str | None] = mapped_column(sa.String(64))
    claim_text: Mapped[str] = mapped_column(sa.Text, nullable=False)
    verification_status: Mapped[VerificationStatus] = mapped_column(
        str_enum(VerificationStatus, "verification_status"),
        nullable=False,
        default=VerificationStatus.UNVERIFIED,
        server_default=VerificationStatus.UNVERIFIED.value,
    )
    confidence_score: Mapped[float | None] = mapped_column(sa.Float)


class ClaimEvidence(CreatedAtMixin, Base):
    __tablename__ = "claim_evidence"

    claim_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_claims.id", ondelete="CASCADE"), primary_key=True
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("evidence.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    relationship_type: Mapped[ClaimEvidenceRelation] = mapped_column(
        str_enum(ClaimEvidenceRelation, "claim_evidence_relation"), nullable=False
    )
