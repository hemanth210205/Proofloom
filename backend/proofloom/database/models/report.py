"""Reports, immutable report revisions, claims and claim→evidence links.

Integrity (migration 0003, plan v6 §3/§7):

* claims and their evidence links carry ``job_id`` and composite FKs: a claim belongs to a report
  of ITS job and to a revision of ITS report, and it can only cite evidence of ITS OWN job,
  ``(evidence_id, job_id) → evidence(id, job_id)``.
* cited evidence cannot be deleted (``claim_evidence → evidence`` is NO ACTION).
* ``reports.approved_version`` references ``report_revisions(report_id, version)``, i.e. the 0001
  unique ``uq_report_revisions_report_id_version``.
* trigger ``report_revisions_content_immutable`` rejects any UPDATE of a revision's ``id``,
  ``report_id``, ``version``, ``content`` or ``markdown`` (critic fields stay writable).
"""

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
    __table_args__ = (
        # Target of research_claims' composite FK (a claim's report is of the claim's job).
        sa.UniqueConstraint("id", "job_id"),
        sa.CheckConstraint(
            "approved_version IS NULL OR "
            "(approved_version >= 1 AND approved_version <= current_version)",
            name="approved_version_valid",
        ),
        # Target: the existing uq_report_revisions_report_id_version (migration 0001).
        sa.ForeignKeyConstraint(
            ["id", "approved_version"],
            ["report_revisions.report_id", "report_revisions.version"],
            name="fk_reports_approved_revision",
            use_alter=True,
        ),
    )

    job_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_jobs.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    title: Mapped[str] = mapped_column(sa.Text, nullable=False)
    current_version: Mapped[int] = mapped_column(
        sa.Integer, nullable=False, default=0, server_default="0"
    )
    # Latest APPROVED revision; kept when a forced revision reopens the report as draft.
    approved_version: Mapped[int | None] = mapped_column(sa.Integer)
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
        # Target of research_claims' composite FK (a claim's revision is of the claim's report).
        sa.UniqueConstraint("id", "report_id"),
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
        # Target of claim_evidence's composite FK.
        sa.UniqueConstraint("id", "job_id"),
        sa.ForeignKeyConstraint(
            ["report_id", "job_id"], ["reports.id", "reports.job_id"],
            name="fk_research_claims_report_job", ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["revision_id", "report_id"], ["report_revisions.id", "report_revisions.report_id"],
            name="fk_research_claims_revision_report", ondelete="CASCADE",
        ),
    )

    report_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False, index=True)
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
    __table_args__ = (
        sa.ForeignKeyConstraint(
            ["claim_id", "job_id"], ["research_claims.id", "research_claims.job_id"],
            name="fk_claim_evidence_claim_job", ondelete="CASCADE",
        ),
        # NO ACTION: cited evidence can never be deleted, and only evidence of the claim's own
        # job can be cited. DEFERRED (checked at commit) so that deleting a whole job passes:
        # PostgreSQL runs each nested cascade as its own statement, so an immediate check would
        # fire after the evidence cascade but before job → report → claim → claim_evidence.
        sa.ForeignKeyConstraint(
            ["evidence_id", "job_id"], ["evidence.id", "evidence.job_id"],
            name="fk_claim_evidence_evidence_job", deferrable=True, initially="DEFERRED",
        ),
        sa.Index("ix_claim_evidence_evidence_id_job_id", "evidence_id", "job_id"),
    )

    claim_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("research_claims.id", ondelete="CASCADE"), primary_key=True
    )
    evidence_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, index=True)
    job_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    relationship_type: Mapped[ClaimEvidenceRelation] = mapped_column(
        str_enum(ClaimEvidenceRelation, "claim_evidence_relation"), nullable=False
    )
