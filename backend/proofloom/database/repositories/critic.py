"""Critic reads and writes (plan v6 §5, §6). Used only by ``agents.critic``.

Writes happen in the agent store's finish transaction, which holds the job row
``FOR NO KEY UPDATE`` (the same parent lock as the Writer), so a review is never applied
concurrently with a new revision of the same job. Only the revision's critic fields are
updated (``critic_review``, ``critic_score``, ``unresolved_issues``): the 0003 content trigger
forbids changing ``content``/``markdown``/``version``.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import (
    ClaimEvidence,
    Evidence,
    Report,
    ReportRevision,
    ResearchClaim,
    ResearchTask,
)
from proofloom.database.models.enums import ReportStatus, VerificationStatus


def revision_stmt(job_id: uuid.UUID, version: int) -> Select[Any]:
    return (sa.select(ReportRevision.id, ReportRevision.report_id, ReportRevision.content,
                      ReportRevision.critic_review, ReportRevision.unresolved_issues)
            .join(Report, Report.id == ReportRevision.report_id)
            .where(Report.job_id == job_id, ReportRevision.version == version))


def claims_stmt(job_id: uuid.UUID, revision_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchClaim.id, ResearchClaim.section, ResearchClaim.claim_text,
                      ClaimEvidence.evidence_id)
            .outerjoin(ClaimEvidence, sa.and_(ClaimEvidence.claim_id == ResearchClaim.id,
                                              ClaimEvidence.job_id == ResearchClaim.job_id))
            .where(ResearchClaim.job_id == job_id, ResearchClaim.revision_id == revision_id)
            .order_by(ResearchClaim.id, ClaimEvidence.evidence_id))


def evidence_stmt(evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    """By id only, so a row of another job is SEEN (and reported as foreign), not hidden."""
    return (sa.select(Evidence.id, Evidence.job_id, Evidence.task_id, Evidence.passage,
                      Evidence.passage_hash, Evidence.source_id)
            .where(Evidence.id.in_(list(evidence_ids))))


def owned_evidence_stmt(job_id: uuid.UUID, task_ids: Sequence[uuid.UUID],
                        evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    """Uncited conflict sides: ONLY rows of this job and of the listed (cited) tasks, so a
    corrupt synthesis ref map can never pull another job's or task's passage in."""
    return (sa.select(Evidence.id, Evidence.job_id, Evidence.task_id, Evidence.passage,
                      Evidence.passage_hash, Evidence.source_id)
            .where(Evidence.job_id == job_id, Evidence.task_id.in_(list(task_ids)),
                   Evidence.id.in_(list(evidence_ids))))


def task_summaries_stmt(job_id: uuid.UUID, task_ids: Sequence[uuid.UUID]) -> Select[Any]:
    """``result_summary`` (holding the stored synthesis) of THIS job's listed tasks only."""
    return (sa.select(ResearchTask.id, ResearchTask.result_summary)
            .where(ResearchTask.job_id == job_id, ResearchTask.id.in_(list(task_ids))))


@dataclass(frozen=True, slots=True)
class RevisionRow:
    id: uuid.UUID
    report_id: uuid.UUID
    content: dict[str, Any]
    critic_review: dict[str, Any] | None
    unresolved_issues: list[Any]


@dataclass(frozen=True, slots=True)
class ClaimRow:
    id: uuid.UUID
    section: str | None
    claim_text: str
    evidence_ids: frozenset[uuid.UUID]


@dataclass(frozen=True, slots=True)
class EvidenceRow:
    id: uuid.UUID
    job_id: uuid.UUID
    task_id: uuid.UUID
    passage: str
    passage_hash: str
    source_id: uuid.UUID | None = None      # None only where a caller did not load it


class CriticRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def revision(self, job_id: uuid.UUID, version: int) -> RevisionRow | None:
        row = (await self.session.execute(revision_stmt(job_id, version))).first()
        if row is None:
            return None
        return RevisionRow(row.id, row.report_id, dict(row.content or {}),
                           dict(row.critic_review) if row.critic_review else None,
                           list(row.unresolved_issues or []))

    async def claims(self, job_id: uuid.UUID, revision_id: uuid.UUID) -> list[ClaimRow]:
        grouped: dict[uuid.UUID, tuple[str | None, str, set[uuid.UUID]]] = {}
        for r in (await self.session.execute(claims_stmt(job_id, revision_id))).all():
            entry = grouped.setdefault(r.id, (r.section, r.claim_text, set()))
            if r.evidence_id is not None:
                entry[2].add(r.evidence_id)
        return [ClaimRow(i, s, t, frozenset(e)) for i, (s, t, e) in grouped.items()]

    async def evidence(self, evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, EvidenceRow]:
        if not evidence_ids:
            return {}
        rows = (await self.session.execute(evidence_stmt(evidence_ids))).all()
        return {r.id: EvidenceRow(r.id, r.job_id, r.task_id, r.passage, r.passage_hash,
                                  r.source_id)
                for r in rows}

    async def owned_evidence(self, job_id: uuid.UUID, task_ids: Sequence[uuid.UUID],
                             evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, EvidenceRow]:
        if not task_ids or not evidence_ids:
            return {}
        rows = (await self.session.execute(
            owned_evidence_stmt(job_id, task_ids, evidence_ids))).all()
        return {r.id: EvidenceRow(r.id, r.job_id, r.task_id, r.passage, r.passage_hash,
                                  r.source_id)
                for r in rows}

    async def task_summaries(self, job_id: uuid.UUID, task_ids: Sequence[uuid.UUID],
                             ) -> dict[uuid.UUID, dict[str, Any]]:
        if not task_ids:
            return {}
        rows = (await self.session.execute(task_summaries_stmt(job_id, task_ids))).all()
        return {r.id: dict(r.result_summary or {}) for r in rows}

    async def set_review(self, revision_id: uuid.UUID, *, review: dict[str, Any], score: int,
                         unresolved: list[dict[str, Any]]) -> None:
        await self.session.execute(
            sa.update(ReportRevision).where(ReportRevision.id == revision_id)
            .values(critic_review=review, critic_score=score, unresolved_issues=unresolved))

    async def set_claim_verdict(self, claim_id: uuid.UUID, *, status: VerificationStatus,
                                confidence: float | None) -> None:
        await self.session.execute(
            sa.update(ResearchClaim).where(ResearchClaim.id == claim_id)
            .values(verification_status=status, confidence_score=confidence))

    async def set_report_decision(self, report_id: uuid.UUID, *, status: ReportStatus,
                                  approved_version: int | None) -> None:
        values: dict[str, Any] = {"status": status}
        if approved_version is not None:
            values["approved_version"] = approved_version
        await self.session.execute(sa.update(Report).where(Report.id == report_id)
                                   .values(**values))
