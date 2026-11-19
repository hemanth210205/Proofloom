"""Owner-scoped report reads for the product API: reports, revisions, citations with their
source metadata and evidence passages, Critic reviews and approval state.

Approval is answered ONLY by ``agents.approval.SqlApprovalStore.state`` (one read-only
REPEATABLE READ snapshot, I1 of ``agents.binding``), never by the stored ``reports.status``
column, which can lag behind input changes. Revision content and citation snapshots are
immutable; they are returned as stored (parsed with the Critic's own ``parse_content``).
Every query joins through ``research_jobs.owner_id``: another user's report is a 404.
"""

from __future__ import annotations

import uuid
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.approval import SqlApprovalStore
from proofloom.agents.errors import AgentError
from proofloom.core.errors import NotFoundError
from proofloom.database.models import (
    ClaimEvidence,
    Evidence,
    Report,
    ReportRevision,
    ResearchClaim,
    ResearchJob,
)
from proofloom.schemas.research import (
    ApprovalStateResponse,
    CitationOut,
    ClaimOut,
    IssueOut,
    ReportDetail,
    ReportSummary,
    ReviewResponse,
    RevisionDetail,
    RevisionSummary,
    SectionOut,
    SentenceOut,
)
from proofloom.tools.evidence import passage_hash


def _sentences(paragraphs: Any) -> list[list[SentenceOut]]:
    return [[SentenceOut(text=s.text, refs=list(s.refs)) for s in p] for p in paragraphs]


class ReportService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory
        self.approvals = SqlApprovalStore(session_factory)

    # ------------------------------------------------------------ approval

    async def approval(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalStateResponse:
        try:
            state = await self.approvals.state(owner_id, job_id)
        except AgentError:
            raise NotFoundError("Job not found") from None
        return ApprovalStateResponse(approved=state.valid, reason=state.reason,
                                     current_version=state.version,
                                     approved_version=state.approved_version)

    # ------------------------------------------------------------ lookups

    async def _report(self, session: AsyncSession, owner_id: uuid.UUID, *,
                      report_id: uuid.UUID | None = None,
                      job_id: uuid.UUID | None = None) -> tuple[Report, ResearchJob]:
        stmt = (sa.select(Report, ResearchJob)
                .join(ResearchJob, ResearchJob.id == Report.job_id)
                .where(ResearchJob.owner_id == owner_id))
        stmt = stmt.where(Report.id == report_id) if report_id is not None \
            else stmt.where(Report.job_id == job_id)
        row = (await session.execute(stmt)).first()
        if row is None:
            raise NotFoundError("Report not found")
        return row[0], row[1]

    async def _revision(self, session: AsyncSession, report: Report,
                        version: int | None) -> ReportRevision:
        v = report.current_version if version is None else version
        rev = (await session.execute(sa.select(ReportRevision).where(
            ReportRevision.report_id == report.id, ReportRevision.version == v))
        ).scalar_one_or_none()
        if rev is None:
            raise NotFoundError("Revision not found")
        return rev

    async def report_id_for_job(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> uuid.UUID:
        async with self.session_factory() as session:
            report, _ = await self._report(session, owner_id, job_id=job_id)
        return report.id

    # ------------------------------------------------------------ reads

    async def list(self, owner_id: uuid.UUID, *, limit: int,
                   offset: int) -> tuple[list[ReportSummary], int]:
        async with self.session_factory() as session:
            where = (ResearchJob.owner_id == owner_id,)
            total = (await session.execute(
                sa.select(sa.func.count()).select_from(Report)
                .join(ResearchJob, ResearchJob.id == Report.job_id).where(*where))).scalar_one()
            rows = (await session.execute(
                sa.select(Report, ResearchJob.topic)
                .join(ResearchJob, ResearchJob.id == Report.job_id).where(*where)
                .order_by(Report.updated_at.desc(), Report.id).limit(limit).offset(offset))
            ).all()
        out = []
        for report, topic in rows:
            out.append(await self._summary(owner_id, report, topic))
        return out, int(total)

    async def _summary(self, owner_id: uuid.UUID, report: Report, topic: str) -> ReportSummary:
        return ReportSummary(id=report.id, job_id=report.job_id, title=report.title, topic=topic,
                             current_version=report.current_version,
                             created_at=report.created_at, updated_at=report.updated_at,
                             approval=await self.approval(owner_id, report.job_id))

    async def detail(self, owner_id: uuid.UUID, report_id: uuid.UUID) -> ReportDetail:
        async with self.session_factory() as session:
            report, job = await self._report(session, owner_id, report_id=report_id)
            count = (await session.execute(sa.select(sa.func.count()).where(
                ReportRevision.report_id == report.id))).scalar_one()
        summary = await self._summary(owner_id, report, job.topic)
        current = await self.revision(owner_id, report_id, None)
        return ReportDetail(**summary.model_dump(), revisions=int(count),
                            current_revision=current)

    async def revisions(self, owner_id: uuid.UUID, report_id: uuid.UUID,
                        ) -> list[RevisionSummary]:
        async with self.session_factory() as session:
            report, _ = await self._report(session, owner_id, report_id=report_id)
            revs = (await session.execute(
                sa.select(ReportRevision).where(ReportRevision.report_id == report.id)
                .order_by(ReportRevision.version))).scalars().all()
        out = []
        for rev in revs:
            review = rev.critic_review if isinstance(rev.critic_review, dict) else {}
            counts: dict[str, int] = {}
            for issue in review.get("issues") or ():
                sev = str(issue.get("severity", "unknown"))
                counts[sev] = counts.get(sev, 0) + 1
            out.append(RevisionSummary(version=rev.version, created_at=rev.created_at,
                                       critic_score=rev.critic_score,
                                       decision=review.get("decision"),
                                       final=review.get("final"), issue_counts=counts))
        return out

    async def revision(self, owner_id: uuid.UUID, report_id: uuid.UUID,
                       version: int | None) -> RevisionDetail:
        from proofloom.agents.critic import parse_content
        async with self.session_factory() as session:
            report, job = await self._report(session, owner_id, report_id=report_id)
            rev = await self._revision(session, report, version)
            claims = await self._claims(session, job.id, rev.id)
        try:
            draft, _ = parse_content(rev.content)
        except AgentError:
            raise NotFoundError("Revision content is not readable") from None
        return RevisionDetail(
            report_id=report.id, version=rev.version, created_at=rev.created_at,
            title=draft.title, summary=_sentences(draft.summary),
            sections=[SectionOut(heading=s.heading, paragraphs=_sentences(s.paragraphs))
                      for s in draft.sections],
            limitations=list(draft.limitations), open_questions=list(draft.open_questions),
            markdown=rev.markdown, claims=claims, critic_score=rev.critic_score)

    async def _claims(self, session: AsyncSession, job_id: uuid.UUID,
                      revision_id: uuid.UUID) -> list[ClaimOut]:
        rows = (await session.execute(
            sa.select(ResearchClaim.id, ResearchClaim.section, ResearchClaim.claim_text,
                      ResearchClaim.verification_status, ResearchClaim.confidence_score,
                      ClaimEvidence.evidence_id)
            .outerjoin(ClaimEvidence, sa.and_(ClaimEvidence.claim_id == ResearchClaim.id,
                                              ClaimEvidence.job_id == ResearchClaim.job_id))
            .where(ResearchClaim.job_id == job_id, ResearchClaim.revision_id == revision_id)
            .order_by(ResearchClaim.section, ResearchClaim.id, ClaimEvidence.evidence_id))).all()
        grouped: dict[uuid.UUID, dict[str, Any]] = {}
        for r in rows:
            entry = grouped.setdefault(r.id, {
                "id": r.id, "section": r.section, "text": r.claim_text,
                "verification_status": str(getattr(r.verification_status, "value",
                                                   r.verification_status)),
                "confidence": r.confidence_score, "evidence_ids": []})
            if r.evidence_id is not None:
                entry["evidence_ids"].append(r.evidence_id)
        return [ClaimOut(**v) for v in grouped.values()]

    async def citations(self, owner_id: uuid.UUID, report_id: uuid.UUID,
                        version: int | None) -> list[CitationOut]:
        """The revision's immutable citation snapshot plus the cited passages, loaded ONLY
        from evidence of the report's own job, and an integrity flag per citation."""
        from proofloom.agents.critic import parse_content
        async with self.session_factory() as session:
            report, job = await self._report(session, owner_id, report_id=report_id)
            rev = await self._revision(session, report, version)
            try:
                _, citations = parse_content(rev.content)
            except AgentError:
                raise NotFoundError("Revision content is not readable") from None
            ids = sorted({c.evidence_id for c in citations.values()}, key=str)
            rows = {r.id: r for r in (await session.execute(
                sa.select(Evidence.id, Evidence.task_id, Evidence.passage, Evidence.passage_hash)
                .where(Evidence.job_id == job.id, Evidence.id.in_(ids)))).all()} if ids else {}
        out = []
        for ref, snap in sorted(citations.items()):
            row = rows.get(snap.evidence_id)
            if row is None or row.task_id != snap.task_id:
                integrity, passage = "missing", None
            elif row.passage_hash != snap.passage_hash \
                    or passage_hash(row.passage) != snap.passage_hash:
                integrity, passage = "mismatch", None
            else:
                integrity, passage = "ok", row.passage
            out.append(CitationOut(
                ref=ref, evidence_id=snap.evidence_id, task_id=snap.task_id,
                source_id=snap.source_id, url=snap.url, title=snap.title, domain=snap.domain,
                publication_date=snap.publication_date, retrieved_at=snap.retrieved_at,
                provenance=snap.provenance.value, passage=passage,
                passage_hash=snap.passage_hash, integrity=integrity))
        return out

    async def review(self, owner_id: uuid.UUID, report_id: uuid.UUID,
                     version: int | None) -> ReviewResponse:
        async with self.session_factory() as session:
            report, _ = await self._report(session, owner_id, report_id=report_id)
            rev = await self._revision(session, report, version)
        review = rev.critic_review if isinstance(rev.critic_review, dict) else None
        if review is None:
            return ReviewResponse(version=rev.version, reviewed=False)
        return ReviewResponse(
            version=rev.version, reviewed=True, decision=review.get("decision"),
            reason=review.get("reason"), final=review.get("final"),
            critic_attempt=review.get("critic_attempt"), score=rev.critic_score,
            metrics=review.get("metrics"),
            issues=[IssueOut(**{k: i.get(k) for k in IssueOut.model_fields})
                    for i in review.get("issues") or ()],
            conflict_coverage=dict(review.get("conflict_coverage") or {}),
            coverage_status=review.get("coverage_status"),
            feedback=list(review.get("feedback") or ()),
            verdicts={k: str(v.get("verdict")) for k, v in
                      (review.get("verdicts") or {}).items() if isinstance(v, dict)})
