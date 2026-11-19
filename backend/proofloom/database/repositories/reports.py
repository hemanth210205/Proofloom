"""Reports, revisions, claims and citations: the database side of the Writer finish
transaction (plan v6 §3.2). Used only by ``agents.sql_store.WriterDomain`` inside ONE
REPEATABLE READ transaction, in this fixed order:

1. job row ``FOR NO KEY UPDATE`` (``AgentRunRepository.lock_job``; takes the snapshot)
2. the guarded lease UPDATE (``AgentRunRepository.finish``)
3. ``lock_cited_evidence``: cited evidence ``ORDER BY id FOR KEY SHARE`` → ``(id, source_id)``
4. ``lock_sources``: those rows' sources ``ORDER BY url_hash COLLATE "C" FOR SHARE``
5. ``citation_rows``: the exact ``citations.PROVENANCE_SQL``
6./7. checks, then ``insert_report`` / ``insert_revision`` / ``insert_claim`` /
   ``insert_claim_evidence`` / ``set_current_version``.

PostgreSQL's LockRows runs above the Sort, so rows are locked in the ORDER BY order. The
source order matches Stage 5's url_hash-ordered single-row upserts (no lock cycles).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.agents.citations import PROVENANCE_SQL
from proofloom.database.models import (
    ClaimEvidence,
    Evidence,
    Report,
    ReportRevision,
    ResearchClaim,
    Source,
)
from proofloom.database.models.enums import ClaimEvidenceRelation, ReportStatus

CITATION_ROWS_SQL = sa.text(PROVENANCE_SQL).bindparams(
    sa.bindparam("cited", type_=ARRAY(sa.Uuid)))


def lock_cited_evidence_stmt(evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    return (sa.select(Evidence.id, Evidence.source_id)
            .where(Evidence.id.in_(list(evidence_ids)))
            .order_by(Evidence.id)
            .with_for_update(read=True, key_share=True))      # FOR KEY SHARE


def lock_sources_stmt(source_ids: Sequence[uuid.UUID]) -> Select[Any]:
    return (sa.select(Source.id)
            .where(Source.id.in_(list(source_ids)))
            .order_by(Source.url_hash.collate("C"))
            .with_for_update(read=True))                      # FOR SHARE


@dataclass(frozen=True, slots=True)
class ReportState:
    id: uuid.UUID
    current_version: int
    approved_version: int | None
    status: ReportStatus


class ReportRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------ §3.2 steps 3-5

    async def lock_cited_evidence(self, evidence_ids: Sequence[uuid.UUID],
                                  ) -> list[tuple[uuid.UUID, uuid.UUID]]:
        if not evidence_ids:
            return []
        rows = (await self.session.execute(lock_cited_evidence_stmt(evidence_ids))).all()
        return [(r.id, r.source_id) for r in rows]

    async def lock_sources(self, source_ids: Sequence[uuid.UUID]) -> list[uuid.UUID]:
        if not source_ids:
            return []
        return list((await self.session.execute(lock_sources_stmt(source_ids))).scalars())

    async def citation_rows(self, evidence_ids: Sequence[uuid.UUID]) -> list[dict[str, Any]]:
        if not evidence_ids:
            return []
        result = await self.session.execute(CITATION_ROWS_SQL, {"cited": list(evidence_ids)})
        return [dict(r) for r in result.mappings()]

    # ------------------------------------------------------------ reads

    async def report_for_job(self, job_id: uuid.UUID) -> ReportState | None:
        stmt = sa.select(Report.id, Report.current_version, Report.approved_version,
                         Report.status).where(Report.job_id == job_id)
        row = (await self.session.execute(stmt)).first()
        if row is None:
            return None
        return ReportState(row.id, row.current_version, row.approved_version,
                           ReportStatus(row.status))

    async def revision_ref(self, job_id: uuid.UUID, version: int,
                           ) -> tuple[uuid.UUID, uuid.UUID] | None:
        """(report_id, revision_id) of version ``version`` of the job's report."""
        stmt = (sa.select(Report.id, ReportRevision.id.label("revision_id"))
                .join(ReportRevision, ReportRevision.report_id == Report.id)
                .where(Report.job_id == job_id, ReportRevision.version == version))
        row = (await self.session.execute(stmt)).first()
        return None if row is None else (row.id, row.revision_id)

    # ------------------------------------------------------------ writes (step 7)

    async def insert_report(self, *, job_id: uuid.UUID, title: str) -> uuid.UUID:
        stmt = (sa.insert(Report).values(job_id=job_id, title=title, current_version=0,
                                         status=ReportStatus.DRAFT)
                .returning(Report.id))
        return (await self.session.execute(stmt)).scalar_one()

    async def insert_revision(self, *, report_id: uuid.UUID, version: int,
                              content: Mapping[str, Any], markdown: str) -> uuid.UUID:
        stmt = (sa.insert(ReportRevision)
                .values(report_id=report_id, version=version, content=dict(content),
                        markdown=markdown)
                .returning(ReportRevision.id))
        return (await self.session.execute(stmt)).scalar_one()

    async def insert_claim(self, *, job_id: uuid.UUID, report_id: uuid.UUID,
                           revision_id: uuid.UUID, section: str, claim_text: str) -> uuid.UUID:
        stmt = (sa.insert(ResearchClaim)
                .values(job_id=job_id, report_id=report_id, revision_id=revision_id,
                        section=section[:64], claim_text=claim_text)
                .returning(ResearchClaim.id))
        return (await self.session.execute(stmt)).scalar_one()

    async def insert_claim_evidence(self, *, job_id: uuid.UUID, claim_id: uuid.UUID,
                                    evidence_ids: Sequence[uuid.UUID]) -> None:
        if not evidence_ids:
            return
        values = [{"claim_id": claim_id, "evidence_id": e, "job_id": job_id,
                   "relationship_type": ClaimEvidenceRelation.SUPPORTS} for e in evidence_ids]
        await self.session.execute(sa.insert(ClaimEvidence).values(values))

    async def set_current_version(self, report_id: uuid.UUID, version: int) -> None:
        """A new revision makes the report a draft again; ``approved_version`` is kept."""
        stmt = (sa.update(Report).where(Report.id == report_id)
                .values(current_version=version, status=ReportStatus.DRAFT,
                        updated_at=sa.func.now()))
        await self.session.execute(stmt)
