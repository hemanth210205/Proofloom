"""Evidence passages. Insert is ``ON CONFLICT (job_id, source_id, passage_hash) DO NOTHING``:
the same passage chosen by a second task of the same job is skipped and reported (D6); the
constraint itself is never relaxed."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import exists, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.database.models import ClaimEvidence, Evidence
from proofloom.research.types import EvidenceRow


class EvidenceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def cited_for_task(self, task_id: uuid.UUID) -> bool:
        """True when a report revision cites any evidence of this task (claim_evidence). Such
        evidence cannot be deleted (NO ACTION FK, migration 0003), so an in-place re-execution
        of the task is refused; re-research is a new task iteration (plan v6 §3)."""
        stmt = select(exists().where(ClaimEvidence.evidence_id == Evidence.id,
                                     Evidence.task_id == task_id))
        return bool((await self.session.execute(stmt)).scalar())

    async def insert_ignoring_duplicates(
        self, *, job_id: uuid.UUID, task_id: uuid.UUID,
        rows: Sequence[tuple[EvidenceRow, uuid.UUID]],
    ) -> set[tuple[uuid.UUID, str]]:
        """Insert ``(row, source_id)`` pairs; returns the ``(source_id, passage_hash)`` keys that
        were actually inserted."""
        if not rows:
            return set()
        values = [{"job_id": job_id, "task_id": task_id, "source_id": source_id,
                   "passage": r.passage, "passage_hash": r.passage_hash,
                   "relevance_score": r.relevance_score, "ranking_score": r.ranking_score,
                   "ranking_method": r.ranking_method[:32], "evidence_type": r.evidence_type,
                   "extraction_metadata": r.extraction_metadata} for r, source_id in rows]
        stmt = (insert(Evidence).values(values)
                .on_conflict_do_nothing(index_elements=[Evidence.job_id, Evidence.source_id,
                                                        Evidence.passage_hash])
                .returning(Evidence.source_id, Evidence.passage_hash))
        return {(s, h) for s, h in (await self.session.execute(stmt)).all()}
