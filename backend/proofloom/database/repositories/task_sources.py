"""Per-task candidate links (``task_sources``)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.database.models import TaskSource
from proofloom.research.types import CandidateRow, OutcomeRow


class TaskSourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def delete_for_task(self, task_id: uuid.UUID) -> None:
        """New execution: previous links go; their evidence cascades (FK ON DELETE CASCADE)."""
        await self.session.execute(delete(TaskSource).where(TaskSource.task_id == task_id))

    async def insert_candidates(self, *, job_id: uuid.UUID, task_id: uuid.UUID,
                                rows: Sequence[CandidateRow]) -> None:
        if not rows:
            return
        values = [{"job_id": job_id, "task_id": task_id, "url": r.url, "url_hash": r.url_hash,
                   "provider": r.provider[:32] if r.provider else None,
                   "search_query": r.search_query, "search_rank": r.rank, "status": r.status,
                   "reason": r.reason[:64] if r.reason else None} for r in rows]
        stmt = insert(TaskSource).values(values).on_conflict_do_nothing(
            index_elements=[TaskSource.task_id, TaskSource.url_hash])
        await self.session.execute(stmt)

    async def list_for_task(self, task_id: uuid.UUID) -> list[TaskSource]:
        stmt = (select(TaskSource).where(TaskSource.task_id == task_id)
                .order_by(TaskSource.search_rank.asc().nulls_last(), TaskSource.url_hash))
        return list((await self.session.execute(stmt)).scalars())

    async def apply_outcome(self, task_id: uuid.UUID, outcome: OutcomeRow,
                            source_id: uuid.UUID | None) -> None:
        stmt = (update(TaskSource)
                .where(TaskSource.task_id == task_id, TaskSource.url_hash == outcome.url_hash)
                .values(status=outcome.status, reason=outcome.reason[:64] if outcome.reason
                        else None, relevance_raw=outcome.relevance_raw, source_id=source_id)
                .execution_options(synchronize_session=False))
        result = await self.session.execute(stmt)
        if result.rowcount != 1:
            raise LookupError("outcome_for_unknown_candidate")

    async def set_evidence_counts(self, task_id: uuid.UUID, counts: dict[str, int]) -> None:
        await self.session.execute(
            update(TaskSource).where(TaskSource.task_id == task_id).values(evidence_count=0)
            .execution_options(synchronize_session=False))
        for url_hash, count in counts.items():
            await self.session.execute(
                update(TaskSource)
                .where(TaskSource.task_id == task_id, TaskSource.url_hash == url_hash)
                .values(evidence_count=count).execution_options(synchronize_session=False))
