"""Durable workflow events (``research_events``). Appends are idempotent per
``(job_id, idempotency_key)``; ``seq`` orders them (the SSE id in Stage 6)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.database.models import ResearchEvent
from proofloom.research.types import EventRow


class EventRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def append(self, job_id: uuid.UUID, rows: Sequence[EventRow]) -> int:
        """Insert in the given order; existing keys are skipped. Returns the number inserted."""
        inserted = 0
        for row in rows:                    # one statement per row keeps seq in row order
            stmt = (insert(ResearchEvent)
                    .values(job_id=job_id, event_type=row.event_type[:64],
                            agent_name=row.agent_name, payload=row.payload,
                            idempotency_key=row.idempotency_key[:200])
                    .on_conflict_do_nothing(index_elements=[ResearchEvent.job_id,
                                                            ResearchEvent.idempotency_key])
                    .returning(ResearchEvent.seq))
            if (await self.session.execute(stmt)).scalar_one_or_none() is not None:
                inserted += 1
        return inserted

    async def list_after(self, job_id: uuid.UUID, after_seq: int = 0, *,
                         limit: int = 500) -> list[ResearchEvent]:
        stmt = (select(ResearchEvent)
                .where(ResearchEvent.job_id == job_id, ResearchEvent.seq > after_seq)
                .order_by(ResearchEvent.seq).limit(limit))
        return list((await self.session.execute(stmt)).scalars())
