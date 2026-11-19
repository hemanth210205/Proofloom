"""Global sources. Never listed: read only by ``url_hash`` from inside the pipeline (D11).

Lock-order rule (plan v6 §3.2): any code that locks or writes SEVERAL source rows in one
transaction must do so in ascending ``url_hash`` order (``COLLATE "C"`` = Python ``str`` order
on lower-case hex). ``upsert`` is deliberately single-row; callers loop over rows sorted by
``url_hash``. Never add a multi-row ``INSERT ... ON CONFLICT`` for sources: PostgreSQL documents
no row-lock order for it. ``purge_text`` takes only its own row locks and holds no others first.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from proofloom.database.models import Source
from proofloom.research.types import SourceRow, StoredSource


class SourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def fresh(self, url_hashes: Sequence[str], *,
                    not_before: datetime) -> dict[str, StoredSource]:
        if not url_hashes:
            return {}
        stmt = select(Source).where(Source.url_hash.in_(list(url_hashes)),
                                    Source.retrieved_at >= not_before,
                                    Source.content_text.is_not(None))
        out: dict[str, StoredSource] = {}
        for s in (await self.session.execute(stmt)).scalars():
            out[s.url_hash] = StoredSource(s.id, s.url_hash, s.retrieved_at, s.content_text,
                                           s.content_hash, s.title, s.publication_date,
                                           dict(s.fetch_metadata or {}))
        return out

    async def upsert(self, row: SourceRow) -> uuid.UUID:
        """Latest fetch wins on the global row (D2); the id is stable."""
        values = dataclasses.asdict(row)
        stmt = insert(Source).values(**values)
        updates = {k: stmt.excluded[k] for k in values if k != "url_hash"}
        updates["updated_at"] = func.now()
        stmt = stmt.on_conflict_do_update(index_elements=[Source.url_hash],
                                          set_=updates).returning(Source.id)
        return (await self.session.execute(stmt)).scalar_one()

    async def ids_for(self, url_hashes: Sequence[str]) -> dict[str, uuid.UUID]:
        if not url_hashes:
            return {}
        stmt = select(Source.url_hash, Source.id).where(Source.url_hash.in_(list(url_hashes)))
        return {h: i for h, i in (await self.session.execute(stmt)).all()}

    async def purge_text(self, *, older_than: datetime, dry_run: bool) -> int:
        """Retention (D12): NULL the text and drop the block layout of sources retrieved before
        ``older_than``. Evidence passages are copies and stay untouched."""
        where = (Source.retrieved_at < older_than, Source.content_text.is_not(None))
        if dry_run:
            stmt = select(func.count()).select_from(Source).where(*where)
            return int((await self.session.execute(stmt)).scalar_one())
        stmt = (update(Source).where(*where)
                .values(content_text=None,
                        fetch_metadata=Source.fetch_metadata.op("-")("block_layout"),
                        updated_at=func.now())
                .execution_options(synchronize_session=False))
        result = await self.session.execute(stmt)
        return int(result.rowcount or 0)
