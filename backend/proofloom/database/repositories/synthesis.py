"""Task evidence for the Synthesizer and its stored synthesis (plan v6 §3, §8). Used only by
``agents.synthesizer``.

* ``evidence_for_task``: the task's OWN evidence rows (job AND task match, the 0003 composite
  ownership), joined to their source's domain, in a deterministic order:
  ``relevance_score DESC NULLS LAST, ranking_score DESC NULLS LAST, id``.
* The synthesis lives in ``research_tasks.result_summary["synthesis"]``. It is written inside
  the agent store's finish transaction, which holds the task row ``FOR NO KEY UPDATE``; Stage 5
  updates of the same row (begin/finish) conflict with that lock, so the read-modify-write of
  ``result_summary`` cannot lose a concurrent Stage 5 write. A Stage 5 re-execution replaces
  ``result_summary`` wholesale, which removes a stale synthesis.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import Evidence, ResearchTask, Source
from proofloom.database.models.enums import TaskStatus


def evidence_for_task_stmt(job_id: uuid.UUID, task_id: uuid.UUID) -> Select[Any]:
    return (sa.select(Evidence.id, Evidence.passage, Evidence.passage_hash,
                      Evidence.relevance_score, Evidence.ranking_score, Source.domain)
            .join(Source, Source.id == Evidence.source_id)
            .where(Evidence.job_id == job_id, Evidence.task_id == task_id)
            .order_by(Evidence.relevance_score.desc().nulls_last(),
                      Evidence.ranking_score.desc().nulls_last(), Evidence.id))


def task_state_stmt(job_id: uuid.UUID, task_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchTask.status, ResearchTask.result_summary)
            .where(ResearchTask.id == task_id, ResearchTask.job_id == job_id))


def owned_evidence_stmt(job_id: uuid.UUID, task_id: uuid.UUID,
                        evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    return (sa.select(Evidence.id)
            .where(Evidence.job_id == job_id, Evidence.task_id == task_id,
                   Evidence.id.in_(list(evidence_ids))))


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    id: uuid.UUID
    passage: str
    passage_hash: str
    relevance_score: float | None
    ranking_score: float | None
    domain: str


@dataclass(frozen=True, slots=True)
class TaskState:
    status: TaskStatus
    result_summary: dict[str, Any]

    @property
    def execution(self) -> int:
        try:
            return int(self.result_summary.get("execution", 0))
        except (TypeError, ValueError):
            return 0

    @property
    def finished(self) -> bool:
        return (self.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
                and self.result_summary.get("state") == "finished")


class SynthesisRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def evidence_for_task(self, job_id: uuid.UUID,
                                task_id: uuid.UUID) -> list[EvidenceItem]:
        rows = (await self.session.execute(evidence_for_task_stmt(job_id, task_id))).all()
        return [EvidenceItem(r.id, r.passage, r.passage_hash, r.relevance_score,
                             r.ranking_score, r.domain) for r in rows]

    async def task_state(self, job_id: uuid.UUID, task_id: uuid.UUID) -> TaskState | None:
        row = (await self.session.execute(task_state_stmt(job_id, task_id))).first()
        if row is None:
            return None
        return TaskState(TaskStatus(row.status), dict(row.result_summary or {}))

    async def owned_evidence(self, job_id: uuid.UUID, task_id: uuid.UUID,
                             evidence_ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        if not evidence_ids:
            return set()
        stmt = owned_evidence_stmt(job_id, task_id, evidence_ids)
        return {r.id for r in (await self.session.execute(stmt)).all()}

    async def set_synthesis(self, task_id: uuid.UUID, summary: dict[str, Any],
                            synthesis: dict[str, Any]) -> None:
        """``summary`` = the result_summary read under the task lock in this transaction."""
        await self.session.execute(sa.update(ResearchTask).where(ResearchTask.id == task_id)
                                   .values(result_summary={**summary, "synthesis": synthesis}))
