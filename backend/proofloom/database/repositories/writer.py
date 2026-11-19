"""Read-only inputs of the Writer (plan v6 §3, §8). Used only by ``agents.writer``; the
Writer's WRITES are ``agents.sql_store.WriterDomain`` + ``ReportRepository`` (Stage 4.1).

* ``job_for_owner``: the job's topic and plan, scoped to its owner (D11).
* ``tasks_for_job``: every task of the job (all iterations), ordered by key then iteration;
  the Writer uses the LATEST iteration of each planned question.
* ``evidence_hashes``: ``(task_id, passage_hash)`` of cited evidence, restricted to the job.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import Evidence, ResearchJob, ResearchTask
from proofloom.database.models.enums import TaskStatus


def job_for_owner_stmt(owner_id: uuid.UUID, job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchJob.id, ResearchJob.topic, ResearchJob.plan,
                      ResearchJob.description)
            .where(ResearchJob.id == job_id, ResearchJob.owner_id == owner_id))


def tasks_for_job_stmt(job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchTask.id, ResearchTask.question_key, ResearchTask.question,
                      ResearchTask.iteration, ResearchTask.status, ResearchTask.result_summary)
            .where(ResearchTask.job_id == job_id)
            .order_by(ResearchTask.question_key, ResearchTask.iteration.desc()))


def evidence_hashes_stmt(job_id: uuid.UUID, evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    return (sa.select(Evidence.id, Evidence.task_id, Evidence.passage_hash)
            .where(Evidence.job_id == job_id, Evidence.id.in_(list(evidence_ids))))


@dataclass(frozen=True, slots=True)
class JobRow:
    id: uuid.UUID
    topic: str
    plan: dict[str, Any] | None
    description: str | None = None


@dataclass(frozen=True, slots=True)
class TaskRow:
    id: uuid.UUID
    question_key: str
    question: str
    iteration: int
    status: TaskStatus
    result_summary: dict[str, Any]


class WriterInputRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def job_for_owner(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> JobRow | None:
        row = (await self.session.execute(job_for_owner_stmt(owner_id, job_id))).first()
        return None if row is None else JobRow(row.id, row.topic, row.plan, row.description)

    async def tasks_for_job(self, job_id: uuid.UUID) -> list[TaskRow]:
        rows = (await self.session.execute(tasks_for_job_stmt(job_id))).all()
        return [TaskRow(r.id, r.question_key, r.question, r.iteration, TaskStatus(r.status),
                        dict(r.result_summary or {})) for r in rows]

    async def evidence_hashes(self, job_id: uuid.UUID, evidence_ids: Sequence[uuid.UUID],
                              ) -> dict[uuid.UUID, tuple[uuid.UUID, str]]:
        if not evidence_ids:
            return {}
        rows = (await self.session.execute(evidence_hashes_stmt(job_id, evidence_ids))).all()
        return {r.id: (r.task_id, r.passage_hash) for r in rows}
