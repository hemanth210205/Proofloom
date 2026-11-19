"""Job plans and their materialized tasks (plan v6 §8). Used only by ``agents.planner``.

Lock order (the global agent order, plan v6 §4):
1. the job row ``FOR NO KEY UPDATE`` (does not conflict with other transactions' FK
   ``FOR KEY SHARE`` checks on the job);
2. the job's tasks ``FOR UPDATE``, ordered by ``(question_key, iteration)``. This conflicts with
   Stage 5's task lock and with its ``task_sources`` FK checks, so the "every task pending, no
   links" decision cannot race a research execution that is starting;
3. only then their link counts, in a SEPARATE statement (see ``tasks_for_job``).

Plans/tasks are agent-internal: these reads are by job id, after the caller has authorised the
job (the dev driver / API own the owner check).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import ResearchJob, ResearchTask, TaskSource
from proofloom.database.models.enums import TaskStatus


def lock_job_plan_stmt(job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchJob.id, ResearchJob.plan).where(ResearchJob.id == job_id)
            .with_for_update(key_share=True))                 # FOR NO KEY UPDATE


def lock_tasks_stmt(job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchTask.id, ResearchTask.question_key, ResearchTask.question,
                      ResearchTask.iteration, ResearchTask.status)
            .where(ResearchTask.job_id == job_id)
            .order_by(ResearchTask.question_key, ResearchTask.iteration)
            .with_for_update(of=ResearchTask))                # FOR UPDATE OF research_tasks


def link_counts_stmt(task_ids: Sequence[uuid.UUID]) -> Select[Any]:
    return (sa.select(TaskSource.task_id, sa.func.count().label("links"))
            .where(TaskSource.task_id.in_(list(task_ids)))
            .group_by(TaskSource.task_id))


@dataclass(frozen=True, slots=True)
class PlanTask:
    id: uuid.UUID
    question_key: str
    question: str
    iteration: int
    status: TaskStatus
    links: int

    @property
    def untouched(self) -> bool:
        return self.status is TaskStatus.PENDING and self.links == 0


class PlanRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lock_job(self, job_id: uuid.UUID) -> tuple[bool, dict[str, Any] | None]:
        """(found, plan) with the job row locked FOR NO KEY UPDATE."""
        row = (await self.session.execute(lock_job_plan_stmt(job_id))).first()
        return (False, None) if row is None else (True, row.plan)

    async def get_plan(self, job_id: uuid.UUID) -> dict[str, Any] | None:
        stmt = sa.select(ResearchJob.plan).where(ResearchJob.id == job_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def set_plan_attempts(self, job_id: uuid.UUID, attempt: int) -> None:
        await self.session.execute(sa.update(ResearchJob).where(ResearchJob.id == job_id)
                                   .values(plan_attempts=attempt))

    async def set_plan(self, job_id: uuid.UUID, plan: dict[str, Any]) -> None:
        await self.session.execute(sa.update(ResearchJob).where(ResearchJob.id == job_id)
                                   .values(plan=plan))

    async def tasks_for_job(self, job_id: uuid.UUID) -> list[PlanTask]:
        """The job's tasks, row-locked, with their CURRENT link counts.

        Two statements on purpose. Under READ COMMITTED a ``FOR UPDATE`` that waits for a
        concurrent transaction re-fetches only the locked row's newest version (so ``status``
        is current); a link-count subquery in the same statement would still use the
        statement's OLD snapshot and miss links committed while we waited (plan v6 §3.1). The
        count therefore runs AFTER the locks are held, with a new statement snapshot; no new
        link can be inserted until we commit (its FK check needs ``FOR KEY SHARE`` on the
        task row, which conflicts with our ``FOR UPDATE``)."""
        rows = (await self.session.execute(lock_tasks_stmt(job_id))).all()
        if not rows:
            return []
        counts = {r.task_id: int(r.links) for r in
                  (await self.session.execute(link_counts_stmt([r.id for r in rows]))).all()}
        return [PlanTask(r.id, r.question_key, r.question, r.iteration, TaskStatus(r.status),
                         counts.get(r.id, 0)) for r in rows]

    async def delete_tasks(self, task_ids: Sequence[uuid.UUID]) -> None:
        if task_ids:
            await self.session.execute(sa.delete(ResearchTask)
                                       .where(ResearchTask.id.in_(list(task_ids))))

    async def insert_tasks(self, job_id: uuid.UUID,
                           rows: Sequence[tuple[str, str]]) -> dict[str, uuid.UUID]:
        """``rows`` = (question_key, question) at iteration 0, status pending. Returns
        question_key → task id."""
        if not rows:
            return {}
        stmt = (sa.insert(ResearchTask)
                .values([{"job_id": job_id, "question_key": key, "question": question}
                         for key, question in rows])
                .returning(ResearchTask.question_key, ResearchTask.id))
        return {r.question_key: r.id for r in (await self.session.execute(stmt)).all()}
