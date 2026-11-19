"""Reads and the one guarded write behind approval binding (``agents.binding``,
``agents.approval``). Every caller runs these INSIDE a transaction it opened with an explicit
isolation level; this module never opens one.

Global lock order (every agent transaction that touches these rows):

    1. the job row            ``FOR NO KEY UPDATE``  (``lock_job`` / the agent store parent lock)
    2. the job's tasks         ``FOR SHARE`` ordered by id        (``tasks(lock=True)``)
    3. cited evidence          ``FOR KEY SHARE`` ordered by id    (``ReportRepository``)
    4. their sources           ``FOR SHARE`` ordered by url_hash  (Writer only)
    5. report / revision / claim writes, events

Report, revision and review rows are only ever written by transactions that hold (1): the
Writer finish, the Critic start and finish, ``reconcile_approval`` and the Planner finish. Task
rows are written WITHOUT the job lock (Synthesizer finish: task ``FOR NO KEY UPDATE``; Stage
5: task ``FOR UPDATE``), so a binding check takes (2), which conflicts with both. Nothing takes
a task lock and then the job lock, so (1) → (2) cannot deadlock with them.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import Evidence, Report, ResearchJob, ResearchTask
from proofloom.database.models.enums import ReportStatus
from proofloom.database.repositories.critic import EvidenceRow


@dataclass(frozen=True, slots=True)
class JobInputs:
    id: uuid.UUID
    owner_id: uuid.UUID | None
    topic: str
    description: str | None
    plan: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class TaskInput:
    id: uuid.UUID
    question_key: str
    question: str
    iteration: int
    status: str
    result_summary: Mapping[str, Any]


def job_inputs_stmt(job_id: uuid.UUID, owner_id: uuid.UUID | None = None, *,
                    lock: bool = False) -> Select[Any]:
    stmt = sa.select(ResearchJob.id, ResearchJob.owner_id, ResearchJob.topic,
                     ResearchJob.description, ResearchJob.plan).where(ResearchJob.id == job_id)
    if owner_id is not None:
        stmt = stmt.where(ResearchJob.owner_id == owner_id)
    if lock:
        stmt = stmt.with_for_update(key_share=True)            # FOR NO KEY UPDATE
    return stmt


def job_tasks_stmt(job_id: uuid.UUID, *, lock: bool) -> Select[Any]:
    stmt = (sa.select(ResearchTask.id, ResearchTask.question_key, ResearchTask.question,
                      ResearchTask.iteration, ResearchTask.status, ResearchTask.result_summary)
            .where(ResearchTask.job_id == job_id)
            .order_by(ResearchTask.id))
    if lock:
        stmt = stmt.with_for_update(read=True)                  # FOR SHARE, ordered by id
    return stmt


def evidence_rows_stmt(evidence_ids: Sequence[uuid.UUID]) -> Select[Any]:
    """By id only, so another job's row is SEEN (and rejected by ownership), never hidden."""
    return (sa.select(Evidence.id, Evidence.job_id, Evidence.task_id, Evidence.source_id,
                      Evidence.passage, Evidence.passage_hash)
            .where(Evidence.id.in_(list(evidence_ids))))


def withdraw_stmt(report_id: uuid.UUID, version: int) -> Any:
    """Clear an approval of ``version`` ONLY while it is still the current, approved version
    (guarded: idempotent; a concurrent change makes it a no-op)."""
    return (sa.update(Report)
            .where(Report.id == report_id, Report.approved_version == version,
                   Report.current_version == version)
            .values(approved_version=None, status=ReportStatus.DRAFT, updated_at=sa.func.now())
            .returning(Report.id))


class BindingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def job_inputs(self, job_id: uuid.UUID, owner_id: uuid.UUID | None = None, *,
                         lock: bool = False) -> JobInputs | None:
        row = (await self.session.execute(job_inputs_stmt(job_id, owner_id, lock=lock))).first()
        if row is None:
            return None
        return JobInputs(row.id, row.owner_id, row.topic, row.description,
                         dict(row.plan) if row.plan is not None else None)

    async def tasks(self, job_id: uuid.UUID, *, lock: bool) -> list[TaskInput]:
        rows = (await self.session.execute(job_tasks_stmt(job_id, lock=lock))).all()
        return [TaskInput(r.id, r.question_key, r.question, int(r.iteration),
                          str(getattr(r.status, "value", r.status)),
                          dict(r.result_summary or {})) for r in rows]

    async def evidence(self, evidence_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, EvidenceRow]:
        if not evidence_ids:
            return {}
        rows = (await self.session.execute(evidence_rows_stmt(evidence_ids))).all()
        return {r.id: EvidenceRow(r.id, r.job_id, r.task_id, r.passage, r.passage_hash,
                                  r.source_id) for r in rows}

    async def withdraw(self, report_id: uuid.UUID, version: int) -> bool:
        return (await self.session.execute(withdraw_stmt(report_id, version))).first() \
            is not None
