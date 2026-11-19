"""Plan approvals (plan v6 §8, migration 0001's ``approvals``). Used only by ``agents.driver``.

An approval is the human checkpoint on the research PLAN, between the Planner and
``materialize_plan``. ``uq_approvals_one_pending_per_job`` allows at most one pending row per
job. Every method runs inside the caller's transaction, after ``lock_job_for_owner`` has taken
the job row ``FOR NO KEY UPDATE`` (the global agent lock order), so concurrent requests and
decisions for one job are serialised.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.database.models import Approval, ResearchJob
from proofloom.database.models.enums import ApprovalStatus, JobStatus


def lock_job_for_owner_stmt(owner_id: uuid.UUID, job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchJob.id, ResearchJob.plan, ResearchJob.status)
            .where(ResearchJob.id == job_id, ResearchJob.owner_id == owner_id)
            .with_for_update(key_share=True))                 # FOR NO KEY UPDATE


def approvals_for_job_stmt(job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(Approval.id, Approval.status, Approval.plan_snapshot,
                      Approval.interrupt_id, Approval.decided_by, Approval.decided_at)
            .where(Approval.job_id == job_id)
            .order_by(Approval.created_at, Approval.id)
            .with_for_update())


@dataclass(frozen=True, slots=True)
class JobRow:
    id: uuid.UUID
    plan: dict[str, Any] | None
    status: JobStatus


@dataclass(frozen=True, slots=True)
class ApprovalRow:
    id: uuid.UUID
    status: ApprovalStatus
    plan_snapshot: dict[str, Any]
    interrupt_id: str | None
    decided_by: uuid.UUID | None
    decided_at: datetime | None


class ApprovalRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lock_job_for_owner(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> JobRow | None:
        row = (await self.session.execute(lock_job_for_owner_stmt(owner_id, job_id))).first()
        return None if row is None else JobRow(row.id, row.plan, JobStatus(row.status))

    async def for_job(self, job_id: uuid.UUID) -> list[ApprovalRow]:
        rows = (await self.session.execute(approvals_for_job_stmt(job_id))).all()
        return [ApprovalRow(r.id, ApprovalStatus(r.status), dict(r.plan_snapshot),
                            r.interrupt_id, r.decided_by, r.decided_at) for r in rows]

    async def insert_pending(self, job_id: uuid.UUID, *, plan_snapshot: dict[str, Any],
                             interrupt_id: str) -> uuid.UUID:
        stmt = (sa.insert(Approval)
                .values(job_id=job_id, status=ApprovalStatus.PENDING,
                        plan_snapshot=plan_snapshot, interrupt_id=interrupt_id)
                .returning(Approval.id))
        return (await self.session.execute(stmt)).scalar_one()

    async def set_status(self, approval_id: uuid.UUID, *, status: ApprovalStatus,
                         decided_by: uuid.UUID | None, feedback: str | None) -> None:
        values: dict[str, Any] = {"status": status, "decided_by": decided_by,
                                  "feedback": feedback}
        if status is not ApprovalStatus.PENDING:
            values["decided_at"] = sa.func.clock_timestamp()
        await self.session.execute(sa.update(Approval).where(Approval.id == approval_id)
                                   .values(**values))

    async def set_job_status(self, job_id: uuid.UUID, *, status: JobStatus,
                             error: dict[str, Any] | None = None) -> None:
        await self.session.execute(sa.update(ResearchJob).where(ResearchJob.id == job_id)
                                   .values(status=status, error=error))
