"""Agent runs with execution leases (plan v6 §4). Used only by ``agents.sql_store``.

Lock modes:
* parent rows (``research_jobs`` / ``research_tasks``) are locked ``FOR NO KEY UPDATE``: it
  serialises agent starts/finishes per parent but does NOT conflict with the ``FOR KEY SHARE``
  locks other transactions' FK checks take on the same rows (no deadlock with Stage 5);
* the scope's runs are read ``FOR UPDATE`` inside ``start``.

Every lease comparison uses ``clock_timestamp()`` (sql_support), never a client clock.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from proofloom.agents.sql_support import (
    LEASE_FINISH_SQL,
    LEASE_LIVE_SQL,
    LEASE_RENEW_SQL,
    LEASE_TAKEOVER_SQL,
)
from proofloom.database.models import AgentRun, ResearchJob, ResearchTask
from proofloom.database.models.enums import AgentRunStatus


def lock_job_stmt(job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchJob.id).where(ResearchJob.id == job_id)
            .with_for_update(key_share=True))                 # FOR NO KEY UPDATE


def lock_task_stmt(task_id: uuid.UUID, job_id: uuid.UUID) -> Select[Any]:
    return (sa.select(ResearchTask.id)
            .where(ResearchTask.id == task_id, ResearchTask.job_id == job_id)
            .with_for_update(key_share=True))                 # FOR NO KEY UPDATE


def runs_for_scope_stmt(job_id: uuid.UUID, scope: str) -> Select[Any]:
    return (sa.select(AgentRun.id, AgentRun.execution_key, AgentRun.status, AgentRun.task_id)
            .where(AgentRun.job_id == job_id, AgentRun.node_name == scope,
                   AgentRun.execution_key.is_not(None))
            .with_for_update())                               # FOR UPDATE


def insert_run_stmt(*, job_id: uuid.UUID, task_id: uuid.UUID | None, agent: str, scope: str,
                    key: str, lease_token: uuid.UUID, lease_seconds: float,
                    input_summary: dict[str, Any], model_name: str | None) -> Any:
    expires = sa.func.clock_timestamp() + sa.func.make_interval(
        0, 0, 0, 0, 0, 0, sa.bindparam("lease_secs", lease_seconds, type_=sa.Float))
    return (sa.insert(AgentRun)
            .values(job_id=job_id, task_id=task_id, agent_name=agent[:64], node_name=scope,
                    execution_key=key, status=AgentRunStatus.RUNNING, model_name=model_name,
                    input_summary=input_summary, lease_token=lease_token,
                    lease_expires_at=expires, started_at=sa.func.clock_timestamp())
            .returning(AgentRun.id))


def record_finished_stmt(*, job_id: uuid.UUID, task_id: uuid.UUID | None, agent: str,
                         scope: str, key: str, status: AgentRunStatus,
                         input_summary: dict[str, Any], output_summary: dict[str, Any],
                         error: dict[str, Any] | None) -> Any:
    """An already-finished execution (the researcher's Stage 5 run, plan v6 §4): no lease,
    ``ON CONFLICT (job_id, execution_key) DO NOTHING``."""
    if status is AgentRunStatus.RUNNING:
        raise ValueError("a recorded execution must be finished")
    now = sa.func.clock_timestamp()
    return (pg_insert(AgentRun)
            .values(job_id=job_id, task_id=task_id, agent_name=agent[:64], node_name=scope,
                    execution_key=key, status=status, input_summary=input_summary,
                    output_summary=output_summary, error=error, started_at=now, ended_at=now)
            .on_conflict_do_nothing(index_elements=[AgentRun.job_id, AgentRun.execution_key])
            .returning(AgentRun.id))


@dataclass(frozen=True, slots=True)
class ScopeRun:
    id: uuid.UUID
    execution_key: str
    status: AgentRunStatus
    task_id: uuid.UUID | None


class AgentRunRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def lock_job(self, job_id: uuid.UUID) -> bool:
        return (await self.session.execute(lock_job_stmt(job_id))).first() is not None

    async def lock_task(self, task_id: uuid.UUID, job_id: uuid.UUID) -> bool:
        return (await self.session.execute(lock_task_stmt(task_id, job_id))).first() is not None

    async def runs_for_scope(self, job_id: uuid.UUID, scope: str) -> list[ScopeRun]:
        rows = (await self.session.execute(runs_for_scope_stmt(job_id, scope))).all()
        return [ScopeRun(r.id, r.execution_key, AgentRunStatus(r.status), r.task_id)
                for r in rows]

    async def insert(self, *, job_id: uuid.UUID, task_id: uuid.UUID | None, agent: str,
                     scope: str, key: str, lease_token: uuid.UUID, lease_seconds: float,
                     input_summary: dict[str, Any], model_name: str | None = None) -> uuid.UUID:
        stmt = insert_run_stmt(job_id=job_id, task_id=task_id, agent=agent, scope=scope,
                               key=key, lease_token=lease_token, lease_seconds=lease_seconds,
                               input_summary=input_summary, model_name=model_name)
        return (await self.session.execute(stmt)).scalar_one()

    async def record_finished(self, *, job_id: uuid.UUID, task_id: uuid.UUID | None,
                              agent: str, scope: str, key: str, status: AgentRunStatus,
                              input_summary: dict[str, Any], output_summary: dict[str, Any],
                              error: dict[str, Any] | None) -> bool:
        """True if inserted, False if the execution was already recorded."""
        stmt = record_finished_stmt(job_id=job_id, task_id=task_id, agent=agent, scope=scope,
                                    key=key, status=status, input_summary=input_summary,
                                    output_summary=output_summary, error=error)
        return (await self.session.execute(stmt)).first() is not None

    async def lease_live(self, run_id: uuid.UUID) -> tuple[bool, datetime | None]:
        row = (await self.session.execute(LEASE_LIVE_SQL, {"run_id": run_id})).first()
        if row is None:
            return False, None
        return bool(row.live), row.lease_expires_at

    async def takeover(self, run_id: uuid.UUID, *, new_token: uuid.UUID,
                       lease_seconds: float) -> int | None:
        """Takeover of an EXPIRED running attempt; returns the takeover number or None."""
        row = (await self.session.execute(LEASE_TAKEOVER_SQL, {
            "run_id": run_id, "new_token": new_token, "secs": lease_seconds})).first()
        return None if row is None else int(row.takeovers)

    async def renew(self, run_id: uuid.UUID, *, lease_token: uuid.UUID,
                    lease_seconds: float) -> bool:
        row = (await self.session.execute(LEASE_RENEW_SQL, {
            "run_id": run_id, "lease_token": lease_token, "secs": lease_seconds})).first()
        return row is not None

    async def finish(self, run_id: uuid.UUID, *, lease_token: uuid.UUID,
                     status: AgentRunStatus, duration_ms: int, retry_count: int,
                     token_usage: dict[str, Any] | None, output_summary: dict[str, Any],
                     error: dict[str, Any] | None) -> bool:
        """The guarded finish UPDATE (must be the FIRST write of the finish transaction)."""
        row = (await self.session.execute(LEASE_FINISH_SQL, {
            "run_id": run_id, "lease_token": lease_token, "status": status.value,
            "duration_ms": duration_ms, "retry_count": retry_count, "token_usage": token_usage,
            "output_summary": output_summary, "error": error})).first()
        return row is not None
