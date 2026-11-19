"""Approval state, reconciliation and durable withdrawal (reliability remediation D2/P7).

    state = await SqlApprovalStore(session_factory).state(owner_id, job_id)
    state = await SqlApprovalStore(session_factory).reconcile(owner_id, job_id)

``state`` (``approval_state``) — ONE read-only REPEATABLE READ transaction: the isolation
level is set on the connection and ``SET TRANSACTION READ ONLY`` is issued BEFORE the first
data-reading statement, so the job and its ownership, the report, the current revision, its
review, every job task and the cited evidence rows all come from the SAME snapshot. No locks.
The result (valid, reason, version) is exactly the truth at that snapshot: a mixture of states
that never existed together can never be reported as a valid approval.

``reconcile`` (``reconcile_approval``) — ONE short READ COMMITTED transaction, global lock order
(``database.repositories.binding``): job ``FOR NO KEY UPDATE`` (owner-scoped) → the job's
tasks ``FOR SHARE`` by id → cited evidence ``FOR KEY SHARE`` by id. Every fingerprint is computed
from the rows those LOCKING reads return. If the stored approval is no longer valid (I1), it is
withdrawn: ``approved_version = NULL``, ``status = draft`` (a guarded UPDATE that matches only
while ``approved_version = current_version = v``) plus exactly ONE ``report.approval_withdrawn``
event (key bound to the approving review's attempt; ``ON CONFLICT DO NOTHING``). It COMMITS
before returning and never raises because an approval is invalid, so a caller's later gate
error can never roll the withdrawal back. Repeated or concurrent calls serialize on the job
lock; the second finds nothing to withdraw (no second event).

``withdraw_if_invalid(session, job_id)`` is the same check + withdrawal inside a transaction
the caller already holds the job lock in (Critic start and finish, Planner finish).
Historical revisions and reviews are never modified here.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents import binding
from proofloom.agents.errors import AgentError
from proofloom.database.repositories.binding import BindingRepository
from proofloom.database.repositories.critic import CriticRepository
from proofloom.database.repositories.events import EventRepository
from proofloom.database.repositories.reports import ReportRepository
from proofloom.research.types import EventRow

READ_COMMITTED = "READ COMMITTED"
REPEATABLE_READ = "REPEATABLE READ"
APPROVAL_WITHDRAWN = "report.approval_withdrawn"
AGENT = "critic"


@dataclass(frozen=True, slots=True)
class ApprovalState:
    valid: bool
    reason: str | None
    version: int | None                 # the report's current version (None: no report)
    approved_version: int | None
    withdrawn: bool = False             # True when THIS call withdrew the approval


async def read_only_snapshot(session: AsyncSession) -> None:
    """REPEATABLE READ + READ ONLY, both set before the first data-reading statement."""
    await session.connection(execution_options={"isolation_level": REPEATABLE_READ})
    await session.execute(sa.text("SET TRANSACTION READ ONLY"))


async def evaluate(session: AsyncSession, job_id: uuid.UUID, *,
                   lock: bool) -> tuple[binding.Validity, Any, Any]:
    """(validity, report, review JSON) of the job's stored approval. With ``lock`` the tasks
    are read ``FOR SHARE`` and the cited evidence ``FOR KEY SHARE`` (the caller holds the job
    lock); without, the caller's snapshot is used as is."""
    report = await ReportRepository(session).report_for_job(job_id)
    if report is None or report.current_version < 1:
        return binding.Validity(False, binding.REPORT_MISSING, None), report, None
    revision = await CriticRepository(session).revision(job_id, report.current_version)
    repo = BindingRepository(session)
    inputs = await repo.job_inputs(job_id)
    tasks = await repo.tasks(job_id, lock=lock)
    content = revision.content if revision is not None else None
    ids = binding.snapshot_evidence_ids(content or {})
    if lock and ids:
        await ReportRepository(session).lock_cited_evidence(ids)
    rows = await repo.evidence(ids)
    review = revision.critic_review if revision is not None else None
    validity = binding.approval_valid(
        report=report, content=content, review=review,
        components=binding.current(inputs, tasks), evidence=rows, job_id=job_id)
    return validity, report, review


def _attempt(review: Any) -> int:
    try:
        return int(review.get("critic_attempt", 0)) if isinstance(review, dict) else 0
    except (TypeError, ValueError):
        return 0


async def withdraw(session: AsyncSession, job_id: uuid.UUID, report_id: uuid.UUID,
                   version: int, review: Any, reason: str) -> bool:
    """The guarded withdrawal + exactly one event (caller holds the job lock)."""
    if not await BindingRepository(session).withdraw(report_id, version):
        return False
    attempt = _attempt(review)
    key = f"{job_id}:report:{report_id}:v{version}:a{attempt}:approval_withdrawn"
    await EventRepository(session).append(job_id, [EventRow(
        APPROVAL_WITHDRAWN, key[:200],
        {"report_id": str(report_id), "version": version, "critic_attempt": attempt,
         "reason": reason}, AGENT)])
    return True


async def withdraw_if_invalid(session: AsyncSession, job_id: uuid.UUID) -> ApprovalState:
    """Inside a transaction that already holds the job lock: evaluate I1 from locking reads
    and withdraw an approval that is no longer valid."""
    validity, report, review = await evaluate(session, job_id, lock=True)
    if report is None:
        return ApprovalState(False, validity.reason, None, None)
    withdrawn = False
    if (report.approved_version is not None
            and report.approved_version == report.current_version and not validity.valid):
        withdrawn = await withdraw(session, job_id, report.id, report.current_version, review,
                                   validity.reason or binding.STALE_REVIEW)
    approved = None if withdrawn else report.approved_version
    return ApprovalState(validity.valid, validity.reason, report.current_version, approved,
                         withdrawn)


class SqlApprovalStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def state(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalState:
        """``approval_state``: one read-only REPEATABLE READ snapshot (see the module doc)."""
        async with self.session_factory() as session, session.begin():
            await read_only_snapshot(session)
            if await BindingRepository(session).job_inputs(job_id, owner_id) is None:
                raise AgentError("job_not_found")
            validity, report, _ = await evaluate(session, job_id, lock=False)
            return ApprovalState(validity.valid, validity.reason,
                                 report.current_version if report else None,
                                 report.approved_version if report else None)

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalState:
        """``reconcile_approval``: withdraw an invalid stored approval and COMMIT (see the
        module doc). Never raises for an invalid approval."""
        async with self.session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": READ_COMMITTED})
            if await BindingRepository(session).job_inputs(job_id, owner_id,
                                                           lock=True) is None:
                raise AgentError("job_not_found")
            return await withdraw_if_invalid(session, job_id)
