"""The persistence boundary of the acquisition pipeline.

Every method is ONE short transaction; the pipeline never holds a transaction across network
I/O (D8). Implementations: ``SqlAcquisitionStore`` (PostgreSQL, this module) and the in-memory
``FakeStore`` used by unit tests, which enforces the same constraints.

Execution semantics (see pipeline.py) are implemented by ``begin_execution``:

* PENDING                    → new execution ``n = last + 1`` (1 for a fresh task).
* RUNNING (interrupted)      → RESUME execution ``n``: stored candidates are reused, no new search
                               if the candidates were already recorded.
* RUNNING and ``rerun=True`` → abandon ``n``, start ``n + 1``.
* COMPLETED / FAILED         → return the stored report (no work) unless ``rerun=True`` → ``n + 1``.
* SKIPPED                    → refused.

Starting a new execution deletes the task's previous ``task_sources`` (and, by cascade, its
evidence); its events stay as history. ``record_candidates`` and ``finish_execution`` only apply
while the task is still RUNNING with the same execution number (``ExecutionSupersededError``
otherwise), so a stale runner can never overwrite a newer execution.

A new execution is REFUSED with ``TaskNotRunnableError("evidence_cited")`` when a report
revision cites any of the task's evidence: cited evidence can never be deleted (migration 0003,
NO ACTION FK), and re-research is a new task iteration instead (plan v6 §3). Resume is
unaffected.

``finish_execution`` upserts sources ONE ROW PER STATEMENT, sequentially, in ascending
``url_hash`` order: the global source lock order shared with the Writer (plan v6 §3.2). Bulk
multi-row source upserts are prohibited (PostgreSQL documents no row-lock order for them).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, Protocol

from proofloom.database.models.enums import TaskStatus
from proofloom.research.types import (
    CandidateRow,
    EventRow,
    EvidenceRow,
    FinishResult,
    OutcomeRow,
    SourceRow,
    StoredSource,
    TaskContext,
    TaskReport,
)


class StoreError(Exception):
    """Base class; messages are fixed codes."""


class TaskNotFoundError(StoreError):
    """No such task, or it belongs to another user's job (indistinguishable on purpose)."""


class TaskNotRunnableError(StoreError):
    """The task cannot be executed in its current status (``task_skipped``) or its evidence is
    cited by a report (``evidence_cited``)."""


class ExecutionSupersededError(StoreError):
    """The task is no longer RUNNING with this execution number."""


class EvidenceLinkError(StoreError):
    """Evidence for a task_sources row that is not FETCHED/CACHED (residual rule)."""


EventsFor = Callable[[TaskContext], Sequence[EventRow]]
EventsAfter = Callable[[FinishResult], Sequence[EventRow]]
SummaryAfter = Callable[[FinishResult], dict[str, Any]]


class AcquisitionStore(Protocol):
    async def begin_execution(self, owner_id: uuid.UUID, task_id: uuid.UUID, *, rerun: bool,
                              now: datetime, events_for: EventsFor) -> TaskContext | TaskReport:
        ...

    async def record_candidates(self, ctx: TaskContext, rows: Sequence[CandidateRow],
                                events: Sequence[EventRow]) -> None: ...

    async def fresh_sources(self, url_hashes: Sequence[str], *,
                            not_before: datetime) -> dict[str, StoredSource]: ...

    async def finish_execution(self, ctx: TaskContext, *, now: datetime, status: TaskStatus,
                               error: dict[str, Any] | None, sources: Sequence[SourceRow],
                               outcomes: Sequence[OutcomeRow], evidence: Sequence[EvidenceRow],
                               summary_after: SummaryAfter,
                               events_after: EventsAfter) -> FinishResult: ...
