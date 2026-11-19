"""Plain data passed between the acquisition pipeline and its store (no ORM objects)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from proofloom.database.models.enums import EvidenceType, SourceType, TaskSourceStatus, TaskStatus


@dataclass(frozen=True, slots=True)
class CandidateRow:
    """One ``task_sources`` row as written after search (status CANDIDATE or REJECTED)."""

    rank: int | None                  # = task_sources.search_rank (1..n merged order; None for
                                      #   hits the search layer rejected)
    url: str                          # request form; what SafeFetcher receives
    url_hash: str
    provider: str | None
    search_query: str | None
    status: TaskSourceStatus = TaskSourceStatus.CANDIDATE
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class StoredSource:
    """The cache-relevant part of a ``sources`` row."""

    id: uuid.UUID
    url_hash: str
    retrieved_at: datetime
    content_text: str | None
    content_hash: str | None
    title: str | None
    publication_date: date | None
    fetch_metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SourceRow:
    """Values for upserting one fetched ``sources`` row (keyed by ``url_hash``)."""

    url: str
    normalized_url: str
    url_hash: str
    title: str | None
    domain: str
    publication_date: date | None
    retrieved_at: datetime
    content_hash: str
    source_type: SourceType
    source_quality_metadata: dict[str, Any]
    content_text: str
    fetch_metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OutcomeRow:
    """Final status of one candidate (``task_sources`` keyed by ``url_hash``)."""

    url_hash: str
    status: TaskSourceStatus
    reason: str | None = None
    relevance_raw: float | None = None
    # url_hash of the sources row to link (fetched/cached/duplicate/source_limit), else None
    source_url_hash: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceRow:
    task_source_url_hash: str        # the FETCHED/CACHED task_sources row it quotes
    passage: str
    passage_hash: str
    relevance_score: float
    ranking_score: float
    ranking_method: str
    extraction_metadata: dict[str, Any]
    evidence_type: EvidenceType = EvidenceType.FACT


@dataclass(frozen=True, slots=True)
class EventRow:
    event_type: str
    idempotency_key: str
    payload: dict[str, Any] = field(default_factory=dict)
    agent_name: str | None = "acquisition"


@dataclass(frozen=True, slots=True)
class TaskContext:
    """One logical execution of one task (see pipeline.py, "Executions")."""

    owner_id: uuid.UUID
    job_id: uuid.UUID
    task_id: uuid.UUID
    question: str
    iteration: int
    execution: int
    resumed: bool                     # True: retrying an interrupted execution
    searched: bool                    # candidates of this execution are already stored
    candidates: tuple[CandidateRow, ...] = ()


@dataclass(frozen=True, slots=True)
class FinishResult:
    inserted_evidence: dict[str, int]          # task_source url_hash -> rows inserted
    shared_passages: tuple[str, ...]           # passage hashes skipped (already in this job)


@dataclass(frozen=True, slots=True)
class TaskReport:
    task_id: uuid.UUID
    execution: int
    status: TaskStatus
    reason: str | None
    partial: bool
    counts: dict[str, int]                     # per TaskSourceStatus value (+ "source_limit")
    evidence_inserted: int
    shared_passages: int
    already_finished: bool = False             # no work done: the stored outcome was returned

    def as_summary(self) -> dict[str, Any]:
        return {"execution": self.execution, "state": "finished", "status": self.status.value,
                "reason": self.reason, "partial": self.partial, "counts": dict(self.counts),
                "evidence_inserted": self.evidence_inserted,
                "shared_passages": self.shared_passages}

    @classmethod
    def from_summary(cls, task_id: uuid.UUID, status: TaskStatus,
                     summary: dict[str, Any]) -> TaskReport:
        return cls(task_id=task_id, execution=int(summary.get("execution", 0)), status=status,
                   reason=summary.get("reason"), partial=bool(summary.get("partial", False)),
                   counts=dict(summary.get("counts", {})),
                   evidence_inserted=int(summary.get("evidence_inserted", 0)),
                   shared_passages=int(summary.get("shared_passages", 0)),
                   already_finished=True)
