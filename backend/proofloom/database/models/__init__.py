"""Importing this package registers every table on ``Base.metadata`` (used by Alembic)."""

from proofloom.database.models.enums import (
    AgentRunStatus,
    ApprovalStatus,
    ClaimEvidenceRelation,
    EvidenceType,
    JobStatus,
    ReportStatus,
    SourceType,
    TaskSourceStatus,
    TaskStatus,
    VerificationStatus,
)
from proofloom.database.models.evidence import Evidence, Source, TaskSource
from proofloom.database.models.execution import AgentRun, Approval, ResearchEvent
from proofloom.database.models.report import ClaimEvidence, Report, ReportRevision, ResearchClaim
from proofloom.database.models.research import ResearchJob, ResearchProject, ResearchTask
from proofloom.database.models.user import AuditLog, User

__all__ = [
    "AgentRun",
    "AgentRunStatus",
    "Approval",
    "ApprovalStatus",
    "AuditLog",
    "ClaimEvidence",
    "ClaimEvidenceRelation",
    "Evidence",
    "EvidenceType",
    "JobStatus",
    "Report",
    "ReportRevision",
    "ReportStatus",
    "ResearchClaim",
    "ResearchEvent",
    "ResearchJob",
    "ResearchProject",
    "ResearchTask",
    "Source",
    "SourceType",
    "TaskSource",
    "TaskSourceStatus",
    "TaskStatus",
    "User",
    "VerificationStatus",
]
