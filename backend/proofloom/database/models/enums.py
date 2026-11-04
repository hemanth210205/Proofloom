"""Status / type vocabularies shared by models, schemas and the workflow."""

from enum import StrEnum


class JobStatus(StrEnum):
    QUEUED = "queued"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # process stopped mid-run; resumable from checkpoint


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class SourceType(StrEnum):
    ARTICLE = "article"
    NEWS = "news"
    ACADEMIC = "academic"
    GOVERNMENT = "government"
    DOCUMENTATION = "documentation"
    BLOG = "blog"
    FORUM = "forum"
    OTHER = "other"


class EvidenceType(StrEnum):
    FACT = "fact"
    STATISTIC = "statistic"
    DEFINITION = "definition"
    EXAMPLE = "example"
    OPINION = "opinion"
    PREDICTION = "prediction"


class ReportStatus(StrEnum):
    DRAFT = "draft"
    APPROVED = "approved"          # critic approved within the iteration limit
    UNRESOLVED = "unresolved"      # iteration limit reached with open issues


class VerificationStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    CONFLICTING = "conflicting"
    UNSUPPORTED = "unsupported"
    UNVERIFIED = "unverified"


class ClaimEvidenceRelation(StrEnum):
    SUPPORTS = "supports"
    PARTIALLY_SUPPORTS = "partially_supports"
    CONTRADICTS = "contradicts"


class AgentRunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
