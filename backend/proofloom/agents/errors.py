"""Agent-layer errors. Messages are fixed codes: never prompts, passages, model output or raw
exception text (plan v6 §4, privacy)."""

from __future__ import annotations


class AgentError(Exception):
    """Base class. ``code`` is stable and safe to persist."""

    code = "agent_error"

    def __init__(self, code: str | None = None) -> None:
        super().__init__(code or self.code)
        if code is not None:
            self.code = code


class ExecutionBusyError(AgentError):
    """Another runner holds a live lease on this execution. No LLM call was made."""

    code = "lease_held"

    def __init__(self, lease_expires_at: float | None = None) -> None:
        super().__init__()
        self.lease_expires_at = lease_expires_at


class ExecutionSupersededError(AgentError):
    """This runner's lease is gone (expired, taken over, or the run is no longer running).
    Nothing was written by the failing call."""

    code = "superseded"


class StoreContentionError(AgentError):
    """Serialization failures/deadlocks persisted after the bounded whole-transaction retry."""

    code = "store_contention"


class RefError(AgentError):
    """A reference that is unknown, malformed, ambiguous or belongs to another job/task."""

    code = "unresolvable_ref"


class ForeignRefError(RefError):
    code = "foreign_ref"


class EvidenceIntegrityError(AgentError):
    """A cited passage no longer matches its recorded hash (critical, nothing persisted)."""

    code = "evidence_hash_mismatch"


class PlanError(AgentError):
    """The planner's output (or a stored plan) violates the plan rules (plan v6 §8)."""

    code = "invalid_plan"


class PlanTooSmallError(PlanError):
    """Fewer than ``min_questions`` valid, distinct questions remained after normalization."""

    code = "plan_too_small"


class PlanLockedError(AgentError):
    """Re-planning / re-materializing is refused: research has started on the job's tasks (a
    task is not pending, or has candidate links). Plan v6 §8."""

    code = "plan_locked"


class SummaryPrivacyError(AgentError):
    """An agent-run summary contained a value that could carry text (prompt, passage, output)."""

    code = "summary_not_allowed"
