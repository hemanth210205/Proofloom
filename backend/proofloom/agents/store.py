"""The persistence boundary of the agents: logical executions with leases (plan v6 §4).

Identity
    A logical agent execution is ``(job_id, execution_key)`` with
    ``execution_key = f"{scope}:a{attempt}"``. Scopes: ``planner``, ``synth:{task}:x{m}``,
    ``writer:v{v}``, ``critic:v{v}`` (researcher runs are recorded by Stage 5 at finish).

Lease rules (every comparison uses the store's clock: ``clock_timestamp()`` in PostgreSQL)
    * ``start``  (parent row locked): live lease → ``ExecutionBusyError`` (no LLM call);
      expired lease → TAKEOVER of the same attempt (new token, ``agent.lease_taken`` event);
      ``succeeded`` → the stored result (``force`` or ``reopen(result)`` → attempt + 1);
      ``failed``/none → attempt + 1 with ``agent.started``.
    * ``renew`` / ``complete`` / ``fail``: atomically require ``status = running`` AND the
      runner's token AND ``lease_expires_at > now``. Otherwise ``ExecutionSupersededError`` and
      NOTHING is written. An expired lease can never be revived by its previous owner.
    * ``complete``/``fail`` write the outcome, clear the lease and write ``agent.finished`` /
      ``agent.failed`` (one shared slot) in the SAME transaction as the domain result.

Events
    ``{job}:{execution_key}:started``, ``{job}:{execution_key}:finished``,
    ``{job}:{execution_key}:takeover:{n}`` — idempotent per (job, key), like Stage 5.

Implementations: ``agents.sql_store.SqlAgentStore`` (PostgreSQL, migration 0003's
``agent_runs`` columns) and ``tests/unit/agents_fakes.FakeAgentStore``, which enforces the same
rules.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

AGENT_STARTED = "agent.started"
AGENT_FINISHED = "agent.finished"
AGENT_FAILED = "agent.failed"
AGENT_LEASE_TAKEN = "agent.lease_taken"


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def execution_key(scope: str, attempt: int) -> str:
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    key = f"{scope}:a{attempt}"
    if len(key) > 200 or not scope:
        raise ValueError("invalid scope")
    return key


def event_key(job_id: uuid.UUID, key: str, slot: str) -> str:
    return f"{job_id}:{key}:{slot}"


@dataclass(frozen=True, slots=True)
class Execution:
    """A runner's handle on one logical execution (carries its lease token)."""

    run_id: uuid.UUID
    job_id: uuid.UUID
    agent: str
    scope: str
    attempt: int
    key: str
    lease_token: uuid.UUID
    task_id: uuid.UUID | None = None
    resumed: bool = False             # True on takeover of an expired, still-running attempt


@dataclass(frozen=True, slots=True)
class StoredOutcome:
    """``start`` found a succeeded execution: no work to do."""

    job_id: uuid.UUID
    agent: str
    scope: str
    attempt: int
    result: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """What ``complete``/``fail`` persist on the agent run (summaries only)."""

    duration_ms: int
    retry_count: int = 0
    token_usage: dict[str, int] | None = None
    output_summary: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None     # llm.error_summary() shape only


Reopen = Callable[[dict[str, Any]], bool]
# A start guard: called inside ``start``'s transaction right after the parent lock, BEFORE
# takeover, reuse or a new run row; raising aborts the whole start (nothing is written).
StartGuard = Callable[[Any], Awaitable[None]]


class AgentStore(Protocol):
    async def start(self, *, job_id: uuid.UUID, agent: str, scope: str,
                    lease_token: uuid.UUID, lease_seconds: float,
                    input_summary: dict[str, Any], task_id: uuid.UUID | None = None,
                    force: bool = False, reopen: Reopen | None = None,
                    guard: StartGuard | None = None,
                    ) -> Execution | StoredOutcome: ...

    async def renew(self, execution: Execution, *, lease_seconds: float) -> None: ...

    async def complete(self, execution: Execution, outcome: RunOutcome,
                       result: dict[str, Any]) -> None: ...

    async def fail(self, execution: Execution, outcome: RunOutcome) -> None: ...
