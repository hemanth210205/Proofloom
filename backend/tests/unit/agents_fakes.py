"""Test doubles for the agent layer.

* ``FakeLLMProvider`` implements ``LLMProvider`` and returns SCRIPTED RAW STRINGS, so the real
  ``LLMService`` (strict JSON, schema validation, corrections, budget, deadline) runs in tests.
* ``FakeAgentStore`` implements ``AgentStore`` with the exact lease rules of plan v6 §4. It uses
  an injectable clock standing in for ``clock_timestamp()``, per-parent locks standing in for
  ``FOR NO KEY UPDATE``, unique ``(job_id, execution_key)`` and idempotent event keys.
  ``crash_on`` injects a failure INSIDE a write (nothing applied, like a rolled-back
  transaction).
"""

from __future__ import annotations

import asyncio
import copy
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from proofloom.agents.errors import ExecutionBusyError, ExecutionSupersededError
from proofloom.agents.store import (
    AGENT_FAILED,
    AGENT_FINISHED,
    AGENT_LEASE_TAKEN,
    AGENT_STARTED,
    Execution,
    Reopen,
    RunOutcome,
    RunStatus,
    StoredOutcome,
    event_key,
    execution_key,
)
from proofloom.core.config import LLMSettings
from proofloom.llm.service import LLMService
from proofloom.llm.types import (
    ChatMessage,
    GenerationOptions,
    LLMHealth,
    LLMHealthStatus,
    LLMResponse,
)


class FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


# ====================================================================== LLM


@dataclass
class Reply:
    content: str
    done_reason: str = "stop"
    prompt_tokens: int | None = 50
    completion_tokens: int | None = 20


class FakeLLMProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, replies: Sequence[Reply | str | BaseException]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages: Sequence[ChatMessage], *, options: GenerationOptions,
                   json_schema: dict[str, Any] | None = None,
                   timeout_seconds: float | None = None) -> LLMResponse:
        self.calls.append({"messages": list(messages), "options": options,
                           "json_schema": json_schema})
        step = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        await asyncio.sleep(0)
        if isinstance(step, BaseException):
            raise step
        reply = Reply(step) if isinstance(step, str) else step
        return LLMResponse(content=reply.content, model=self.model,
                           done_reason=reply.done_reason, prompt_tokens=reply.prompt_tokens,
                           completion_tokens=reply.completion_tokens, total_seconds=0.01)

    async def health(self) -> LLMHealth:
        return LLMHealth(LLMHealthStatus.LOADED, self.name, self.model, True, True, "fake")

    async def aclose(self) -> None:
        return None


def llm_settings(**overrides: Any) -> LLMSettings:
    base: dict[str, Any] = {"max_retries": 2, "timeout_seconds": 10.0,
                            "total_timeout_seconds": 30.0, "min_attempt_seconds": 0.5}
    base.update(overrides)
    return LLMSettings(**base)


def llm_service(replies: Sequence[Reply | str | BaseException], **settings: Any,
                ) -> tuple[LLMService, FakeLLMProvider]:
    provider = FakeLLMProvider(replies)
    return LLMService(provider, llm_settings(**settings)), provider


# ====================================================================== agent store


@dataclass
class FakeRun:
    id: uuid.UUID
    job_id: uuid.UUID
    agent: str
    scope: str
    attempt: int
    key: str
    status: RunStatus
    lease_token: uuid.UUID | None
    lease_expires_at: float | None
    input_summary: dict[str, Any]
    task_id: uuid.UUID | None = None
    takeovers: int = 0
    result: dict[str, Any] | None = None
    outcome: RunOutcome | None = None


@dataclass
class FakeAgentStore:
    clock: FakeClock = field(default_factory=FakeClock)
    runs: list[FakeRun] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    crash_on: set[str] = field(default_factory=set)
    calls: list[str] = field(default_factory=list)
    _locks: dict[tuple[uuid.UUID, str], asyncio.Lock] = field(default_factory=dict)

    # ------------------------------------------------------------ helpers

    def _lock(self, job_id: uuid.UUID, scope: str) -> asyncio.Lock:
        return self._locks.setdefault((job_id, scope), asyncio.Lock())

    def _event(self, staged: list[dict[str, Any]], job_id: uuid.UUID, etype: str, key: str,
               payload: dict[str, Any]) -> None:
        if any(e["job_id"] == job_id and e["key"] == key for e in self.events + staged):
            return                                         # ON CONFLICT DO NOTHING
        staged.append({"job_id": job_id, "type": etype, "key": key,
                       "payload": copy.deepcopy(payload)})

    def _crash(self, name: str) -> None:
        if name in self.crash_on:
            self.crash_on.discard(name)
            raise RuntimeError(f"injected crash in {name}")

    def _guard(self, execution: Execution) -> FakeRun:
        run = next((r for r in self.runs if r.id == execution.run_id), None)
        now = self.clock()
        if (run is None or run.status is not RunStatus.RUNNING
                or run.lease_token != execution.lease_token
                or run.lease_expires_at is None or not run.lease_expires_at > now):
            raise ExecutionSupersededError()
        return run

    def runs_for(self, job_id: uuid.UUID, scope: str) -> list[FakeRun]:
        return sorted((r for r in self.runs if r.job_id == job_id and r.scope == scope),
                      key=lambda r: r.attempt)

    def event_keys(self, job_id: uuid.UUID) -> list[str]:
        return [e["key"] for e in self.events if e["job_id"] == job_id]

    # ------------------------------------------------------------ protocol

    async def start(self, *, job_id: uuid.UUID, agent: str, scope: str,
                    lease_token: uuid.UUID, lease_seconds: float,
                    input_summary: dict[str, Any], task_id: uuid.UUID | None = None,
                    force: bool = False, reopen: Reopen | None = None,
                    guard: Any = None,
                    ) -> Execution | StoredOutcome:
        # ``guard`` (a database start guard) needs a SQL session; this in-memory store has
        # none, so guard behaviour is covered with SqlAgentStore over FakeSession instead.
        self.calls.append("start")
        async with self._lock(job_id, scope):              # parent row FOR NO KEY UPDATE
            await asyncio.sleep(0)
            now = self.clock()
            runs = self.runs_for(job_id, scope)
            latest = runs[-1] if runs else None
            staged: list[dict[str, Any]] = []
            if latest is not None and latest.status is RunStatus.RUNNING:
                assert latest.lease_expires_at is not None
                if latest.lease_expires_at > now:
                    raise ExecutionBusyError(latest.lease_expires_at)
                self._crash("start")
                latest.takeovers += 1
                latest.lease_token, latest.lease_expires_at = lease_token, now + lease_seconds
                self._event(staged, job_id, AGENT_LEASE_TAKEN,
                            event_key(job_id, latest.key, f"takeover:{latest.takeovers}"),
                            {"attempt": latest.attempt})
                self.events.extend(staged)
                return Execution(latest.id, job_id, agent, scope, latest.attempt, latest.key,
                                 lease_token, latest.task_id, resumed=True)
            if (latest is not None and latest.status is RunStatus.SUCCEEDED and not force
                    and not (reopen is not None and reopen(latest.result or {}))):
                return StoredOutcome(job_id, agent, scope, latest.attempt,
                                     copy.deepcopy(latest.result or {}))
            attempt = (latest.attempt if latest else 0) + 1
            key = execution_key(scope, attempt)
            assert not any(r.job_id == job_id and r.key == key for r in self.runs), "UNIQUE"
            self._crash("start")
            run = FakeRun(uuid.uuid4(), job_id, agent, scope, attempt, key, RunStatus.RUNNING,
                          lease_token, now + lease_seconds, copy.deepcopy(input_summary),
                          task_id)
            self._event(staged, job_id, AGENT_STARTED, event_key(job_id, key, "started"),
                        {"agent": agent, "attempt": attempt})
            self.runs.append(run)
            self.events.extend(staged)
            return Execution(run.id, job_id, agent, scope, attempt, key, lease_token, task_id)

    async def renew(self, execution: Execution, *, lease_seconds: float) -> None:
        self.calls.append("renew")
        await asyncio.sleep(0)
        run = self._guard(execution)
        run.lease_expires_at = self.clock() + lease_seconds

    async def complete(self, execution: Execution, outcome: RunOutcome,
                       result: dict[str, Any]) -> None:
        self.calls.append("complete")
        async with self._lock(execution.job_id, execution.scope):
            await asyncio.sleep(0)
            run = self._guard(execution)                   # FIRST: nothing written otherwise
            self._crash("complete")
            staged: list[dict[str, Any]] = []
            self._event(staged, execution.job_id, AGENT_FINISHED,
                        event_key(execution.job_id, run.key, "finished"),
                        {"attempt": run.attempt, **outcome.output_summary})
            run.status, run.result, run.outcome = RunStatus.SUCCEEDED, copy.deepcopy(result), \
                outcome
            run.lease_token = run.lease_expires_at = None
            self.events.extend(staged)

    async def fail(self, execution: Execution, outcome: RunOutcome) -> None:
        self.calls.append("fail")
        async with self._lock(execution.job_id, execution.scope):
            await asyncio.sleep(0)
            run = self._guard(execution)
            self._crash("fail")
            staged: list[dict[str, Any]] = []
            self._event(staged, execution.job_id, AGENT_FAILED,
                        event_key(execution.job_id, run.key, "finished"),
                        {"attempt": run.attempt, "error": outcome.error})
            run.status, run.outcome = RunStatus.FAILED, outcome
            run.lease_token = run.lease_expires_at = None
            self.events.extend(staged)
