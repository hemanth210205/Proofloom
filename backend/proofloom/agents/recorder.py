"""AgentRunRecorder: runs ONE logical agent execution under an execution lease.

    result = await recorder.run(job_id=..., agent="planner", scope="planner",
                                input_summary={...}, body=body)

* ``start`` happens in its own short transaction; the body (which makes the LLM calls) runs
  outside any transaction; ``complete``/``fail`` happen in their own short transaction.
* Between LLM calls a multi-call body calls ``await ctx.renew()``; a lost lease raises
  ``ExecutionSupersededError`` and the body must stop (no further LLM calls).
* Failures are persisted only as ``llm.error_summary`` (LLM errors), an ``AgentError``'s fixed
  ``code``, or a fixed ``internal_error`` code with the exception CLASS name. Never the message.
* Summaries go through ``safe_summary``: ints, floats, bools, None, and short token-like
  strings (codes, refs, UUIDs); no free text can reach ``agent_runs`` (plan v6 §4, privacy).
* Cancellation and lease errors propagate WITHOUT writing: the run stays ``running`` and its
  lease expires, after which a later ``start`` takes it over (same attempt).
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from proofloom.agents.errors import (
    AgentError,
    ExecutionBusyError,
    ExecutionSupersededError,
    SummaryPrivacyError,
)
from proofloom.agents.store import (
    AgentStore,
    Execution,
    Reopen,
    RunOutcome,
    StartGuard,
    StoredOutcome,
)
from proofloom.llm.errors import LLMError, error_summary
from proofloom.llm.types import StructuredResult

_KEY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.:/\-]{0,80}$")    # codes, refs, UUIDs, versions: no spaces
MAX_LIST_ITEMS = 200
MAX_DEPTH = 3


def safe_summary(value: Mapping[str, Any], *, _depth: int = 0) -> dict[str, Any]:
    """Validate and copy a summary dict; raise SummaryPrivacyError on anything text-like."""
    if _depth >= MAX_DEPTH:
        raise SummaryPrivacyError()
    out: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not _KEY.match(key):
            raise SummaryPrivacyError()
        out[key] = _safe_value(item, _depth)
    return out


def _safe_value(item: Any, depth: int) -> Any:
    if item is None or isinstance(item, bool | int | float):
        return item
    if isinstance(item, uuid.UUID):
        return str(item)
    if isinstance(item, str):
        if not _TOKEN.match(item):
            raise SummaryPrivacyError()
        return item
    if isinstance(item, list | tuple):
        if len(item) > MAX_LIST_ITEMS:
            raise SummaryPrivacyError()
        return [_safe_value(v, depth + 1) for v in item]
    if isinstance(item, Mapping):
        return safe_summary(item, _depth=depth + 1)
    raise SummaryPrivacyError()


@dataclass
class RunContext:
    """Handed to the agent body. Collects LLM usage and summary values."""

    execution: Execution
    _renew: Callable[[], Awaitable[None]]
    calls: int = 0
    attempts: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    truncations: int = 0
    summary: dict[str, Any] = field(default_factory=dict)

    async def renew(self) -> None:
        await self._renew()

    def record_llm(self, result: StructuredResult[Any]) -> None:
        self.calls += 1
        self.attempts += result.attempts
        self.prompt_tokens += result.prompt_tokens
        self.cached_tokens += result.prompt_cached_tokens
        self.completion_tokens += result.completion_tokens
        self.truncations += result.truncations

    def usage(self) -> dict[str, int]:
        return {"calls": self.calls, "attempts": self.attempts,
                "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens, "truncations": self.truncations}

    @property
    def retry_count(self) -> int:
        return max(0, self.attempts - self.calls)


@dataclass(frozen=True, slots=True)
class RecordedRun:
    result: dict[str, Any]
    attempt: int
    reused: bool                       # True: returned a stored result, body not called
    resumed: bool = False              # True: took over an expired attempt


Body = Callable[[RunContext], Awaitable[dict[str, Any]]]


class AgentRunRecorder:
    def __init__(self, store: AgentStore, *, lease_seconds: float,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store = store
        self.lease_seconds = lease_seconds
        self._clock = clock

    async def run(self, *, job_id: uuid.UUID, agent: str, scope: str, body: Body,
                  input_summary: Mapping[str, Any] | None = None,
                  task_id: uuid.UUID | None = None, force: bool = False,
                  reopen: Reopen | None = None,
                  guard: StartGuard | None = None) -> RecordedRun:
        summary_in = safe_summary(input_summary or {})
        extra = {"guard": guard} if guard is not None else {}
        started = await self.store.start(
            job_id=job_id, agent=agent, scope=scope, lease_token=uuid.uuid4(),
            lease_seconds=self.lease_seconds, input_summary=summary_in, task_id=task_id,
            force=force, reopen=reopen, **extra)
        if isinstance(started, StoredOutcome):
            return RecordedRun(started.result, started.attempt, reused=True)
        execution = started

        async def renew() -> None:
            await self.store.renew(execution, lease_seconds=self.lease_seconds)

        ctx = RunContext(execution, renew)
        t0 = self._clock()
        try:
            result = await body(ctx)
        except (ExecutionSupersededError, ExecutionBusyError):
            raise                                  # write nothing: the lease is not ours
        except LLMError as exc:
            await self._fail(execution, ctx, t0, error_summary(exc))
            raise
        except AgentError as exc:                  # a fixed, persistable code (e.g. plan rules)
            await self._fail(execution, ctx, t0, {"code": exc.code, "reason": None,
                                                  "retryable": False})
            raise
        except Exception as exc:
            await self._fail(execution, ctx, t0, {"code": "internal_error",
                                                  "reason": type(exc).__name__[:64],
                                                  "retryable": False})
            raise
        try:
            output_summary = safe_summary(ctx.summary)
        except SummaryPrivacyError:
            # A body bug: fail the run cleanly (never leave it running behind a live lease).
            ctx.summary = {}
            await self._fail(execution, ctx, t0, {"code": SummaryPrivacyError.code,
                                                  "reason": None, "retryable": False})
            raise
        outcome = RunOutcome(duration_ms=self._ms(t0), retry_count=ctx.retry_count,
                             token_usage=ctx.usage(), output_summary=output_summary)
        await self.store.complete(execution, outcome, result)
        return RecordedRun(result, execution.attempt, reused=False, resumed=execution.resumed)

    async def _fail(self, execution: Execution, ctx: RunContext, t0: float,
                    error: dict[str, Any]) -> None:
        try:
            summary = safe_summary(ctx.summary)
        except SummaryPrivacyError:
            summary = {"summary_dropped": True}
        await self.store.fail(execution, RunOutcome(
            duration_ms=self._ms(t0), retry_count=ctx.retry_count, token_usage=ctx.usage(),
            output_summary=summary, error=error))

    def _ms(self, t0: float) -> int:
        return max(0, int((self._clock() - t0) * 1000))
