"""LLMService: provider-independent structured generation.

Responsibilities, so that every provider gets them for free:

* **Concurrency.** An ``asyncio.Semaphore(max_concurrent_llm_calls)`` serialises generations.
  This limits concurrency **within one backend process only**. It does not coordinate several
  uvicorn workers, a native server running next to a Docker one, or separate containers. Across
  processes the only throttle is the provider's own (for Ollama, ``OLLAMA_NUM_PARALLEL``). The
  project runs a single process by design.
* **Context budget.** Before every attempt, ``estimated prompt + output cap + margin <= num_ctx``
  must hold, using that attempt's own cap (including a doubled cap after truncation). The LOCAL
  ESTIMATE IS THE SAFEGUARD. It is a conservative heuristic, not a guaranteed upper bound: it
  counts UTF-8 bytes / 3 plus chat-template overhead, which over-counts typical English text, but
  unusual input (CJK, emoji, minified data) can still produce more tokens than estimated.
  The provider-reported prompt count is diagnostic evidence only. It may exclude cached tokens and
  is counted after any provider-side truncation, so it is neither the full prompt size nor an
  upper bound. It is used one way only: a count ABOVE the budget proves an overflow (the output is
  discarded, ``LLMContextOverflowError``) and may raise, never lower, the next attempt's estimate.
  A count within the budget proves nothing. Silent truncation is prevented at the source instead:
  providers must reject oversized prompts (Ollama: ``truncate``/``shift`` disabled).
* **Validation and retries.** Output is parsed strictly: whitespace trimmed, nothing else
  removed; NaN/Infinity and duplicate keys rejected; validated with Pydantic in strict JSON mode.
  Only invalid, schema-violating, reasoning-contaminated or truncated output is retried, at most
  ``max_retries`` times, with a corrective instruction built from the SCHEMA (never from the
  output). Timeouts, connection failures, missing models, resource errors and context overflows
  are never retried here.
* **Deadline.** One structured request, including any wait for the semaphore and all attempts,
  is bounded by ``total_timeout_seconds``. Each provider call runs under an ``asyncio.timeout``
  for the time left, independent of the provider honouring its own timeouts, and its read
  timeout is clipped too. No attempt starts with less than ``min_attempt_seconds`` remaining.
* **Privacy.** Logs carry metadata only (counts, timings, reasons, schema-derived error
  locations). Prompt and output text, and keys invented by the model, are never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from proofloom.core.config import LLMSettings
from proofloom.llm.base import LLMProvider
from proofloom.llm.errors import (
    LLMContextOverflowError,
    LLMOutputTruncatedError,
    LLMOutputValidationError,
    LLMThinkingNotDisabledError,
    LLMTimeoutError,
)
from proofloom.llm.types import (
    ChatMessage,
    GenerationOptions,
    LLMHealth,
    LLMResponse,
    StructuredResult,
)

logger = logging.getLogger(__name__)

# Token-estimate heuristic (see module docstring: conservative, NOT a guaranteed bound).
BYTES_PER_TOKEN_ESTIMATE = 3.0
TEMPLATE_OVERHEAD_TOKENS = 32
PER_MESSAGE_OVERHEAD_TOKENS = 8
# Extra seconds allowed on top of the measured prompt + generation time when deciding whether a
# larger truncation retry can still finish before the deadline.
TIME_ESTIMATE_SLACK_SECONDS = 2.0
MAX_CORRECTION_CHARS = 600
THINK_MARKERS = ("<think>", "</think>")
ROOT_LOC = "(root)"
# Replaces any error-location segment that is not a name from the schema (e.g. a dict key the
# model invented): such keys are untrusted output and must not reach logs or prompts.
UNKNOWN_KEY = "<key>"
_MAX_CTX_VALUE_CHARS = 80


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text.encode("utf-8")) / BYTES_PER_TOKEN_ESTIMATE)


def estimate_prompt_tokens(messages: Sequence[ChatMessage]) -> int:
    """Conservative heuristic for prompt size in tokens (not a guaranteed upper bound)."""
    return TEMPLATE_OVERHEAD_TOKENS + sum(
        PER_MESSAGE_OVERHEAD_TOKENS + estimate_tokens(m.content) for m in messages
    )


def schema_instruction(json_schema: dict[str, Any]) -> str:
    compact = json.dumps(json_schema, separators=(",", ":"), ensure_ascii=False)
    return (
        "Respond with a single JSON object that conforms to this JSON schema. Output only the "
        "JSON object, with no reasoning, no explanation and no Markdown.\n"
        f"JSON schema: {compact}"
    )


def with_schema_instruction(
    messages: Sequence[ChatMessage], json_schema: dict[str, Any]
) -> list[ChatMessage]:
    instruction = schema_instruction(json_schema)
    msgs = list(messages)
    if msgs and msgs[0].role == "system":
        msgs[0] = ChatMessage("system", f"{msgs[0].content}\n\n{instruction}")
    else:
        msgs.insert(0, ChatMessage("system", instruction))
    return msgs


# ---------------------------------------------------------------------- strict JSON parsing

class StrictJSONError(ValueError):
    """JSON that ``json.loads`` would accept but strict parsing rejects. Messages never contain
    any part of the document."""


def _reject_constant(name: str) -> Any:
    raise StrictJSONError(f"non-finite number {name} is not allowed")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # e.g. 1e999 overflows to inf without calling parse_constant
        raise StrictJSONError("number out of range (not finite)")
    return value


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StrictJSONError("duplicate object key")  # the key itself is not reported
        obj[key] = value
    return obj


def parse_strict_json(text: str) -> Any:
    """``json.loads`` that rejects NaN, ±Infinity, out-of-range floats and duplicate keys."""
    return json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float,
                      object_pairs_hook=_unique_keys)


# ---------------------------------------------------------------------- error summaries

def schema_names(json_schema: dict[str, Any]) -> frozenset[str]:
    """Every property name and ``$defs`` name in the schema: the only location segments that
    may be reported. Anything else in a location came from the model's output."""
    names: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in ("properties", "$defs"):
                section = node.get(key)
                if isinstance(section, dict):
                    names.update(k for k in section if isinstance(k, str))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json_schema)
    return frozenset(names)


def safe_loc(loc: Sequence[Any], names: frozenset[str]) -> str:
    parts = [
        str(p) if isinstance(p, int) else p if isinstance(p, str) and p in names else UNKNOWN_KEY
        for p in loc
    ]
    return ".".join(parts) or ROOT_LOC


# Pydantic error type -> instruction. Placeholders come ONLY from the error's ``ctx`` for these
# types, which holds schema constraints (lengths, bounds, allowed values), never the input.
_INSTRUCTIONS: dict[str, str] = {
    "missing": "is required",
    "extra_forbidden": "is not allowed by the schema; remove it",
    "string_type": "must be a string",
    "string_too_short": "must be a string of at least {min_length} characters",
    "string_too_long": "must be a string of at most {max_length} characters",
    "string_pattern_mismatch": "must match the pattern {pattern}",
    "too_short": "must contain at least {min_length} item(s)",
    "too_long": "must contain at most {max_length} item(s)",
    "literal_error": "must be one of: {expected}",
    "enum": "must be one of: {expected}",
    "int_type": "must be an integer",
    "int_parsing": "must be an integer",
    "int_from_float": "must be a whole number",
    "float_type": "must be a number",
    "float_parsing": "must be a number",
    "bool_type": "must be true or false",
    "bool_parsing": "must be true or false",
    "none_required": "must be null",
    "list_type": "must be an array",
    "dict_type": "must be an object",
    "model_type": "must be a JSON object",
    "model_attributes_type": "must be a JSON object",
    "greater_than": "must be greater than {gt}",
    "greater_than_equal": "must be at least {ge}",
    "less_than": "must be less than {lt}",
    "less_than_equal": "must be at most {le}",
    "multiple_of": "must be a multiple of {multiple_of}",
    "url_parsing": "must be a valid URL",
    "url_type": "must be a URL string",
    "datetime_parsing": "must be an ISO 8601 date-time",
    "date_parsing": "must be an ISO 8601 date",
    "uuid_parsing": "must be a UUID",
}
_GENERIC_INSTRUCTION = "has an invalid value"


def _instruction(error: Any) -> str:
    template = _INSTRUCTIONS.get(str(error.get("type")))
    if template is None:  # e.g. value_error from a custom validator: its text may echo input
        return _GENERIC_INSTRUCTION
    ctx = {k: str(v)[:_MAX_CTX_VALUE_CHARS] for k, v in (error.get("ctx") or {}).items()}
    try:
        return template.format(**ctx)
    except (KeyError, IndexError):
        return _GENERIC_INSTRUCTION


def summarise_validation(exc: ValidationError, names: frozenset[str]) -> list[dict[str, Any]]:
    """Schema-safe error list: sanitised location, our own instruction text, Pydantic type.

    Pydantic's ``input`` and ``msg`` are excluded: both can contain model output.
    """
    summary: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for error in exc.errors(include_url=False, include_input=False):
        loc = safe_loc(error.get("loc", ()), names)
        msg = _instruction(error)
        if (loc, msg) in seen:
            continue
        seen.add((loc, msg))
        summary.append({"loc": loc, "msg": msg, "type": error.get("type")})
    return summary


def _bounded_join(items: list[str], budget: int) -> str:
    """Join as many items as fit in ``budget`` chars, then summarise the rest."""
    out: list[str] = []
    used = 0
    for i, item in enumerate(items):
        more = f"; and {len(items) - i} more"
        if used + len(item) + 2 + len(more) > budget and out:
            return "; ".join(out) + more
        out.append(item)
        used += len(item) + 2
    return "; ".join(out)


def build_correction(
    reason: str, errors: list[dict[str, Any]], required: Sequence[str]
) -> ChatMessage:
    """An actionable corrective instruction built from the schema. Never quotes the output."""
    tail = " Respond with only the corrected JSON object."
    required_text = (
        f" Required top-level fields: {', '.join(required)}." if required else ""
    )
    if reason == "truncated":
        text = ("The previous response was cut off before the JSON object was complete. Respond "
                "with a complete JSON object that matches the schema; keep string values brief.")
        tail = ""
    elif reason == "thinking_output":
        text = ("Respond with only the JSON object. Do not include reasoning, explanations or "
                "<think> tags.")
        tail = ""
    elif reason == "invalid_json":
        detail = errors[0]["msg"] if errors else "invalid JSON"
        text = (f"The previous response was not valid JSON ({detail}). Respond with exactly one "
                "JSON object, with no Markdown fences and no text before or after it."
                + required_text)
    else:
        head = "The previous response did not match the schema. Fix: "
        fixed = len(head) + len(required_text) + len(tail) + 1
        items = [f"{e['loc']} {e['msg']}" for e in errors]
        text = head + _bounded_join(items, max(MAX_CORRECTION_CHARS - fixed, 80)) + "." \
            + required_text
    text += tail
    if len(text) > MAX_CORRECTION_CHARS:
        text = text[: MAX_CORRECTION_CHARS - 3] + "..."
    return ChatMessage("user", text)


class LLMService:
    def __init__(
        self,
        provider: LLMProvider,
        settings: LLMSettings,
        *,
        max_concurrency: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.provider = provider
        self.settings = settings
        self.max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._clock = clock

    @property
    def model(self) -> str:
        return self.provider.model

    async def health(self) -> LLMHealth:
        # Deliberately NOT behind the semaphore: health must not queue behind a long generation.
        return await self.provider.health()

    async def aclose(self) -> None:
        await self.provider.aclose()

    # ------------------------------------------------------------------ structured generation

    async def generate_structured[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        *,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StructuredResult[T]:
        s = self.settings
        deadline = self._clock() + s.total_timeout_seconds
        try:
            async with asyncio.timeout(s.total_timeout_seconds):
                await self._semaphore.acquire()
        except TimeoutError as exc:
            raise LLMTimeoutError("Deadline expired while waiting for the LLM",
                                  reason="deadline") from exc
        try:
            return await self._run(messages, schema, deadline, max_output_tokens, temperature)
        finally:
            self._semaphore.release()

    async def _run[T: BaseModel](
        self,
        messages: Sequence[ChatMessage],
        schema: type[T],
        deadline: float,
        max_output_tokens: int | None,
        temperature: float | None,
    ) -> StructuredResult[T]:
        s = self.settings
        json_schema = schema.model_json_schema()
        names = schema_names(json_schema)
        required = [r for r in json_schema.get("required", []) if isinstance(r, str)]
        base_messages = with_schema_instruction(messages, json_schema)
        max_attempts = 1 + s.max_retries
        cap = max_output_tokens or s.max_output_tokens
        correction: ChatMessage | None = None
        observed_prompt_tokens: int | None = None
        doubled = False
        started = self._clock()
        stats = {"prompt": 0, "cached": 0, "completion": 0, "truncations": 0, "thinking": 0}
        failures: list[str] = []
        log_base = {"model": self.model, "schema": schema.__name__, "max_attempts": max_attempts}

        for attempt in range(1, max_attempts + 1):
            attempt_messages = base_messages + ([correction] if correction else [])
            estimate = self._estimate(attempt_messages, correction, observed_prompt_tokens)
            budget_cap = s.num_ctx - estimate - s.context_safety_margin_tokens
            if attempt == 1 and cap > budget_cap:
                logger.warning("llm context budget exceeded before call", extra={
                    **log_base, "estimated_prompt_tokens": estimate, "output_cap": cap,
                    "num_ctx": s.num_ctx})
                raise LLMContextOverflowError(
                    f"Prompt (~{estimate} tokens, heuristic) + output cap ({cap}) + margin "
                    f"exceeds the {s.num_ctx}-token context window", reason="pre_call_budget")
            if cap > budget_cap:
                cap = budget_cap
            if cap < s.min_output_tokens:
                raise LLMContextOverflowError(
                    f"Not enough context left for a useful retry (cap {cap} < "
                    f"{s.min_output_tokens})", reason="retry_budget")

            remaining = deadline - self._clock()
            if remaining < s.min_attempt_seconds:
                raise LLMTimeoutError(
                    f"Only {remaining:.1f}s left before the deadline; not starting attempt "
                    f"{attempt}", reason="deadline")
            read_timeout = min(s.timeout_seconds, remaining)

            options = GenerationOptions(
                temperature=s.temperature if temperature is None else temperature,
                max_output_tokens=cap, num_ctx=s.num_ctx, seed=s.seed, think=False)
            response = await self._call_provider(
                attempt_messages, options, json_schema, read_timeout, remaining)

            stats["prompt"] += response.prompt_tokens or 0
            stats["cached"] += response.prompt_cached_tokens or 0
            stats["completion"] += response.completion_tokens or 0
            observed_prompt_tokens = response.prompt_tokens
            self._check_context_after_call(response, cap, estimate, log_base, attempt)

            if response.thinking:
                logger.error("llm returned thinking output with thinking disabled", extra={
                    **log_base, "attempt": attempt, "thinking_chars": len(response.thinking)})
                raise LLMThinkingNotDisabledError(
                    f"Model '{self.model}' returned reasoning output although thinking was "
                    "disabled", reason="thinking_not_disabled")

            outcome, errors, value = self._evaluate(response, schema, names)
            logger.info("llm attempt", extra={
                **log_base, "attempt": attempt, "outcome": outcome,
                "estimated_prompt_tokens": estimate, "prompt_tokens": response.prompt_tokens,
                "prompt_cached_tokens": response.prompt_cached_tokens,
                "output_cap": cap, "completion_tokens": response.completion_tokens,
                "done_reason": response.done_reason,
                "duration_s": round(response.total_seconds or 0.0, 2),
                "error_locs": [e["loc"] for e in errors][:10]})

            if value is not None:
                return StructuredResult(
                    value=value, attempts=attempt, prompt_tokens=stats["prompt"],
                    prompt_cached_tokens=stats["cached"], completion_tokens=stats["completion"],
                    duration_seconds=round(self._clock() - started, 3),
                    truncations=stats["truncations"], thinking_detected=stats["thinking"],
                    failures=failures)

            failures.append(outcome)
            if outcome == "thinking_output":
                stats["thinking"] += 1
            if outcome == "truncated":
                stats["truncations"] += 1

            if attempt == max_attempts:
                self._raise_exhausted(outcome, attempt, errors, response.content)

            correction = build_correction(outcome, errors, required)
            if outcome == "truncated":
                if doubled:
                    raise LLMOutputTruncatedError(
                        "Output was cut off again after the cap was already doubled",
                        reason="already_doubled", attempts=attempt, last_output=response.content)
                cap = self._grown_cap(base_messages, correction, observed_prompt_tokens, cap,
                                      response, deadline, attempt)
                doubled = True

        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ helpers

    async def _call_provider(
        self, messages: list[ChatMessage], options: GenerationOptions,
        json_schema: dict[str, Any], read_timeout: float, remaining: float,
    ) -> LLMResponse:
        """One provider call under a hard wall-clock bound for the time left.

        The bound covers everything the provider does in the call, including a first-call
        capability lookup, and does not rely on the provider honouring ``timeout_seconds``.
        """
        bound = asyncio.timeout(remaining)
        try:
            async with bound:
                return await self.provider.chat(
                    messages, options=options, json_schema=json_schema,
                    timeout_seconds=read_timeout)
        except TimeoutError as exc:
            if bound.expired():
                raise LLMTimeoutError("Request deadline reached during generation",
                                      reason="deadline") from exc
            raise
        except LLMTimeoutError as exc:
            if read_timeout < self.settings.timeout_seconds:  # clipped by the deadline
                raise LLMTimeoutError("Request deadline reached during generation",
                                      reason="deadline") from exc
            raise

    def _estimate(
        self, messages: Sequence[ChatMessage], correction: ChatMessage | None,
        observed_prompt_tokens: int | None,
    ) -> int:
        """The local heuristic estimate. A provider's prior count may RAISE it (evidence the
        heuristic under-counted) but never lower it: that count can exclude cached tokens or
        describe a provider-truncated prompt."""
        estimate = estimate_prompt_tokens(messages)
        if observed_prompt_tokens is not None and correction is not None:
            observed_based = (observed_prompt_tokens + PER_MESSAGE_OVERHEAD_TOKENS
                              + estimate_tokens(correction.content))
            estimate = max(estimate, observed_based)
        return estimate

    def _check_context_after_call(
        self, response: LLMResponse, cap: int, estimate: int, log_base: dict[str, Any],
        attempt: int,
    ) -> None:
        """One-directional overflow evidence: only a reported count ABOVE the budget means
        something. A count within the budget is NOT proof that the whole prompt was used."""
        s = self.settings
        if response.prompt_tokens is None:
            return
        allowed_prompt = s.num_ctx - cap - s.context_safety_margin_tokens
        if response.prompt_tokens > allowed_prompt:
            logger.error("llm prompt exceeded its context budget; output discarded", extra={
                **log_base, "attempt": attempt, "prompt_tokens": response.prompt_tokens,
                "estimated_prompt_tokens": estimate, "allowed_prompt_tokens": allowed_prompt})
            raise LLMContextOverflowError(
                f"Prompt used {response.prompt_tokens} tokens, more than the "
                f"{allowed_prompt} the budget allowed (estimate was {estimate}); the provider "
                "may have truncated it, so the output was discarded",
                reason="prompt_exceeded_budget")
        used = response.prompt_tokens + (response.completion_tokens or 0)
        if used >= s.num_ctx - s.context_safety_margin_tokens:
            logger.warning("llm context near limit", extra={
                **log_base, "attempt": attempt, "tokens_used": used, "num_ctx": s.num_ctx})

    @staticmethod
    def _evaluate[T: BaseModel](
        response: LLMResponse, schema: type[T], names: frozenset[str]
    ) -> tuple[str, list[dict[str, Any]], T | None]:
        content = response.content.strip()
        if any(marker in content for marker in THINK_MARKERS):
            # Never parsed: reasoning in the content means the output broke the required format.
            return "thinking_output", [{"loc": ROOT_LOC, "msg": "contains <think> markers",
                                        "type": "thinking_output"}], None
        try:
            parse_strict_json(content)
        except json.JSONDecodeError as exc:
            # exc.msg + position only; never the document itself.
            errors = [{"loc": ROOT_LOC, "msg": f"invalid JSON: {exc.msg} at char {exc.pos}",
                       "type": "json_invalid"}]
            return ("truncated" if response.truncated else "invalid_json"), errors, None
        except StrictJSONError as exc:
            errors = [{"loc": ROOT_LOC, "msg": f"invalid JSON: {exc}", "type": "json_strict"}]
            return "invalid_json", errors, None
        try:
            # Strict JSON mode: no lax coercion (e.g. "5" is not an int); JSON strings are still
            # accepted where JSON has no native type (enums, dates, UUIDs).
            return "ok", [], schema.model_validate_json(content, strict=True)
        except ValidationError as exc:
            errors = summarise_validation(exc, names)
            return ("truncated" if response.truncated else "schema_validation"), errors, None

    def _grown_cap(
        self, base_messages: list[ChatMessage], correction: ChatMessage,
        observed_prompt_tokens: int | None, cap: int, response: LLMResponse, deadline: float,
        attempt: int,
    ) -> int:
        """Double the cap once, limited by the remaining context budget and the deadline."""
        s = self.settings
        next_estimate = self._estimate(base_messages + [correction], correction,
                                       observed_prompt_tokens)
        context_room = s.num_ctx - next_estimate - s.context_safety_margin_tokens
        new_cap = min(2 * cap, context_room)
        if new_cap <= cap:
            raise LLMOutputTruncatedError(
                f"Output was cut off at {cap} tokens and the context window has no room for a "
                f"larger cap (room {context_room})", reason="context_budget", attempts=attempt,
                last_output=response.content)
        tps = response.tokens_per_second
        if tps:
            expected = new_cap / tps + (response.prompt_eval_seconds or 0.0) \
                + TIME_ESTIMATE_SLACK_SECONDS
            remaining = deadline - self._clock()
            if expected > remaining:
                raise LLMOutputTruncatedError(
                    f"A retry with {new_cap} tokens needs ~{expected:.0f}s at the measured "
                    f"{tps:.1f} tok/s, but only {remaining:.0f}s remain",
                    reason="time_budget", attempts=attempt, last_output=response.content)
        # Without a throughput measurement the deadline and per-attempt timeout still apply.
        return new_cap

    @staticmethod
    def _raise_exhausted(
        outcome: str, attempts: int, errors: list[dict[str, Any]], last_output: str
    ) -> None:
        if outcome == "truncated":
            raise LLMOutputTruncatedError(
                f"Output was still cut off after {attempts} attempts",
                reason="retries_exhausted", attempts=attempts, errors=errors,
                last_output=last_output)
        raise LLMOutputValidationError(
            f"Structured output invalid after {attempts} attempts ({outcome})",
            reason=outcome, attempts=attempts, errors=errors, last_output=last_output)
