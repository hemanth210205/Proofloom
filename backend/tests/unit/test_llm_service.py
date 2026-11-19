"""LLMService: budget, validation, retries, truncation, deadline, thinking, concurrency, privacy."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Sequence
from typing import Any, Literal

import pytest
from pydantic import BaseModel, Field, field_validator

from proofloom.core.logging import JsonFormatter
from proofloom.llm import (
    ChatMessage,
    GenerationOptions,
    LLMContextOverflowError,
    LLMHealth,
    LLMHealthStatus,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMOutputValidationError,
    LLMResponse,
    LLMThinkingNotDisabledError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from proofloom.llm.ollama import OllamaProvider
from proofloom.llm.service import LLMService, estimate_prompt_tokens, estimate_tokens
from tests.unit.llm_fakes import FakeOllama, PromptCacheSim, hang, ok, settings


class Plan(BaseModel):
    title: str = Field(min_length=3)
    questions: list[str] = Field(min_length=1)


VALID = '{"title": "AI agents", "questions": ["What exists?"]}'
MESSAGES = [ChatMessage("system", "You are a planner."), ChatMessage("user", "Plan research.")]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ScriptedProvider:
    """Returns scripted responses/exceptions in order; records each call."""

    name = "scripted"
    model = "test-model"

    def __init__(self, script: Sequence[LLMResponse | Exception], *, clock: Clock | None = None,
                 seconds_per_call: float = 0.0, delay: float = 0.0) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.clock = clock
        self.seconds_per_call = seconds_per_call
        self.delay = delay
        self.active = 0
        self.max_active = 0

    async def chat(self, messages, *, options: GenerationOptions, json_schema=None,  # noqa: ANN001
                   timeout_seconds=None) -> LLMResponse:  # noqa: ANN001
        self.calls.append({"messages": list(messages), "options": options,
                           "schema": json_schema, "timeout": timeout_seconds})
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.clock:
                self.clock.now += self.seconds_per_call
            item = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
            if isinstance(item, Exception):
                raise item
            return item
        finally:
            self.active -= 1

    async def health(self) -> LLMHealth:
        return LLMHealth(LLMHealthStatus.INSTALLED, self.name, self.model, True, False, "x")

    async def aclose(self) -> None:
        pass


def resp(content: str = VALID, *, done_reason: str = "stop", prompt_tokens: int | None = 100,
         completion_tokens: int | None = 50, eval_seconds: float | None = 2.5,
         thinking: str | None = None) -> LLMResponse:
    return LLMResponse(content=content, model="test-model", done_reason=done_reason,
                       thinking=thinking, prompt_tokens=prompt_tokens,
                       completion_tokens=completion_tokens, eval_seconds=eval_seconds,
                       prompt_eval_seconds=0.5, total_seconds=3.0)


def service(provider: ScriptedProvider, clock: Clock | None = None, **overrides: Any) -> LLMService:
    return LLMService(provider, settings(**overrides), clock=clock or Clock())


# ---------------------------------------------------------------- happy path and request shape

async def test_valid_first_attempt() -> None:
    p = ScriptedProvider([resp()])
    result = await service(p).generate_structured(MESSAGES, Plan)
    assert result.value == Plan(title="AI agents", questions=["What exists?"])
    assert result.attempts == 1 and result.failures == []
    assert (result.prompt_tokens, result.completion_tokens) == (100, 50)
    call = p.calls[0]
    assert call["schema"] == Plan.model_json_schema()
    assert call["options"].think is False
    assert call["options"].max_output_tokens == 1024
    assert call["options"].temperature == 0.2
    # Schema instruction appended to the existing system message (not a second system message).
    system = call["messages"][0]
    assert system.role == "system" and system.content.startswith("You are a planner.")
    assert "JSON schema:" in system.content
    assert [m.role for m in call["messages"]] == ["system", "user"]


async def test_system_message_created_when_absent() -> None:
    p = ScriptedProvider([resp()])
    await service(p).generate_structured([ChatMessage("user", "hi")], Plan)
    assert [m.role for m in p.calls[0]["messages"]] == ["system", "user"]


async def test_per_call_overrides() -> None:
    p = ScriptedProvider([resp()])
    await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=300, temperature=0.0)
    assert p.calls[0]["options"].max_output_tokens == 300
    assert p.calls[0]["options"].temperature == 0.0


# ---------------------------------------------------------------- retries

async def test_malformed_json_then_valid_makes_two_calls() -> None:
    p = ScriptedProvider([resp('{"title": "AI agents", "questions": ['), resp()])
    result = await service(p).generate_structured(MESSAGES, Plan)
    assert len(p.calls) == 2 and result.attempts == 2
    assert result.failures == ["invalid_json"]
    correction = p.calls[1]["messages"][-1]
    assert correction.role == "user" and "invalid JSON" in correction.content


async def test_schema_failure_three_times_makes_exactly_three_calls() -> None:
    bad = resp('{"title": "x", "questions": []}')
    p = ScriptedProvider([bad, bad, bad])
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Plan)
    assert len(p.calls) == 3
    assert info.value.attempts == 3 and info.value.reason == "schema_validation"
    assert {e["loc"] for e in info.value.errors} == {"title", "questions"}
    assert "questions" in p.calls[1]["messages"][-1].content


async def test_corrections_do_not_accumulate() -> None:
    bad = resp('{"title": "x", "questions": []}')
    p = ScriptedProvider([bad, bad, resp()])
    await service(p).generate_structured(MESSAGES, Plan)
    assert [len(c["messages"]) for c in p.calls] == [2, 3, 3]


@pytest.mark.parametrize("retries", [0, 1])
async def test_max_retries_respected(retries: int) -> None:
    p = ScriptedProvider([resp("nope")] * 5)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p, max_retries=retries).generate_structured(MESSAGES, Plan)
    assert len(p.calls) == retries + 1 == info.value.attempts


async def test_correction_message_is_bounded() -> None:
    class Wide(BaseModel):
        model_config = {"extra": "forbid"}
        a: int

    many = "{" + ",".join(f'"field_{i:03d}": 1' for i in range(80)) + "}"
    p = ScriptedProvider([resp(many), resp('{"a": 1}')])
    await service(p).generate_structured(MESSAGES, Wide)
    assert len(p.calls[1]["messages"][-1].content) <= 600


@pytest.mark.parametrize("exc", [
    LLMTimeoutError("slow", reason="read_timeout"),
    LLMUnavailableError("down", reason="connect_error"),
    LLMModelNotFoundError("test-model"),
])
async def test_transport_and_model_errors_are_not_retried(exc: Exception) -> None:
    p = ScriptedProvider([exc, resp()])
    with pytest.raises(type(exc)):
        await service(p).generate_structured(MESSAGES, Plan)
    assert len(p.calls) == 1


async def test_markdown_fenced_json_is_not_silently_accepted() -> None:
    p = ScriptedProvider([resp(f"```json\n{VALID}\n```"), resp()])
    result = await service(p).generate_structured(MESSAGES, Plan)
    assert result.attempts == 2 and result.failures == ["invalid_json"]


# ---------------------------------------------------------------- thinking

async def test_thinking_field_despite_disabled_fails_without_retry() -> None:
    p = ScriptedProvider([resp(thinking="Let me think..."), resp()])
    with pytest.raises(LLMThinkingNotDisabledError):
        await service(p).generate_structured(MESSAGES, Plan)
    assert len(p.calls) == 1


async def test_think_tags_in_content_are_retried_not_stripped() -> None:
    p = ScriptedProvider([resp(f"<think>hmm</think>{VALID}"), resp()])
    result = await service(p).generate_structured(MESSAGES, Plan)
    assert result.attempts == 2
    assert result.thinking_detected == 1 and result.failures == ["thinking_output"]
    assert "<think>" in p.calls[1]["messages"][-1].content  # explicit corrective instruction


async def test_think_tags_exhausting_retries_reports_reason() -> None:
    p = ScriptedProvider([resp(f"<think>x</think>{VALID}")] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Plan)
    assert info.value.reason == "thinking_output" and info.value.attempts == 3


# ---------------------------------------------------------------- context budget

def test_estimate_counts_utf8_bytes() -> None:
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("é" * 3) == 2          # 6 bytes
    assert estimate_tokens("漢字漢字") == 4         # 12 bytes: multi-byte text counts more
    assert estimate_prompt_tokens([ChatMessage("user", "abc")]) == 32 + 8 + 1


async def test_oversized_prompt_rejected_before_any_call() -> None:
    p = ScriptedProvider([resp()])
    huge = [ChatMessage("user", "x" * 12_000)]  # ~4000 tokens by heuristic
    with pytest.raises(LLMContextOverflowError) as info:
        await service(p).generate_structured(huge, Plan)
    assert info.value.reason == "pre_call_budget"
    assert p.calls == []


async def test_budget_uses_the_attempts_own_cap() -> None:
    # ~3.2k heuristic tokens (9000 bytes / 3 + schema instruction + overhead): fits with
    # cap=500 (+64 margin) but not with the default 1024.
    p = ScriptedProvider([resp()])
    prompt = [ChatMessage("user", "x" * 9_000)]
    with pytest.raises(LLMContextOverflowError):
        await service(p).generate_structured(prompt, Plan)
    await service(p).generate_structured(prompt, Plan, max_output_tokens=500)
    assert p.calls[-1]["options"].max_output_tokens == 500


async def test_real_prompt_count_above_budget_discards_output() -> None:
    # Heuristic says it fits, but the provider reports more prompt tokens than allowed.
    p = ScriptedProvider([resp(prompt_tokens=3_500), resp()])
    with pytest.raises(LLMContextOverflowError) as info:
        await service(p).generate_structured(MESSAGES, Plan)
    assert info.value.reason == "prompt_exceeded_budget"
    assert len(p.calls) == 1  # not retried


async def test_observed_count_raises_but_never_lowers_estimate() -> None:
    from proofloom.llm.service import LLMService as S

    svc = service(ScriptedProvider([]))
    msgs = [ChatMessage("user", "x" * 3000)]
    corr = ChatMessage("user", "fix it")
    heuristic = estimate_prompt_tokens(msgs + [corr])
    assert S._estimate(svc, msgs + [corr], corr, observed_prompt_tokens=10) == heuristic
    assert S._estimate(svc, msgs + [corr], corr, observed_prompt_tokens=5000) > heuristic


async def test_retry_shrinks_cap_to_remaining_budget() -> None:
    # Real prompt count 3000 (within the first attempt's budget of 4096-1024-64=3008). The retry
    # adds a correction, so its estimate exceeds 3008 and the cap must shrink to fit.
    first = resp('{"title": "x", "questions": []}', prompt_tokens=3_000)
    p = ScriptedProvider([first, resp(prompt_tokens=3_000)])
    await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=1024)
    retry_cap = p.calls[1]["options"].max_output_tokens
    assert 128 <= retry_cap < 1024
    assert 3_000 + retry_cap + 64 <= 4096


async def test_retry_stops_when_remaining_budget_below_minimum() -> None:
    # Cap 150: first prompt of 3870 tokens is allowed (4096-150-64=3882), but the retry's prompt
    # (3870 + correction) leaves < min_output_tokens (128) of room.
    first = resp('{"title": "x", "questions": []}', prompt_tokens=3_870)
    p = ScriptedProvider([first, resp()])
    with pytest.raises(LLMContextOverflowError) as info:
        await service(p, max_output_tokens=150).generate_structured(MESSAGES, Plan)
    assert info.value.reason == "retry_budget"
    assert len(p.calls) == 1


async def test_near_limit_warning(caplog: pytest.LogCaptureFixture) -> None:
    # 2932 + 1100 = 4032 = num_ctx - margin: at the limit, but the prompt stayed within budget.
    p = ScriptedProvider([resp(prompt_tokens=2_932, completion_tokens=1_100)])
    with caplog.at_level(logging.WARNING, logger="proofloom.llm.service"):
        await service(p, max_output_tokens=1100).generate_structured(MESSAGES, Plan)
    assert any(r.getMessage() == "llm context near limit" for r in caplog.records)


# ---------------------------------------------------------------- truncation

async def test_truncation_doubles_cap_once() -> None:
    p = ScriptedProvider([resp('{"title": "AI ag', done_reason="length"), resp()])
    result = await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=400)
    assert [c["options"].max_output_tokens for c in p.calls] == [400, 800]
    assert result.truncations == 1 and result.failures == ["truncated"]
    assert "cut off" in p.calls[1]["messages"][-1].content


async def test_truncation_doubling_limited_by_context_room() -> None:
    p = ScriptedProvider([resp('{"title', done_reason="length", prompt_tokens=2_000), resp()])
    await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=1500)
    grown = p.calls[1]["options"].max_output_tokens
    assert 1500 < grown < 3000           # grew, but not to 2x
    assert 2_000 + grown + 64 <= 4096    # stays inside the context window


async def test_truncation_without_room_raises_without_call() -> None:
    # Prompt 3020 (allowed: 4096-1000-64=3032); the retry's prompt leaves < 1000 tokens of room,
    # so the cap cannot grow and a retry would be cut off at the same point.
    p = ScriptedProvider([resp('{"title', done_reason="length", prompt_tokens=3_020), resp()])
    with pytest.raises(LLMOutputTruncatedError) as info:
        await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=1000)
    assert info.value.reason == "context_budget"
    assert len(p.calls) == 1


async def test_truncation_retry_skipped_when_it_cannot_meet_deadline() -> None:
    clock = Clock()
    # 50 tokens in 25 s = 2 tok/s, so 800 more tokens need ~400 s, beyond the 300 s deadline.
    slow = resp('{"title', done_reason="length", completion_tokens=50, eval_seconds=25.0)
    p = ScriptedProvider([slow, resp()], clock=clock, seconds_per_call=30)
    with pytest.raises(LLMOutputTruncatedError) as info:
        await service(p, clock).generate_structured(MESSAGES, Plan, max_output_tokens=400)
    assert info.value.reason == "time_budget"
    assert len(p.calls) == 1


async def test_second_truncation_after_doubling_stops() -> None:
    cut = resp('{"title', done_reason="length")
    p = ScriptedProvider([cut, cut, resp()])
    with pytest.raises(LLMOutputTruncatedError) as info:
        await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=300)
    assert info.value.reason == "already_doubled"
    assert len(p.calls) == 2


async def test_truncated_but_valid_output_is_accepted() -> None:
    p = ScriptedProvider([resp(VALID, done_reason="length")])
    result = await service(p).generate_structured(MESSAGES, Plan)
    assert result.attempts == 1 and result.truncations == 0


# ---------------------------------------------------------------- deadline

async def test_read_timeout_clipped_to_remaining_time() -> None:
    clock = Clock()
    bad = resp("nope")
    p = ScriptedProvider([bad, bad, resp()], clock=clock, seconds_per_call=100)
    await service(p, clock).generate_structured(MESSAGES, Plan)
    assert [round(c["timeout"]) for c in p.calls] == [120, 120, 100]


async def test_no_attempt_starts_with_too_little_time() -> None:
    clock = Clock()
    # 300 - 2*146 = 8 s left < min_attempt_seconds (10): the third attempt is not started.
    p = ScriptedProvider([resp("nope")] * 3, clock=clock, seconds_per_call=146)
    with pytest.raises(LLMTimeoutError) as info:
        await service(p, clock).generate_structured(MESSAGES, Plan)
    assert info.value.reason == "deadline"
    assert len(p.calls) == 2


async def test_attempt_allowed_with_exactly_min_seconds_left() -> None:
    clock = Clock()
    p = ScriptedProvider([resp("nope"), resp("nope"), resp()], clock=clock, seconds_per_call=145)
    result = await service(p, clock).generate_structured(MESSAGES, Plan)  # 10 s left: allowed
    assert result.attempts == 3 and round(p.calls[2]["timeout"]) == 10


async def test_clipped_timeout_reported_as_deadline() -> None:
    clock = Clock()
    p = ScriptedProvider([resp("nope"), LLMTimeoutError("slow", reason="read_timeout")],
                         clock=clock, seconds_per_call=250)
    with pytest.raises(LLMTimeoutError) as info:
        await service(p, clock).generate_structured(MESSAGES, Plan)
    assert info.value.reason == "deadline"


# ---------------------------------------------------------------- concurrency

async def test_semaphore_serialises_calls_within_process() -> None:
    p = ScriptedProvider([resp()], delay=0.02)
    svc = LLMService(p, settings(), max_concurrency=1)
    await asyncio.gather(*(svc.generate_structured(MESSAGES, Plan) for _ in range(5)))
    assert len(p.calls) == 5 and p.max_active == 1


async def test_semaphore_allows_configured_concurrency() -> None:
    p = ScriptedProvider([resp()], delay=0.02)
    svc = LLMService(p, settings(), max_concurrency=2)
    await asyncio.gather(*(svc.generate_structured(MESSAGES, Plan) for _ in range(4)))
    assert p.max_active == 2


async def test_health_bypasses_semaphore() -> None:
    p = ScriptedProvider([resp()], delay=0.2)
    svc = LLMService(p, settings(), max_concurrency=1)
    gen = asyncio.create_task(svc.generate_structured(MESSAGES, Plan))
    await asyncio.sleep(0.01)
    health = await asyncio.wait_for(svc.health(), timeout=0.1)  # would time out if queued
    assert health.status is LLMHealthStatus.INSTALLED
    await gen


# ---------------------------------------------------------------- privacy

async def test_logs_never_contain_prompt_or_output(caplog: pytest.LogCaptureFixture) -> None:
    prompt_secret, output_secret = "PROMPT-SECRET-7781", "OUTPUT-SECRET-5512"
    msgs = [ChatMessage("user", f"Research {prompt_secret}")]
    p = ScriptedProvider([
        resp(f'{{"title": "{output_secret}", "questions": []}}'),
        resp(f'{{"title": "{output_secret}", "questions": ["q"]}}'),
    ])
    with caplog.at_level(logging.DEBUG):
        await service(p).generate_structured(msgs, Plan)
    text = "\n".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "llm attempt" in text
    assert prompt_secret not in text and output_secret not in text


async def test_validation_error_does_not_expose_output_in_message() -> None:
    p = ScriptedProvider([resp('{"title": "SECRET-OUT", "questions": []}')] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Plan)
    assert "SECRET-OUT" not in str(info.value)
    assert "SECRET-OUT" not in str(info.value.errors)
    assert "SECRET-OUT" in (info.value.last_output or "")


# ---------------------------------------------------------------- end-to-end with fake Ollama

async def test_service_with_ollama_provider_end_to_end() -> None:
    fake = FakeOllama(chat=[ok("not json"), ok(VALID)])
    provider = OllamaProvider(settings(), transport=fake.transport)
    svc = LLMService(provider, settings())
    result = await svc.generate_structured(MESSAGES, Plan)
    assert result.attempts == 2
    bodies = fake.chat_requests
    assert all(b["think"] is False and b["format"] == Plan.model_json_schema() for b in bodies)
    await svc.aclose()


# ---------------------------------------------------------------- H1: provider counts: diagnostic

async def test_repeated_identical_prompts_with_prompt_cache_v0_40_14() -> None:
    # v0.40.14 reports the full prompt (cached + new) plus the cached part; a cache hit must
    # neither look like an overflow nor change the budget, and is surfaced as a diagnostic.
    sim = PromptCacheSim(VALID)
    svc = LLMService(OllamaProvider(settings(), transport=FakeOllama(chat=sim).transport),
                     settings())
    first = await svc.generate_structured(MESSAGES, Plan)
    second = await svc.generate_structured(MESSAGES, Plan)
    assert first.prompt_tokens == second.prompt_tokens  # full size both times
    assert first.prompt_cached_tokens == 0
    assert second.prompt_cached_tokens == second.prompt_tokens  # whole prompt was cached
    await svc.aclose()


async def test_uncached_only_counts_never_lower_the_budget_estimate() -> None:
    # Fallback counting (cache_n absent): a retry shares the cached prefix, so the reported
    # count is tiny. It must not be mistaken for the prompt size: the retry's budget still
    # comes from the local estimate.
    # Sized so attempt 1 fits with cap 1000 (heuristic ~3018 <= 4096-1000-64) but the retry,
    # one correction longer, does not: the cap MUST shrink. Trusting the tiny count would keep
    # it at 1000 and overflow the window.
    big_user = ChatMessage("user", "x" * 8_500)
    bad = resp('{"title": "x", "questions": []}', prompt_tokens=12)  # "only 12 new tokens"
    p = ScriptedProvider([bad, resp(prompt_tokens=12)])
    await service(p).generate_structured([MESSAGES[0], big_user], Plan, max_output_tokens=1000)
    heuristic = estimate_prompt_tokens(p.calls[1]["messages"])
    s = settings()
    retry_cap = p.calls[1]["options"].max_output_tokens
    assert retry_cap < 1000
    assert retry_cap <= s.num_ctx - heuristic - s.context_safety_margin_tokens


async def test_reported_count_cannot_clear_an_oversized_prompt() -> None:
    # A provider that silently truncated would report a small, in-budget count. The local
    # estimate rejects the prompt before any call, so such a count is never consulted.
    p = ScriptedProvider([resp(prompt_tokens=100)])
    huge = [ChatMessage("system", "rules"), ChatMessage("user", "task " * 3_000)]
    with pytest.raises(LLMContextOverflowError) as info:
        await service(p).generate_structured(huge, Plan)
    assert info.value.reason == "pre_call_budget" and p.calls == []


async def test_high_reported_count_raises_retry_estimate() -> None:
    # Evidence the heuristic under-counted (count above the heuristic) IS used, one way only.
    bad = resp('{"title": "x", "questions": []}', prompt_tokens=2_900)
    p = ScriptedProvider([bad, resp(prompt_tokens=2_900)])
    await service(p).generate_structured(MESSAGES, Plan, max_output_tokens=1000)
    assert p.calls[1]["options"].max_output_tokens <= 4096 - 2_900 - 64


async def test_retry_never_silently_drops_the_task_or_system_prompt() -> None:
    # The retry resends the full original conversation plus one correction; the provider is
    # told to fail rather than truncate (see test_llm_ollama).
    fake = FakeOllama(chat=[ok('{"title": "x", "questions": []}'), ok(VALID)])
    svc = LLMService(OllamaProvider(settings(), transport=fake.transport), settings())
    await svc.generate_structured(MESSAGES, Plan)
    first, retry = fake.chat_requests
    assert retry["messages"][:2] == first["messages"]
    assert retry["messages"][0]["role"] == "system"
    assert retry["messages"][1]["content"] == "Plan research."
    assert all(b["truncate"] is False and b["shift"] is False for b in fake.chat_requests)
    await svc.aclose()


# ---------------------------------------------------------------- M1: wall-clock deadline

class HangingProvider(ScriptedProvider):
    """Ignores timeout_seconds entirely; its first ``hang_calls`` calls never return."""

    def __init__(self, *, hang_calls: int = 1) -> None:
        super().__init__([resp()])
        self.hang_calls = hang_calls
        self.hung = 0

    async def chat(self, messages, *, options, json_schema=None, timeout_seconds=None):  # noqa: ANN001, ANN201
        if self.hung < self.hang_calls:
            self.hung += 1
            await asyncio.Event().wait()
        return await super().chat(messages, options=options, json_schema=json_schema,
                                  timeout_seconds=timeout_seconds)


FAST = {"total_timeout_seconds": 0.4, "min_attempt_seconds": 0.05, "timeout_seconds": 30}
TOLERANCE = 0.35


async def _expect_deadline(coro) -> float:  # noqa: ANN001
    started = time.perf_counter()
    with pytest.raises(LLMTimeoutError) as info:
        await coro
    assert info.value.reason == "deadline"
    return time.perf_counter() - started


async def test_hanging_provider_is_bounded_by_the_deadline() -> None:
    svc = LLMService(HangingProvider(hang_calls=99), settings(**FAST))
    elapsed = await _expect_deadline(svc.generate_structured(MESSAGES, Plan))
    assert elapsed < FAST["total_timeout_seconds"] + TOLERANCE


async def test_hanging_capability_lookup_is_bounded_by_the_deadline() -> None:
    fake = FakeOllama(show=hang, chat=ok(VALID))
    svc = LLMService(OllamaProvider(settings(**FAST), transport=fake.transport), settings(**FAST))
    elapsed = await _expect_deadline(svc.generate_structured(MESSAGES, Plan))
    assert elapsed < FAST["total_timeout_seconds"] + TOLERANCE
    assert "/api/chat" not in fake.paths
    await svc.aclose()


async def test_hanging_chat_endpoint_is_bounded_by_the_deadline() -> None:
    fake = FakeOllama(chat=hang)
    svc = LLMService(OllamaProvider(settings(**FAST), transport=fake.transport), settings(**FAST))
    elapsed = await _expect_deadline(svc.generate_structured(MESSAGES, Plan))
    assert elapsed < FAST["total_timeout_seconds"] + TOLERANCE
    await svc.aclose()


async def test_deadline_while_waiting_for_the_semaphore() -> None:
    # The slot is held for longer than the waiter's whole deadline (held directly, because a
    # holder going through the service is itself bounded by the same deadline).
    p = ScriptedProvider([resp()])
    svc = LLMService(p, settings(**FAST), max_concurrency=1)
    await svc._semaphore.acquire()
    try:
        elapsed = await _expect_deadline(svc.generate_structured(MESSAGES, Plan))
    finally:
        svc._semaphore.release()
    assert elapsed < FAST["total_timeout_seconds"] + TOLERANCE
    assert p.calls == []  # never reached the provider


async def test_timed_out_call_releases_the_semaphore() -> None:
    svc = LLMService(HangingProvider(hang_calls=1), settings(**FAST), max_concurrency=1)
    await _expect_deadline(svc.generate_structured(MESSAGES, Plan))  # hangs, then times out
    # The timed-out call released its slot: the next request runs normally.
    result = await asyncio.wait_for(svc.generate_structured(MESSAGES, Plan), timeout=2)
    assert result.attempts == 1


async def test_cancelled_hung_holder_releases_slot_to_queued_request() -> None:
    # A hung call that is cancelled (e.g. its client disconnected) releases the slot, and a
    # request queued behind it with time left then succeeds instead of inheriting the hang.
    svc = LLMService(HangingProvider(hang_calls=1),
                     settings(total_timeout_seconds=1.0, min_attempt_seconds=0.05,
                              timeout_seconds=30), max_concurrency=1)
    holder = asyncio.create_task(svc.generate_structured(MESSAGES, Plan))
    await asyncio.sleep(0.05)
    waiter = asyncio.create_task(svc.generate_structured(MESSAGES, Plan))
    await asyncio.sleep(0.25)
    holder.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holder
    result = await asyncio.wait_for(waiter, timeout=2)
    assert result.attempts == 1


async def test_provider_timeout_error_unrelated_to_deadline_is_not_relabelled() -> None:
    p = ScriptedProvider([TimeoutError("provider's own"), resp()])
    with pytest.raises(TimeoutError) as info:
        await service(p).generate_structured(MESSAGES, Plan)
    assert not isinstance(info.value, LLMTimeoutError)


# ---------------------------------------------------------------- M4: actionable corrections

async def test_schema_correction_is_actionable_and_schema_derived() -> None:
    p = ScriptedProvider([resp('{"title": "ab", "questions": []}'), resp()])
    await service(p).generate_structured(MESSAGES, Plan)
    text = p.calls[1]["messages"][-1].content
    assert "title must be a string of at least 3 characters" in text
    assert "questions must contain at least 1 item" in text
    assert "Required top-level fields: title, questions." in text
    assert text.endswith("Respond with only the corrected JSON object.")
    assert "previous answer" not in text  # no reference to an answer the model cannot see
    assert '"ab"' not in text


async def test_correction_never_echoes_custom_validator_text() -> None:
    class Checked(BaseModel):
        topic: str

        @field_validator("topic")
        @classmethod
        def _no_secret(cls, v: str) -> str:
            raise ValueError(f"rejected topic {v}")  # echoes the (untrusted) input

    p = ScriptedProvider([resp('{"topic": "SECRET-INPUT-42"}')] * 3)
    with pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Checked)
    for call in p.calls[1:]:
        assert "SECRET-INPUT-42" not in call["messages"][-1].content
        assert "topic has an invalid value" in call["messages"][-1].content
    assert "SECRET-INPUT-42" not in str(info.value.errors)


async def test_literal_correction_lists_allowed_values() -> None:
    class Verdict(BaseModel):
        label: Literal["supported", "refuted"]

    p = ScriptedProvider([resp('{"label": "maybe"}'), resp('{"label": "refuted"}')])
    await service(p).generate_structured(MESSAGES, Verdict)
    text = p.calls[1]["messages"][-1].content
    assert "label must be one of: 'supported' or 'refuted'" in text
    assert "maybe" not in text


async def test_invalid_json_correction_names_the_problem_not_the_content() -> None:
    p = ScriptedProvider([resp('{"title": "PRIVATE-TITLE", "questions": ['), resp()])
    await service(p).generate_structured(MESSAGES, Plan)
    text = p.calls[1]["messages"][-1].content
    assert "not valid JSON" in text and "no Markdown fences" in text
    assert "PRIVATE-TITLE" not in text


async def test_invented_keys_never_reach_corrections_logs_or_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Closed(BaseModel):
        model_config = {"extra": "forbid"}
        a: int

    bad = resp('{"a": 1, "INVENTED-KEY-9": 2}')
    p = ScriptedProvider([bad, bad, bad])
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMOutputValidationError) as info:
        await service(p).generate_structured(MESSAGES, Closed)
    logs = "\n".join(f"{r.getMessage()} {vars(r)}" for r in caplog.records)
    assert "INVENTED-KEY-9" not in logs
    assert "INVENTED-KEY-9" not in str(info.value.errors)
    assert all("INVENTED-KEY-9" not in c["messages"][-1].content for c in p.calls[1:])
    assert {"loc": "<key>", "msg": "is not allowed by the schema; remove it",
            "type": "extra_forbidden"} in info.value.errors


async def test_attempt_log_serialised_as_json_keeps_metrics_and_hides_content() -> None:
    # H3 end to end: the real "llm attempt" record through the production JsonFormatter.
    prompt_secret, output_secret = "PROMPT-SECRET-31", "OUTPUT-SECRET-77"
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect(level=logging.INFO)
    svc_logger = logging.getLogger("proofloom.llm.service")
    previous_level = svc_logger.level
    svc_logger.addHandler(handler)
    svc_logger.setLevel(logging.INFO)
    try:
        p = ScriptedProvider([resp(f'{{"title": "{output_secret}", "questions": ["q"]}}',
                                   prompt_tokens=321, completion_tokens=45)])
        await service(p).generate_structured([ChatMessage("user", prompt_secret)], Plan)
    finally:
        svc_logger.removeHandler(handler)
        svc_logger.setLevel(previous_level)
    line = JsonFormatter().format(next(r for r in records if r.getMessage() == "llm attempt"))
    payload = json.loads(line)
    assert payload["prompt_tokens"] == 321 and payload["completion_tokens"] == 45
    assert isinstance(payload["estimated_prompt_tokens"], int)
    assert prompt_secret not in line and output_secret not in line
