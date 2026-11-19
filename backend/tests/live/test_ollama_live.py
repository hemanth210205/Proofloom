"""Live tests against the real local Ollama model. OPT-IN ONLY: `pytest -m live`.

These LOAD the model (~2 GB RAM for qwen3:1.7b at 4096 context). They are deselected by default
(see pyproject addopts) and must only be run deliberately, after checking free RAM.

ORDER MATTERS. pytest runs tests in file order: the cold-state health test is first, because
every later test loads the model (kept for keep_alive). It skips unless no model is loaded.
"""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, Field

from proofloom.core.config import Settings
from proofloom.llm import ChatMessage, GenerationOptions, LLMContextOverflowError, LLMHealthStatus
from proofloom.llm.factory import create_llm_service
from proofloom.llm.service import estimate_prompt_tokens, with_schema_instruction

pytestmark = pytest.mark.live


class Capital(BaseModel):
    country: str = Field(min_length=2)
    capital: str = Field(min_length=2)
    confidence: float = Field(ge=0, le=1)


class Stance(StrEnum):
    SUPPORTS = "supports"
    REFUTES = "refutes"


class Source(BaseModel):
    name: str = Field(min_length=2)
    stance: Stance
    note: str | None = None


class Verdict(BaseModel):
    label: Literal["supported", "refuted", "unclear"]
    confidence: float = Field(ge=0, le=1)
    sources: list[Source] = Field(min_length=1, max_length=3)


MESSAGES = [
    ChatMessage("system", "You extract facts. Be accurate and brief."),
    ChatMessage("user", "What is the capital of France? Give your confidence from 0 to 1."),
]


async def _loaded_models(base_url: str) -> list[str]:
    async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=5) as raw:
        return [m["name"] for m in (await raw.get("/api/ps")).json()["models"]]


@pytest.fixture
async def llm():  # noqa: ANN201
    settings = Settings()  # real .env: base URL and model
    svc = create_llm_service(settings)
    health = await svc.health()
    if not health.status.usable:
        pytest.fail(f"Ollama not usable for live test: {health.status.value}")
    yield svc
    await svc.aclose()


async def test_live_00_health_does_not_load_model_from_cold_state() -> None:
    """Must run FIRST. Meaningful only from a cold state, so it skips otherwise."""
    settings = Settings()
    before = await _loaded_models(settings.llm.base_url)
    if before:
        pytest.skip(f"not a cold state (loaded: {before}); unload models and rerun first")
    svc = create_llm_service(settings)
    try:
        health = await svc.health()
    finally:
        await svc.aclose()
    assert health.status is LLMHealthStatus.INSTALLED  # installed, and NOT loaded
    assert await _loaded_models(settings.llm.base_url) == []


async def test_live_structured_generation(llm, record_property) -> None:  # noqa: ANN001
    started = time.perf_counter()
    result = await llm.generate_structured(MESSAGES, Capital, max_output_tokens=128)
    elapsed = time.perf_counter() - started

    assert result.value.capital.lower() == "paris"
    assert result.thinking_detected == 0

    sent = with_schema_instruction(MESSAGES, Capital.model_json_schema())
    estimate = estimate_prompt_tokens(sent)
    for key, value in {"attempts": result.attempts, "seconds": round(elapsed, 1),
                       "prompt_tokens_reported_total": result.prompt_tokens,
                       "prompt_cached_tokens_total": result.prompt_cached_tokens,
                       "prompt_tokens_estimate_first_attempt": estimate,
                       "completion_tokens_total": result.completion_tokens}.items():
        record_property(key, value)
    print(f"\nlive: attempts={result.attempts} seconds={elapsed:.1f} "  # noqa: T201
          f"prompt_reported={result.prompt_tokens} cached={result.prompt_cached_tokens} "
          f"prompt_estimate={estimate} completion={result.completion_tokens} "
          f"failures={result.failures}")
    # Diagnostic comparison only (the reported count is not a reliable bound): the heuristic
    # is expected to over-estimate this English prompt.
    if result.attempts == 1 and result.prompt_tokens:
        assert estimate >= result.prompt_tokens


async def test_live_identical_prompts_report_cache_semantics(llm, record_property) -> None:  # noqa: ANN001
    """H1: verify prompt_eval_count semantics on this machine. Source (v0.40.14) says the count
    is cached + new tokens with the cached part reported separately."""
    options = GenerationOptions(temperature=0.0, max_output_tokens=32, num_ctx=llm.settings.num_ctx)
    first = await llm.provider.chat(MESSAGES, options=options)
    second = await llm.provider.chat(MESSAGES, options=options)
    record_property("first", (first.prompt_tokens, first.prompt_cached_tokens))
    record_property("second", (second.prompt_tokens, second.prompt_cached_tokens))
    print(f"\nlive cache: first={first.prompt_tokens}/{first.prompt_cached_tokens} "  # noqa: T201
          f"second={second.prompt_tokens}/{second.prompt_cached_tokens}")
    assert first.prompt_tokens and second.prompt_tokens
    assert second.prompt_tokens == first.prompt_tokens  # full size even on a cache hit
    assert (second.prompt_cached_tokens or 0) > 0


async def test_live_nested_schema_is_accepted(llm) -> None:  # noqa: ANN001
    """H4: $defs/$ref, enum, Literal, Optional and a list of objects through Ollama's format."""
    messages = [
        ChatMessage("system", "You assess claims using well-known facts."),
        ChatMessage("user", "Claim: water boils at 100 degrees Celsius at sea level. Give a "
                            "verdict and one or two supporting sources by name."),
    ]
    result = await llm.generate_structured(messages, Verdict, max_output_tokens=256)
    assert 1 <= len(result.value.sources) <= 3
    print(f"\nlive nested: attempts={result.attempts} failures={result.failures}")  # noqa: T201


async def test_live_oversized_prompt_is_rejected_not_truncated(llm) -> None:  # noqa: ANN001
    """H1/M7: with truncate/shift off, a prompt over num_ctx must fail with HTTP 400, never be
    silently cut. Calls the provider directly (the service would reject it before sending)."""
    options = GenerationOptions(temperature=0.0, max_output_tokens=16, num_ctx=llm.settings.num_ctx)
    huge = [ChatMessage("system", "Answer briefly."),
            ChatMessage("user", "word " * (llm.settings.num_ctx * 2))]
    with pytest.raises(LLMContextOverflowError) as info:
        await llm.provider.chat(huge, options=options)
    assert info.value.reason == "provider_error"


async def test_live_model_reported_loaded_after_call(llm) -> None:  # noqa: ANN001
    await llm.generate_structured(MESSAGES, Capital, max_output_tokens=128)
    health = await llm.health()
    assert health.status is LLMHealthStatus.LOADED
