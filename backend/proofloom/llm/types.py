"""Provider-neutral data types for LLM calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    temperature: float
    max_output_tokens: int
    num_ctx: int
    seed: int | None = None
    # Structured tasks always run with thinking disabled.
    think: bool = False


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: str
    model: str
    done_reason: str | None = None
    # Reasoning text returned in a separate field by providers that support it. Must be empty
    # when thinking was disabled; the service treats anything else as an error.
    thinking: str | None = None
    # DIAGNOSTIC ONLY. The provider's own count of the prompt it actually evaluated. It is not
    # proof of the full prompt size: a provider may count only uncached tokens, and it counts
    # the prompt *after* any provider-side truncation, so it is not an upper bound either. The
    # service's local estimate is the context-budget safeguard; this value can only add evidence
    # of an overflow (a count above the budget), never clear one.
    prompt_tokens: int | None = None
    # Of ``prompt_tokens``, how many were served from the provider's prompt cache, if reported.
    prompt_cached_tokens: int | None = None
    completion_tokens: int | None = None
    total_seconds: float | None = None
    load_seconds: float | None = None
    prompt_eval_seconds: float | None = None
    eval_seconds: float | None = None

    @property
    def truncated(self) -> bool:
        """Generation stopped because it hit the output-token cap."""
        return self.done_reason == "length"

    @property
    def tokens_per_second(self) -> float | None:
        if self.completion_tokens and self.eval_seconds and self.eval_seconds > 0:
            return self.completion_tokens / self.eval_seconds
        return None


class LLMHealthStatus(StrEnum):
    UNAVAILABLE = "unavailable"                  # service unreachable
    MODEL_NOT_INSTALLED = "model_not_installed"  # reachable, configured model absent
    INSTALLED = "installed"                      # usable; first call pays model load time
    LOADED = "loaded"                            # model resident in memory

    @property
    def usable(self) -> bool:
        return self in (LLMHealthStatus.INSTALLED, LLMHealthStatus.LOADED)


@dataclass(frozen=True, slots=True)
class LLMHealth:
    status: LLMHealthStatus
    provider: str
    model: str
    installed: bool | None
    loaded: bool | None
    version: str | None


@dataclass(slots=True)
class StructuredResult[T]:
    value: T
    attempts: int
    # Sums of the provider-reported counts over all attempts (diagnostic, see LLMResponse).
    prompt_tokens: int = 0
    prompt_cached_tokens: int = 0
    completion_tokens: int = 0
    duration_seconds: float = 0.0
    truncations: int = 0
    thinking_detected: int = 0
    failures: list[str] = field(default_factory=list)  # failure reasons of earlier attempts
