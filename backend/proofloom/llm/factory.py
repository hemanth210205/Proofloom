"""Builds the configured provider. Adding a provider = one module + one entry here."""

from __future__ import annotations

from collections.abc import Callable

from proofloom.core.config import LLMSettings, Settings
from proofloom.llm.base import LLMProvider
from proofloom.llm.service import LLMService


def _ollama(settings: LLMSettings) -> LLMProvider:
    from proofloom.llm.ollama import OllamaProvider

    return OllamaProvider(settings)


def _gemini(settings: LLMSettings) -> LLMProvider:
    from proofloom.llm.gemini import GeminiProvider

    return GeminiProvider(settings)


PROVIDERS: dict[str, Callable[[LLMSettings], LLMProvider]] = {
    "ollama": _ollama,
    "gemini": _gemini,
}


def create_provider(settings: LLMSettings) -> LLMProvider:
    try:
        builder = PROVIDERS[settings.provider]
    except KeyError:
        raise ValueError(
            f"Unknown LLM provider {settings.provider!r}; expected one of {sorted(PROVIDERS)}"
        ) from None
    return builder(settings)


def create_llm_service(settings: Settings) -> LLMService:
    return LLMService(
        create_provider(settings.llm),
        settings.llm,
        max_concurrency=settings.limits.max_concurrent_llm_calls,
    )
