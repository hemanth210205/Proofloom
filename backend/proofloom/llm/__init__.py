"""Provider-neutral LLM layer. Import from here; never import a concrete provider in app code."""

from proofloom.llm.base import LLMProvider
from proofloom.llm.errors import (
    LLMContextOverflowError,
    LLMError,
    LLMErrorInfo,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMOutputValidationError,
    LLMProviderError,
    LLMResourceError,
    LLMThinkingNotDisabledError,
    LLMTimeoutError,
    LLMUnavailableError,
    classify,
    error_summary,
)
from proofloom.llm.types import (
    ChatMessage,
    GenerationOptions,
    LLMHealth,
    LLMHealthStatus,
    LLMResponse,
    StructuredResult,
)

__all__ = [
    "ChatMessage",
    "GenerationOptions",
    "LLMContextOverflowError",
    "LLMError",
    "LLMErrorInfo",
    "LLMHealth",
    "LLMHealthStatus",
    "LLMModelNotFoundError",
    "LLMOutputTruncatedError",
    "LLMOutputValidationError",
    "LLMProvider",
    "LLMProviderError",
    "LLMResourceError",
    "LLMResponse",
    "LLMThinkingNotDisabledError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "StructuredResult",
    "classify",
    "error_summary",
]
