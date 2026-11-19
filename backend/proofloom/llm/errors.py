"""LLM error hierarchy.

Retry policy lives in ``LLMService``. Only output-quality failures (``LLMOutputValidationError``
and its subclass) are ever retried. Everything else surfaces immediately so that callers, such as
LangGraph node retry policies in later phases, decide what to do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LLMError(Exception):
    """Base class for all LLM failures."""

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason


class LLMUnavailableError(LLMError):
    """The provider could not be reached (connection refused, DNS, network)."""


class LLMTimeoutError(LLMError):
    """A read timed out (reason='read_timeout') or the request deadline ran out ('deadline')."""


class LLMModelNotFoundError(LLMError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"Model '{model}' is not installed in the LLM provider "
            f"(for Ollama: `ollama pull {model}`)",
            reason="model_not_found",
        )
        self.model = model


class LLMResourceError(LLMError):
    """The provider lacks resources (e.g. not enough memory to load the model)."""


class LLMProviderError(LLMError):
    """Any other provider-side failure or an unreadable response."""


class LLMContextOverflowError(LLMError):
    """The request does not fit, or did not fit, in the model's context window.

    reason: 'pre_call_budget' | 'retry_budget' | 'provider_error' | 'prompt_exceeded_budget'
    """


class LLMThinkingNotDisabledError(LLMError):
    """Reasoning output was returned although thinking was disabled. Not retryable: the flag is
    not being honoured (provider version or model template issue)."""


class LLMOutputValidationError(LLMError):
    """Structured output stayed invalid after all permitted attempts.

    reason: 'invalid_json' | 'schema_validation' | 'thinking_output' | 'truncated'
    The last raw output is kept on the exception for debugging but is never included in the
    message, repr or logs, because it may contain user or web content.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        attempts: int,
        errors: list[dict[str, Any]] | None = None,
        last_output: str | None = None,
    ) -> None:
        super().__init__(message, reason=reason)
        self.attempts = attempts
        self.errors = errors or []
        self._last_output = last_output

    @property
    def last_output(self) -> str | None:
        return self._last_output

    def __repr__(self) -> str:
        return f"{type(self).__name__}(reason={self.reason!r}, attempts={self.attempts})"


class LLMOutputTruncatedError(LLMOutputValidationError):
    """Output hit the token cap and could not be retried with a larger cap.

    reason: 'context_budget' (no room to grow the cap) | 'time_budget' (the larger attempt would
    miss the deadline) | 'already_doubled' (cut off again after the one permitted doubling) |
    'retries_exhausted'
    """


# ---------------------------------------------------------------------- public classification

@dataclass(frozen=True, slots=True)
class LLMErrorInfo:
    """The public, content-free meaning of an LLM failure.

    ``code`` is a stable contract (HTTP error code, persisted job/task error code); ``message`` is a
    fixed sentence. Neither is ever derived from the exception text, which can contain provider
    output. The HTTP status for each code lives at the API boundary (``core/errors.py``).
    """

    code: str
    retryable: bool
    message: str


_UNAVAILABLE = LLMErrorInfo(
    "llm_unavailable", True, "The language model service is unavailable. Try again later.")
_MODEL_MISSING = LLMErrorInfo(
    "llm_model_not_installed", False, "The configured language model is not installed.")
_BUSY = LLMErrorInfo("llm_busy", True, "The language model service is busy. Try again shortly.")
_RESOURCES = LLMErrorInfo(
    "llm_resources", True, "The language model service lacks the resources to run the model.")
_TIMEOUT = LLMErrorInfo("llm_timeout", True, "The language model did not respond in time.")
_TOO_LARGE = LLMErrorInfo(
    "input_too_large", False, "The input is too large for the language model's context window.")
_BAD_OUTPUT = LLMErrorInfo(
    "llm_bad_output", True, "The language model did not produce a valid response.")
_MISCONFIGURED = LLMErrorInfo(
    "llm_misconfigured", False, "The language model is not configured correctly.")
_SCHEMA_REJECTED = LLMErrorInfo(
    "llm_schema_rejected", False, "The language model rejected the requested output format.")
_PROVIDER = LLMErrorInfo(
    "llm_provider_error", True, "The language model service returned an error.")
_GENERIC = LLMErrorInfo("llm_error", False, "The language model request failed.")


def classify(exc: LLMError) -> LLMErrorInfo:
    """Map an LLM error to its public meaning. Most specific checks first."""
    if isinstance(exc, LLMUnavailableError):
        return _UNAVAILABLE
    if isinstance(exc, LLMModelNotFoundError):
        return _MODEL_MISSING
    if isinstance(exc, LLMResourceError):
        return _BUSY if exc.reason == "busy" else _RESOURCES
    if isinstance(exc, LLMTimeoutError):
        return _TIMEOUT
    if isinstance(exc, LLMContextOverflowError):
        return _TOO_LARGE
    if isinstance(exc, LLMOutputValidationError):  # includes LLMOutputTruncatedError
        return _BAD_OUTPUT
    if isinstance(exc, LLMThinkingNotDisabledError):
        return _MISCONFIGURED
    if isinstance(exc, LLMProviderError):
        return _SCHEMA_REJECTED if exc.reason == "schema_rejected" else _PROVIDER
    return _GENERIC


def error_summary(exc: LLMError) -> dict[str, Any]:
    """``{code, reason, retryable}``: the only form in which an LLM error is returned over HTTP or
    persisted (job/task/agent-run ``error`` columns). ``reason`` is set by our own code (e.g.
    ``deadline``, ``busy``, ``http_500``), never provider text."""
    info = classify(exc)
    return {"code": info.code, "reason": exc.reason, "retryable": info.retryable}
