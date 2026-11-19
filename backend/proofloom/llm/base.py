"""The provider interface. Application code depends on this, never on a concrete provider."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from proofloom.llm.types import ChatMessage, GenerationOptions, LLMHealth, LLMResponse


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        options: GenerationOptions,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """One non-streaming chat completion.

        ``json_schema`` constrains the output to that schema when the provider supports it.
        ``timeout_seconds`` overrides the read timeout for this call (the service passes the
        smaller of the per-call timeout and the time left before its deadline).

        Raises ``LLMUnavailableError``, ``LLMTimeoutError``, ``LLMModelNotFoundError``,
        ``LLMResourceError``, ``LLMContextOverflowError`` or ``LLMProviderError``.
        """
        ...

    async def health(self) -> LLMHealth:
        """Report availability WITHOUT loading the model. Never raises."""
        ...

    async def aclose(self) -> None: ...
