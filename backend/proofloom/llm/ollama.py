"""Ollama provider over plain httpx (no SDK).

This is the only module that knows Ollama's HTTP API. Endpoints used:

* ``POST /api/chat``   generation (non-streaming), with ``format`` = JSON schema, ``think``,
  ``truncate: false`` and ``shift: false``
* ``POST /api/show``   model metadata, used once to learn whether the model supports
  ``think``. Reads metadata only and does not load the model.
* ``GET /api/version``, ``GET /api/tags``, ``GET /api/ps``   health. None of these load a model.

Behaviour verified against the Ollama v0.40.14 source (see docs/development.md, "Ollama
v0.40.14 behaviour"):

* By default Ollama silently fits an oversized chat into ``num_ctx``: it drops the oldest
  non-system messages (``server/prompt.go`` ``chatPrompt``), which on a retry is the original
  user task, and with context shift enabled it then cuts tokens after the first ``num_keep``
  (default 4) tokens (``llm/llama_server.go`` ``completionPromptForRequest``). Every request
  therefore sends ``truncate: false`` and ``shift: false`` so an oversized prompt fails with an
  error instead of silently losing the task or the system instructions.
* ``shift`` is a model-LOAD setting (``server/sched.go`` ``needsReload``): a request whose
  ``shift`` differs from the loaded runner's forces a reload. Other clients using the default
  (``shift`` true, e.g. ``ollama run``) alternating with this backend cause reloads.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any

import httpx

from proofloom.core.config import LLMSettings
from proofloom.llm.errors import (
    LLMContextOverflowError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMResourceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from proofloom.llm.types import (
    ChatMessage,
    GenerationOptions,
    LLMHealth,
    LLMHealthStatus,
    LLMResponse,
)

logger = logging.getLogger(__name__)

_WRITE_TIMEOUT_SECONDS = 10.0
_POOL_TIMEOUT_SECONDS = 5.0
_MAX_ERROR_TEXT = 200

# Error texts of Ollama v0.40.14 (lower-cased substrings). Matching runs on the FULL error
# text; only the message kept on the exception is shortened.
_CONTEXT_ERROR_MARKERS = (
    # llm/llama_server.go promptTooLongMessage (prompt > num_ctx with truncate/shift off)
    "prompt is longer than the context length",
    # llm/llama_server.go normalizeEmbeddingError + routes.go embed paths
    "exceeds the context length",
    "exceeds maximum context length",
    # Substrings Ollama itself uses to classify llama-server context-limit errors
    # (llm/llama_server.go isEmbeddingInputLimitError)
    "exceeds the available context",
    "context size",
)
# llm/status.go outOfMemorySubstrings, plus the runner-crash message of llm/llama_server.go
# ("model runner has unexpectedly stopped, this may be due to resource limitations ...").
_RESOURCE_ERROR_MARKERS = (
    "out of memory",
    "out of device memory",
    "cudamalloc failed",
    "hipmalloc failed",
    "failed to allocate",
    "allocation failed",
    "not enough memory",
    "insufficient memory",
    "vk_error_out_of_device_memory",
    "erroroutofmemory",
    "failed to reserve graph",
    "resource limitations",
)
# server/sched.go ErrMaxQueue (HTTP 503)
_BUSY_MARKER = "server busy"
# "invalid format: ..." (llm/llama_server.go) and llama.cpp's "JSON schema conversion
# failed: ..." / "JSON schema error at ..." (common/json-schema*.cpp, b11963), passed through.
_SCHEMA_ERROR_MARKERS = ("invalid format", "json schema", "grammar")


def _normalise_model_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def _seconds(ns: Any) -> float | None:
    return ns / 1e9 if isinstance(ns, int | float) and not isinstance(ns, bool) else None


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _model_names(payload: Any) -> set[str] | None:
    """Model names in a /api/tags or /api/ps body; ``None`` if the body is malformed.

    Tolerates (skips) individual malformed entries; only a body without a ``models`` list
    counts as malformed.
    """
    if not isinstance(payload, dict):
        return None
    models = payload.get("models")
    if not isinstance(models, list):
        return None
    names: set[str] = set()
    for entry in models:
        if not isinstance(entry, dict):
            continue
        for key in ("name", "model"):
            value = entry.get(key)
            if isinstance(value, str) and value:
                names.add(_normalise_model_name(value))
    return names


class OllamaProvider:
    name = "ollama"

    def __init__(
        self, settings: LLMSettings, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.settings = settings
        self.model = settings.chat_model
        self._client = httpx.AsyncClient(
            base_url=settings.base_url,
            timeout=self._timeout(settings.timeout_seconds),
            transport=transport,
            # A local provider must never be routed through HTTP(S)_PROXY / ALL_PROXY from the
            # environment: that would send prompts and outputs off the machine.
            trust_env=False,
        )
        self._supports_thinking: bool | None = None
        self._capability_lock = asyncio.Lock()

    def _timeout(self, read_seconds: float) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=read_seconds,
            write=_WRITE_TIMEOUT_SECONDS,
            pool=_POOL_TIMEOUT_SECONDS,
        )

    # ------------------------------------------------------------------ requests

    async def _post(
        self, path: str, payload: dict[str, Any], read_timeout: float
    ) -> httpx.Response:
        try:
            return await self._client.post(
                path, json=payload, timeout=self._timeout(read_timeout)
            )
        except httpx.ConnectTimeout as exc:  # subclass of TimeoutException: check first
            raise LLMUnavailableError("Could not connect to Ollama (connect timeout)",
                                      reason="connect_timeout") from exc
        except httpx.ConnectError as exc:
            raise LLMUnavailableError("Could not connect to Ollama",
                                      reason="connect_error") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama did not respond within {read_timeout:.0f}s",
                                  reason="read_timeout") from exc
        except httpx.TransportError as exc:  # connection dropped mid-response, protocol error
            raise LLMProviderError(f"Transport error talking to Ollama: {type(exc).__name__}",
                                   reason="transport") from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        try:
            body = response.json()
            text = str(body.get("error", "")) if isinstance(body, dict) else ""
        except ValueError:
            text = response.text
        lowered = text.lower()  # classify on the full text ...
        short = text[:_MAX_ERROR_TEXT]  # ... but keep only a bounded excerpt on the exception
        if status == 404:
            raise LLMModelNotFoundError(self.model)
        if status == 413 or any(marker in lowered for marker in _CONTEXT_ERROR_MARKERS):
            raise LLMContextOverflowError(f"Ollama rejected the request: {short}",
                                          reason="provider_error")
        if status == 503 and _BUSY_MARKER in lowered:
            raise LLMResourceError(f"Ollama is busy: {short}", reason="busy")
        if any(marker in lowered for marker in _RESOURCE_ERROR_MARKERS):
            raise LLMResourceError(f"Ollama lacks resources: {short}", reason="resources")
        if any(marker in lowered for marker in _SCHEMA_ERROR_MARKERS):
            raise LLMProviderError(f"Ollama rejected the output schema: {short}",
                                   reason="schema_rejected")
        raise LLMProviderError(f"Ollama returned HTTP {status}: {short}",
                               reason=f"http_{status}")

    # ------------------------------------------------------------------ capabilities

    async def supports_thinking(self) -> bool:
        """Whether the model accepts the ``think`` flag. Looked up once, then cached."""
        if self._supports_thinking is not None:
            return self._supports_thinking
        async with self._capability_lock:
            if self._supports_thinking is None:
                response = await self._post(
                    "/api/show", {"model": self.model}, self.settings.health_timeout_seconds
                )
                self._raise_for_status(response)
                try:
                    body = response.json()
                except ValueError as exc:
                    raise LLMProviderError("Unreadable /api/show response",
                                           reason="bad_response") from exc
                capabilities = body.get("capabilities") if isinstance(body, dict) else None
                self._supports_thinking = (
                    isinstance(capabilities, list) and "thinking" in capabilities
                )
        return self._supports_thinking

    # ------------------------------------------------------------------ chat

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        options: GenerationOptions,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        model_options: dict[str, Any] = {
            "temperature": options.temperature,
            "num_ctx": options.num_ctx,
            "num_predict": options.max_output_tokens,
        }
        if options.seed is not None:
            model_options["seed"] = options.seed
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "keep_alive": self.settings.keep_alive,
            "options": model_options,
            # Never let Ollama silently drop messages or tokens to fit num_ctx (module docstring).
            "truncate": False,
            "shift": False,
        }
        if json_schema is not None:
            payload["format"] = json_schema
        # Some Ollama versions reject `think` for models without the capability, so it is only
        # sent when the model advertises support. Without the capability there is nothing to
        # disable.
        if await self.supports_thinking():
            payload["think"] = options.think

        response = await self._post(
            "/api/chat", payload, timeout_seconds or self.settings.timeout_seconds
        )
        self._raise_for_status(response)
        try:
            data = response.json()
            message = data["message"]
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError("content is not a string")
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMProviderError("Unreadable /api/chat response", reason="bad_response") from exc

        thinking = message.get("thinking")
        return LLMResponse(
            content=content,
            model=str(data.get("model", self.model)),
            done_reason=data.get("done_reason"),
            thinking=thinking if isinstance(thinking, str) and thinking else None,
            # v0.40.14: prompt_eval_count = cached + newly evaluated tokens of the prompt as
            # Ollama finally rendered it; prompt_eval_cached_count = the cached part. Both are
            # diagnostics (see LLMResponse.prompt_tokens).
            prompt_tokens=_count(data.get("prompt_eval_count")),
            prompt_cached_tokens=_count(data.get("prompt_eval_cached_count")),
            completion_tokens=_count(data.get("eval_count")),
            total_seconds=_seconds(data.get("total_duration")),
            load_seconds=_seconds(data.get("load_duration")),
            prompt_eval_seconds=_seconds(data.get("prompt_eval_duration")),
            eval_seconds=_seconds(data.get("eval_duration")),
        )

    # ------------------------------------------------------------------ health

    async def _get_json(self, path: str) -> Any:
        response = await self._client.get(
            path, timeout=self._timeout(self.settings.health_timeout_seconds)
        )
        response.raise_for_status()
        return response.json()

    def _health(self, status: LLMHealthStatus, installed: bool | None, loaded: bool | None,
                version: str | None) -> LLMHealth:
        return LLMHealth(status=status, provider=self.name, model=self.model,
                         installed=installed, loaded=loaded, version=version)

    async def health(self) -> LLMHealth:
        """Report availability without loading the model. Never raises.

        version → reachable; tags → installed; ps → loaded. Malformed bodies degrade the
        answer (unavailable / loaded unknown) instead of raising, because application startup
        and /health/llm depend on this never failing.
        """
        try:
            return await self._check_health()
        except Exception as exc:  # last resort; CancelledError (BaseException) still propagates
            logger.warning("llm health: unexpected failure", extra={"error": type(exc).__name__})
            return self._health(LLMHealthStatus.UNAVAILABLE, None, None, None)

    async def _check_health(self) -> LLMHealth:
        try:
            version_body = await self._get_json("/api/version")
            tags = await self._get_json("/api/tags")
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("llm health: ollama unreachable", extra={"error": type(exc).__name__})
            return self._health(LLMHealthStatus.UNAVAILABLE, None, None, None)

        raw_version = version_body.get("version") if isinstance(version_body, dict) else None
        version = raw_version if isinstance(raw_version, str) and raw_version else None

        installed_names = _model_names(tags)
        if installed_names is None:
            logger.warning("llm health: malformed /api/tags response")
            return self._health(LLMHealthStatus.UNAVAILABLE, None, None, version)

        wanted = _normalise_model_name(self.model)
        if wanted not in installed_names:
            logger.warning("llm health: model not installed", extra={"model": self.model})
            return self._health(LLMHealthStatus.MODEL_NOT_INSTALLED, False, False, version)

        try:
            running_names = _model_names(await self._get_json("/api/ps"))
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("llm health: /api/ps failed", extra={"error": type(exc).__name__})
            running_names = None
        if running_names is None:
            return self._health(LLMHealthStatus.INSTALLED, True, None, version)

        loaded = wanted in running_names
        status = LLMHealthStatus.LOADED if loaded else LLMHealthStatus.INSTALLED
        return self._health(status, True, loaded, version)

    async def aclose(self) -> None:
        await self._client.aclose()
