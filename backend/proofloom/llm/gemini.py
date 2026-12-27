"""Gemini API provider over plain httpx (no SDK)."""

from __future__ import annotations

import logging
import time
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

_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
_OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"
_WRITE_TIMEOUT_SECONDS = 10.0
_POOL_TIMEOUT_SECONDS = 5.0
_MAX_ERROR_TEXT = 200
_CONTEXT_MARKERS = ("exceeds the maximum number of tokens", "token count", "context length")
# Nested length/cardinality bounds blow up Gemini's grammar state machine (HTTP 400
# INVALID_ARGUMENT); Pydantic still enforces every bound locally after decoding.
_GEMINI_DROP_SCHEMA_KEYS = frozenset({"minItems", "maxItems", "minLength", "maxLength"})


def _simplify_schema_for_gemini(node: Any) -> Any:
    if isinstance(node, list):
        return [_simplify_schema_for_gemini(item) for item in node]
    if isinstance(node, dict):
        return {
            k: _simplify_schema_for_gemini(v)
            for k, v in node.items()
            if k not in _GEMINI_DROP_SCHEMA_KEYS
        }
    return node


def _finish_reason(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    upper = raw.upper()
    if upper == "MAX_TOKENS":
        return "length"
    if upper == "STOP":
        return "stop"
    return raw.lower()


def _error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                return err["message"][:_MAX_ERROR_TEXT]
    except ValueError:
        pass
    return (response.text or f"HTTP {response.status_code}")[:_MAX_ERROR_TEXT]


class GeminiProvider:
    """Google Gemini Generative Language API provider (v1beta REST)."""

    name = "gemini"

    def __init__(
        self,
        settings: LLMSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.model = settings.chat_model
        configured = settings.base_url.rstrip("/")
        self.base_url = (
            _DEFAULT_GEMINI_BASE_URL if configured == _OLLAMA_DEFAULT_URL else configured
        )
        self._api_key = settings.api_key.get_secret_value() if settings.api_key else None
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            timeout=httpx.Timeout(
                connect=settings.connect_timeout_seconds,
                read=settings.timeout_seconds,
                write=_WRITE_TIMEOUT_SECONDS,
                pool=_POOL_TIMEOUT_SECONDS,
            ),
        )

    def _headers(self) -> dict[str, str]:
        if not self._api_key:
            raise LLMUnavailableError("Gemini API key is not configured (PL_LLM__API_KEY)")
        return {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        options: GenerationOptions,
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        system_parts = [{"text": m.content} for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        gen_config: dict[str, Any] = {
            "temperature": options.temperature,
            "maxOutputTokens": options.max_output_tokens,
        }
        if options.seed is not None:
            gen_config["seed"] = options.seed
        if json_schema is not None:
            gen_config["responseMimeType"] = "application/json"
            gen_config["responseJsonSchema"] = _simplify_schema_for_gemini(json_schema)

        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_config}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        read_timeout = (
            min(self.settings.timeout_seconds, timeout_seconds)
            if timeout_seconds is not None
            else self.settings.timeout_seconds
        )
        timeout = httpx.Timeout(
            connect=self.settings.connect_timeout_seconds,
            read=max(0.1, read_timeout),
            write=_WRITE_TIMEOUT_SECONDS,
            pool=_POOL_TIMEOUT_SECONDS,
        )
        started = time.monotonic()
        try:
            resp = await self._client.post(
                f"/v1beta/models/{self.model}:generateContent",
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError("Gemini request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError("Gemini request failed") from exc

        elapsed = time.monotonic() - started
        if resp.status_code != 200:
            msg = _error_message(resp)
            if resp.status_code in (401, 403):
                raise LLMUnavailableError(f"Gemini authentication failed: {msg}")
            if resp.status_code == 404:
                raise LLMModelNotFoundError(f"Gemini model not found: {self.model}")
            if resp.status_code in (429, 503):
                raise LLMResourceError(f"Gemini rate/resource limit: {msg}")
            if resp.status_code == 400 and any(m in msg.lower() for m in _CONTEXT_MARKERS):
                raise LLMContextOverflowError(msg)
            raise LLMProviderError(f"Gemini HTTP {resp.status_code}: {msg}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMProviderError("Gemini returned invalid JSON") from exc

        candidates = data.get("candidates") if isinstance(data, dict) else None
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(candidates[0], dict)
        ):
            raise LLMProviderError("Gemini returned no candidates")

        cand = candidates[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        prompt_tokens = usage.get("promptTokenCount")
        completion_tokens = usage.get("candidatesTokenCount")
        return LLMResponse(
            content=text,
            model=self.model,
            done_reason=_finish_reason(cand.get("finishReason")),
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            total_seconds=elapsed,
        )

    async def health(self) -> LLMHealth:
        if not self._api_key:
            return LLMHealth(
                status=LLMHealthStatus.UNAVAILABLE,
                provider=self.name,
                model=self.model,
                installed=False,
                loaded=False,
                version=None,
            )
        try:
            resp = await self._client.get(
                f"/v1beta/models/{self.model}",
                headers={"x-goog-api-key": self._api_key},
                timeout=httpx.Timeout(connect=3.0, read=5.0, write=5.0, pool=5.0),
            )
        except httpx.HTTPError:
            return LLMHealth(
                status=LLMHealthStatus.UNAVAILABLE,
                provider=self.name,
                model=self.model,
                installed=None,
                loaded=None,
                version=None,
            )
        if resp.status_code == 200:
            return LLMHealth(
                status=LLMHealthStatus.INSTALLED,
                provider=self.name,
                model=self.model,
                installed=True,
                loaded=True,
                version="v1beta",
            )
        if resp.status_code == 404:
            return LLMHealth(
                status=LLMHealthStatus.MODEL_NOT_INSTALLED,
                provider=self.name,
                model=self.model,
                installed=False,
                loaded=False,
                version="v1beta",
            )
        return LLMHealth(
            status=LLMHealthStatus.UNAVAILABLE,
            provider=self.name,
            model=self.model,
            installed=None,
            loaded=None,
            version=None,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
