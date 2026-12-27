"""GeminiProvider unit tests (offline via httpx.MockTransport)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from proofloom.core.config import LLMSettings
from proofloom.llm.errors import (
    LLMContextOverflowError,
    LLMModelNotFoundError,
    LLMResourceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from proofloom.llm.factory import create_provider
from proofloom.llm.gemini import GeminiProvider
from proofloom.llm.types import ChatMessage, GenerationOptions, LLMHealthStatus


def _settings(**overrides: Any) -> LLMSettings:
    base: dict[str, Any] = {
        "provider": "gemini",
        "chat_model": "gemini-2.5-flash",
        "api_key": SecretStr("test-gemini-key"),
    }
    base.update(overrides)
    return LLMSettings(**base)


def _opts() -> GenerationOptions:
    return GenerationOptions(temperature=0.2, max_output_tokens=512, num_ctx=4096)


async def test_gemini_structured_chat_and_factory() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={
            "candidates": [{
                "content": {"parts": [{"text": '{"answer": 42}'}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5},
        })

    assert isinstance(create_provider(_settings()), GeminiProvider)
    p = GeminiProvider(_settings(), transport=httpx.MockTransport(handler))
    resp = await p.chat(
        [ChatMessage("system", "Be concise."), ChatMessage("user", "What is 6*7?")],
        options=_opts(),
        json_schema={"type": "object", "properties": {"answer": {"type": "integer"}}},
    )
    await p.aclose()

    assert resp.content == '{"answer": 42}'
    assert resp.done_reason == "stop" and not resp.truncated
    assert resp.prompt_tokens == 12 and resp.completion_tokens == 5
    (req,) = seen
    assert req.url.path == "/v1beta/models/gemini-2.5-flash:generateContent"
    assert req.headers["x-goog-api-key"] == "test-gemini-key"
    body = json.loads(req.content)
    assert body["systemInstruction"]["parts"][0]["text"] == "Be concise."
    assert body["generationConfig"]["responseMimeType"] == "application/json"


async def test_gemini_truncation_maps_max_tokens() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "{partial"}]},
                           "finishReason": "MAX_TOKENS"}],
        })

    p = GeminiProvider(_settings(), transport=httpx.MockTransport(handler))
    resp = await p.chat([ChatMessage("user", "hi")], options=_opts())
    await p.aclose()
    assert resp.done_reason == "length" and resp.truncated


@pytest.mark.parametrize(("status", "body", "exc_type"), [
    (401, {"error": {"message": "bad key"}}, LLMUnavailableError),
    (404, {"error": {"message": "not found"}}, LLMModelNotFoundError),
    (429, {"error": {"message": "quota"}}, LLMResourceError),
    (400, {"error": {"message": "Input token count exceeds the maximum number of tokens"}},
     LLMContextOverflowError),
])
async def test_gemini_error_mapping(status: int, body: dict[str, Any], exc_type: type) -> None:
    p = GeminiProvider(_settings(), transport=httpx.MockTransport(
        lambda _r: httpx.Response(status, json=body)))
    with pytest.raises(exc_type):
        await p.chat([ChatMessage("user", "hi")], options=_opts())
    await p.aclose()


async def test_gemini_timeout_mapping() -> None:
    def handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    p = GeminiProvider(_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMTimeoutError):
        await p.chat([ChatMessage("user", "hi")], options=_opts())
    await p.aclose()


async def test_gemini_health_states() -> None:
    p_no_key = GeminiProvider(_settings(api_key=None))
    h0 = await p_no_key.health()
    await p_no_key.aclose()
    assert h0.status is LLMHealthStatus.UNAVAILABLE

    p_ok = GeminiProvider(_settings(), transport=httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"name": "models/gemini-2.5-flash"})))
    h1 = await p_ok.health()
    await p_ok.aclose()
    assert h1.status is LLMHealthStatus.INSTALLED and h1.status.usable

    p_missing = GeminiProvider(_settings(), transport=httpx.MockTransport(
        lambda _r: httpx.Response(404, json={"error": {"message": "missing"}})))
    h2 = await p_missing.health()
    await p_missing.aclose()
    assert h2.status is LLMHealthStatus.MODEL_NOT_INSTALLED
