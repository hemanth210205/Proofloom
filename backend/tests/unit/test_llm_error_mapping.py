"""M5: LLM errors over HTTP and as persisted summaries. Content-free by construction."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fastapi import FastAPI

from proofloom.core.errors import register_error_handlers
from proofloom.core.logging import JsonFormatter
from proofloom.llm import (
    LLMContextOverflowError,
    LLMError,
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

SECRET = "SECRET-PROVIDER-TEXT-4417"
SECRET_OUTPUT = "SECRET-OUTPUT-9031"


class _CustomLLMError(LLMError):
    """A subclass the classifier has never heard of."""


# (exception, status, code, retryable, reason)
CASES: list[tuple[LLMError, int, str, bool, str | None]] = [
    (LLMUnavailableError(f"refused {SECRET}", reason="connect_error"),
     503, "llm_unavailable", True, "connect_error"),
    (LLMModelNotFoundError("qwen3:1.7b"), 503, "llm_model_not_installed", False, "model_not_found"),
    (LLMResourceError(f"Ollama is busy: {SECRET}", reason="busy"), 503, "llm_busy", True, "busy"),
    (LLMResourceError(f"Ollama lacks resources: {SECRET}", reason="resources"),
     503, "llm_resources", True, "resources"),
    (LLMTimeoutError(f"no answer {SECRET}", reason="read_timeout"),
     504, "llm_timeout", True, "read_timeout"),
    (LLMTimeoutError("deadline", reason="deadline"), 504, "llm_timeout", True, "deadline"),
    (LLMContextOverflowError(f"Ollama rejected the request: {SECRET}", reason="provider_error"),
     422, "input_too_large", False, "provider_error"),
    (LLMOutputValidationError("invalid", reason="schema_validation", attempts=3,
                              last_output=SECRET_OUTPUT),
     502, "llm_bad_output", True, "schema_validation"),
    (LLMOutputTruncatedError("cut", reason="already_doubled", attempts=2,
                             last_output=SECRET_OUTPUT),
     502, "llm_bad_output", True, "already_doubled"),
    (LLMThinkingNotDisabledError(f"thinking {SECRET}", reason="thinking_not_disabled"),
     502, "llm_misconfigured", False, "thinking_not_disabled"),
    (LLMProviderError(f"Ollama rejected the output schema: {SECRET}", reason="schema_rejected"),
     500, "llm_schema_rejected", False, "schema_rejected"),
    (LLMProviderError(f"Ollama returned HTTP 500: {SECRET}", reason="http_500"),
     502, "llm_provider_error", True, "http_500"),
    (_CustomLLMError(f"odd {SECRET}"), 502, "llm_error", False, None),
]
IDS = [f"{type(c[0]).__name__}-{c[4]}" for c in CASES]


def _app(exc: Exception) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/llm")
    async def llm_route() -> None:
        raise exc

    return app


async def _call(exc: Exception) -> httpx.Response:
    transport = httpx.ASGITransport(app=_app(exc), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/llm")


@pytest.mark.parametrize(("exc", "status", "code", "retryable", "reason"), CASES, ids=IDS)
async def test_http_mapping(exc: LLMError, status: int, code: str, retryable: bool,
                            reason: str | None) -> None:
    r = await _call(exc)
    assert r.status_code == status
    body = r.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert body["error"]["message"] == classify(exc).message
    assert body["error"]["details"] == {"reason": reason, "retryable": retryable}


@pytest.mark.parametrize(("exc", "status", "code", "retryable", "reason"), CASES, ids=IDS)
async def test_retry_after_only_when_busy(exc: LLMError, status: int, code: str,
                                          retryable: bool, reason: str | None) -> None:
    r = await _call(exc)
    if code == "llm_busy":
        assert r.headers["retry-after"] == "5"
    else:
        assert "retry-after" not in r.headers


@pytest.mark.parametrize(("exc", "status", "code", "retryable", "reason"), CASES, ids=IDS)
async def test_no_provider_text_or_output_leaks(
    exc: LLMError, status: int, code: str, retryable: bool, reason: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        r = await _call(exc)
    wire = r.text + json.dumps(dict(r.headers))
    assert SECRET not in wire and SECRET_OUTPUT not in wire
    lines = [JsonFormatter().format(rec) for rec in caplog.records]
    assert all(SECRET not in line and SECRET_OUTPUT not in line for line in lines)
    llm_logs = [json.loads(line) for line in lines if json.loads(line)["msg"] == "llm error"]
    assert len(llm_logs) == 1
    assert llm_logs[0]["code"] == code and "exc" not in llm_logs[0]  # no traceback
    assert not any(rec.getMessage() == "unhandled error" for rec in caplog.records)


@pytest.mark.parametrize(("exc", "status", "code", "retryable", "reason"), CASES, ids=IDS)
def test_error_summary(exc: LLMError, status: int, code: str, retryable: bool,
                       reason: str | None) -> None:
    summary = error_summary(exc)
    assert summary == {"code": code, "reason": reason, "retryable": retryable}
    serialised = json.dumps(summary)
    assert SECRET not in serialised and SECRET_OUTPUT not in serialised


def test_every_public_code_has_an_http_status() -> None:
    from proofloom.core.errors import _LLM_HTTP_STATUS

    assert {classify(c[0]).code for c in CASES} == set(_LLM_HTTP_STATUS)


async def test_non_llm_errors_still_use_the_catch_all() -> None:
    r = await _call(RuntimeError(f"internal {SECRET}"))
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert SECRET not in r.text
