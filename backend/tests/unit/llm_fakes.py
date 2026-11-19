"""In-process fake Ollama server for unit tests (httpx.MockTransport, no network)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from proofloom.core.config import LLMSettings

MODEL = "qwen3:1.7b"


def settings(**overrides: Any) -> LLMSettings:
    base: dict[str, Any] = {"base_url": "http://ollama.test", "chat_model": MODEL}
    base.update(overrides)
    return LLMSettings(**base)


def chat_body(
    content: str,
    *,
    done_reason: str = "stop",
    thinking: str | None = None,
    prompt_tokens: int = 50,
    prompt_cached_tokens: int | None = None,
    completion_tokens: int = 20,
    eval_seconds: float = 1.0,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    body = {
        "model": MODEL,
        "message": message,
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": prompt_tokens,
        "eval_count": completion_tokens,
        "total_duration": int((eval_seconds + 0.5) * 1e9),
        "load_duration": int(0.1 * 1e9),
        "prompt_eval_duration": int(0.4 * 1e9),
        "eval_duration": int(eval_seconds * 1e9),
    }
    if prompt_cached_tokens is not None:
        body["prompt_eval_cached_count"] = prompt_cached_tokens
    return body


Responder = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]

# Ollama v0.40.14 llm/llama_server.go promptTooLongMessage, returned with HTTP 400 when the
# prompt exceeds num_ctx and truncate/shift are off.
PROMPT_TOO_LONG = (
    "the prompt is longer than the context length currently available to the model; shorten "
    "the prompt, adjust the context length in settings, or use a model with a longer context "
    "length"
)


def _message_tokens(message: dict[str, Any]) -> int:
    """Toy tokenizer for the simulation: 4 template tokens + 1 token per 4 chars."""
    return 4 + len(str(message.get("content", ""))) // 4


class PromptCacheSim:
    """Simulates Ollama's prompt accounting with a KV prompt cache, for /api/chat.

    * ``mode="v0.40.14"``: ``prompt_eval_count`` = cached + newly evaluated tokens (the FULL
      rendered prompt) and ``prompt_eval_cached_count`` = the cached prefix
      (llm/llama_server.go ``promptEvalCount``: ``cache_n + prompt_n``).
    * ``mode="uncached_only"``: the llama-server fallback when ``cache_n`` is absent, and
      older runners: ``prompt_eval_count`` counts only the newly evaluated tokens.

    The cached prefix is the run of leading messages identical to the previous request's.
    If ``num_ctx`` is given and the request disables truncation, an oversized prompt gets the
    real HTTP 400 (``PROMPT_TOO_LONG``). If truncation is NOT disabled, the count is clamped the
    way Ollama's silent truncation would report it.
    """

    def __init__(self, content: str, *, mode: str = "v0.40.14", num_ctx: int | None = None,
                 completion_tokens: int = 20) -> None:
        self.content = content
        self.mode = mode
        self.num_ctx = num_ctx
        self.completion_tokens = completion_tokens
        self._previous: list[dict[str, Any]] = []
        self.reported: list[tuple[int, int | None]] = []  # (prompt_eval_count, cached) per call

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        total = sum(_message_tokens(m) for m in messages)
        if self.num_ctx is not None and total > self.num_ctx:
            if body.get("truncate") is False or body.get("shift") is False:
                return httpx.Response(400, json={"error": PROMPT_TOO_LONG})
            total = self.num_ctx // 2  # what a silently truncated prompt would report
        cached = 0
        for previous, current in zip(self._previous, messages, strict=False):
            if previous != current:
                break
            cached += _message_tokens(current)
        self._previous = messages
        if self.mode == "v0.40.14":
            reported, reported_cached = total, cached
        else:
            reported, reported_cached = total - cached, None
        self.reported.append((reported, reported_cached))
        return httpx.Response(200, json=chat_body(
            self.content, prompt_tokens=reported, prompt_cached_tokens=reported_cached,
            completion_tokens=self.completion_tokens))


class FakeOllama:
    """Routes requests by path; records every request for assertions."""

    def __init__(
        self,
        *,
        chat: list[Responder] | Responder | None = None,
        capabilities: list[str] | None = None,
        show: Responder | None = None,
        version: Responder | None = None,
        tags: Responder | None = None,
        ps: Responder | None = None,
    ) -> None:
        self.requests: list[httpx.Request] = []
        self._chat = chat
        self._chat_index = 0
        self.capabilities = capabilities if capabilities is not None else [
            "completion", "tools", "thinking"
        ]
        self._show = show or (lambda r: httpx.Response(
            200, json={"capabilities": self.capabilities}))
        self._version = version or (lambda r: httpx.Response(200, json={"version": "0.40.14"}))
        self._tags = tags or (lambda r: httpx.Response(
            200, json={"models": [{"name": MODEL, "model": MODEL}]}))
        self._ps = ps or (lambda r: httpx.Response(200, json={"models": []}))
        self.transport = httpx.MockTransport(self._handle)

    @property
    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    @property
    def chat_requests(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == "/api/chat"]

    def _handle(self, request: httpx.Request) -> httpx.Response | Awaitable[httpx.Response]:
        # Responders may be async (MockTransport awaits them), e.g. to hang forever.
        self.requests.append(request)
        path = request.url.path
        if path == "/api/show":
            return self._show(request)
        if path == "/api/version":
            return self._version(request)
        if path == "/api/tags":
            return self._tags(request)
        if path == "/api/ps":
            return self._ps(request)
        if path == "/api/chat":
            if isinstance(self._chat, list):
                responder = self._chat[min(self._chat_index, len(self._chat) - 1)]
                self._chat_index += 1
                return responder(request)
            if self._chat is not None:
                return self._chat(request)
        return httpx.Response(404, json={"error": f"unexpected path {path}"})


def ok(content: str, **kwargs: Any) -> Responder:
    return lambda request: httpx.Response(200, json=chat_body(content, **kwargs))


def raises(exc: Exception) -> Responder:
    def responder(request: httpx.Request) -> httpx.Response:
        raise exc
    return responder


async def hang(request: httpx.Request) -> httpx.Response:
    """A server that accepts the request and never answers. MockTransport ignores httpx
    timeouts, so only an outer asyncio deadline can end this."""
    await asyncio.Event().wait()
    raise AssertionError("unreachable")  # pragma: no cover
