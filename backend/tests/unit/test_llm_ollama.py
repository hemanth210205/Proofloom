"""OllamaProvider against a fake Ollama (no live model).

Error texts in this file are copied from the Ollama v0.40.14 source (file noted per case), not
invented, so the mapping is tested against what the installed server actually returns.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from proofloom.llm import (
    ChatMessage,
    GenerationOptions,
    LLMContextOverflowError,
    LLMHealthStatus,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMResourceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from proofloom.llm.ollama import OllamaProvider
from tests.unit.llm_fakes import (
    MODEL,
    PROMPT_TOO_LONG,
    FakeOllama,
    PromptCacheSim,
    ok,
    raises,
    settings,
)

MESSAGES = [ChatMessage("system", "be terse"), ChatMessage("user", "hello")]
OPTIONS = GenerationOptions(temperature=0.2, max_output_tokens=256, num_ctx=4096)
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def provider(fake: FakeOllama, **overrides) -> OllamaProvider:  # noqa: ANN003
    return OllamaProvider(settings(**overrides), transport=fake.transport)


def error(status: int, text: str):  # noqa: ANN201
    return lambda r: httpx.Response(status, json={"error": text})


async def test_chat_request_payload() -> None:
    fake = FakeOllama(chat=ok('{"a": 1}'))
    p = provider(fake, keep_alive="2m")
    await p.chat(MESSAGES, options=GenerationOptions(0.3, 300, 4096, seed=7), json_schema=SCHEMA)
    body = fake.chat_requests[0]
    assert body["model"] == MODEL
    assert body["stream"] is False
    assert body["think"] is False
    assert body["format"] == SCHEMA
    assert body["keep_alive"] == "2m"
    assert body["options"] == {"temperature": 0.3, "num_ctx": 4096, "num_predict": 300, "seed": 7}
    assert body["messages"] == [
        {"role": "system", "content": "be terse"}, {"role": "user", "content": "hello"}
    ]


async def test_every_chat_disables_silent_truncation_and_context_shift() -> None:
    # Ollama's defaults (truncate/shift true) drop the oldest non-system messages, i.e. the
    # user's task on a retry, and then cut tokens after num_keep=4. Both must be off always.
    fake = FakeOllama(chat=ok("{}"), capabilities=["completion"])
    p = provider(fake)
    await p.chat(MESSAGES, options=OPTIONS, json_schema=SCHEMA)
    await p.chat(MESSAGES, options=OPTIONS)
    for body in fake.chat_requests:
        assert body["truncate"] is False
        assert body["shift"] is False


async def test_oversized_prompt_is_rejected_not_truncated() -> None:
    sim = PromptCacheSim("{}", num_ctx=64)
    big = [ChatMessage("system", "rules " * 40), ChatMessage("user", "task " * 40)]
    with pytest.raises(LLMContextOverflowError) as info:
        await provider(FakeOllama(chat=sim)).chat(big, options=OPTIONS)
    assert info.value.reason == "provider_error"
    assert sim.reported == []  # nothing was generated from a cut-down prompt


async def test_chat_without_schema_or_seed_omits_fields() -> None:
    fake = FakeOllama(chat=ok("plain"))
    await provider(fake).chat(MESSAGES, options=OPTIONS)
    body = fake.chat_requests[0]
    assert "format" not in body
    assert "seed" not in body["options"]


async def test_think_flag_omitted_when_model_lacks_capability() -> None:
    fake = FakeOllama(chat=ok("{}"), capabilities=["completion"])
    await provider(fake).chat(MESSAGES, options=OPTIONS)
    assert "think" not in fake.chat_requests[0]


async def test_capabilities_looked_up_once() -> None:
    fake = FakeOllama(chat=ok("{}"))
    p = provider(fake)
    for _ in range(3):
        await p.chat(MESSAGES, options=OPTIONS)
    assert fake.paths.count("/api/show") == 1
    assert fake.paths.count("/api/chat") == 3


@pytest.mark.parametrize("body", [[], "x", {"capabilities": "thinking"}, {"capabilities": None}])
async def test_malformed_show_response_means_no_thinking_capability(body: object) -> None:
    fake = FakeOllama(chat=ok("{}"), show=lambda r: httpx.Response(200, json=body))
    await provider(fake).chat(MESSAGES, options=OPTIONS)
    assert "think" not in fake.chat_requests[0]


async def test_show_404_is_model_not_found() -> None:
    fake = FakeOllama(show=error(404, f'model "{MODEL}" not found, try pulling it first'))
    with pytest.raises(LLMModelNotFoundError):
        await provider(fake).chat(MESSAGES, options=OPTIONS)


async def test_response_mapping() -> None:
    fake = FakeOllama(chat=ok('{"a": 1}', done_reason="length", thinking="hmm",
                             prompt_tokens=123, prompt_cached_tokens=100, completion_tokens=45,
                             eval_seconds=3.0))
    r = await provider(fake).chat(MESSAGES, options=OPTIONS)
    assert r.content == '{"a": 1}'
    assert r.truncated
    assert r.thinking == "hmm"  # surfaced as-is; the service decides what it means
    assert (r.prompt_tokens, r.prompt_cached_tokens, r.completion_tokens) == (123, 100, 45)
    assert r.eval_seconds == pytest.approx(3.0)
    assert r.tokens_per_second == pytest.approx(15.0)


async def test_missing_or_non_integer_counts_become_none() -> None:
    body = {"model": MODEL, "message": {"content": "{}", "thinking": ""},
            "prompt_eval_count": "12", "eval_count": True}
    r = await provider(FakeOllama(chat=lambda req: httpx.Response(200, json=body))).chat(
        MESSAGES, options=OPTIONS)
    assert (r.prompt_tokens, r.prompt_cached_tokens, r.completion_tokens) == (None, None, None)
    assert r.thinking is None  # empty thinking is "no thinking"


async def test_repeated_identical_prompts_report_cache_hits_v0_40_14() -> None:
    # v0.40.14 semantics: prompt_eval_count stays the FULL prompt size on a cache hit; the
    # cached part is reported separately.
    sim = PromptCacheSim("{}")
    p = provider(FakeOllama(chat=sim))
    first = await p.chat(MESSAGES, options=OPTIONS)
    second = await p.chat(MESSAGES, options=OPTIONS)
    assert first.prompt_tokens == second.prompt_tokens
    assert (first.prompt_cached_tokens, second.prompt_cached_tokens) == (0, first.prompt_tokens)


async def test_repeated_identical_prompts_uncached_only_counting() -> None:
    # Fallback semantics (cache_n absent / older runners): the count shrinks on a cache hit, so
    # it is NOT the prompt size. The provider passes it through unchanged; the service must not
    # treat it as the prompt size (see test_llm_service).
    sim = PromptCacheSim("{}", mode="uncached_only")
    p = provider(FakeOllama(chat=sim))
    first = await p.chat(MESSAGES, options=OPTIONS)
    second = await p.chat(MESSAGES, options=OPTIONS)
    assert second.prompt_tokens is not None and first.prompt_tokens is not None
    assert second.prompt_tokens < first.prompt_tokens
    assert second.prompt_cached_tokens is None


async def test_content_is_not_modified() -> None:
    raw = '  <think>x</think>\n```json\n{"a": 1}\n```  '
    r = await provider(FakeOllama(chat=ok(raw))).chat(MESSAGES, options=OPTIONS)
    assert r.content == raw  # the provider never "cleans" output


async def test_per_call_timeout_override_applied() -> None:
    seen: dict[str, float] = {}

    def responder(request: httpx.Request) -> httpx.Response:
        seen["read"] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={"model": MODEL, "message": {"content": "{}"}})

    await provider(FakeOllama(chat=responder)).chat(MESSAGES, options=OPTIONS, timeout_seconds=42)
    assert seen["read"] == 42


@pytest.mark.parametrize(
    ("responder", "error_type", "reason"),
    [
        (raises(httpx.ConnectError("refused")), LLMUnavailableError, "connect_error"),
        (raises(httpx.ConnectTimeout("slow")), LLMUnavailableError, "connect_timeout"),
        (raises(httpx.ReadTimeout("slow")), LLMTimeoutError, "read_timeout"),
        (raises(httpx.RemoteProtocolError("dropped")), LLMProviderError, "transport"),
        # server/routes.go scheduleError (os.ErrNotExist)
        (error(404, f'model "{MODEL}" not found, try pulling it first'),
         LLMModelNotFoundError, "model_not_found"),
        # llm/llama_server.go promptTooLongMessage (truncate/shift off)
        (error(400, PROMPT_TOO_LONG), LLMContextOverflowError, "provider_error"),
        # llm/llama_server.go normalizeEmbeddingError (413 = input over the context length)
        (error(413, "the input length exceeds the context length"),
         LLMContextOverflowError, "provider_error"),
        # llama-server limit errors, classified by Ollama's own isEmbeddingInputLimitError list
        (error(400, "the request exceeds the available context size, try increasing it"),
         LLMContextOverflowError, "provider_error"),
        # llm/llama_server.go Completion: runner crash
        (error(500, "model runner has unexpectedly stopped, this may be due to resource "
                    "limitations or an internal error, check ollama server logs for details"),
         LLMResourceError, "resources"),
        # llm/status.go outOfMemorySubstrings
        (error(500, "llama-server failed to load model: cudaMalloc failed: out of memory"),
         LLMResourceError, "resources"),
        (error(500, "failed to reserve graph"), LLMResourceError, "resources"),
        # server/sched.go ErrMaxQueue
        (error(503, "server busy, please try again.  maximum pending requests exceeded"),
         LLMResourceError, "busy"),
        # llm/llama_server.go Completion format check
        (error(400, 'invalid format: "yaml"; expected "json" or a valid JSON Schema object'),
         LLMProviderError, "schema_rejected"),
        # llama.cpp b11963 common/json-schema-to-grammar.cpp check_errors
        (error(400, "JSON schema conversion failed:\nUnresolved $ref #/$defs/Missing"),
         LLMProviderError, "schema_rejected"),
        (error(500, "something broke"), LLMProviderError, "http_500"),
        (lambda r: httpx.Response(200, text="not json"), LLMProviderError, "bad_response"),
        (lambda r: httpx.Response(200, json={"model": MODEL}), LLMProviderError, "bad_response"),
        (lambda r: httpx.Response(500, json=["not", "an", "object"]), LLMProviderError,
         "http_500"),
    ],
)
async def test_error_mapping(responder, error_type: type[Exception], reason: str) -> None:  # noqa: ANN001
    with pytest.raises(error_type) as info:
        await provider(FakeOllama(chat=responder)).chat(MESSAGES, options=OPTIONS)
    assert info.value.reason == reason


async def test_long_error_classified_on_full_text_but_message_bounded() -> None:
    # The classifying phrase sits beyond the 200-char excerpt kept on the exception.
    text = "x" * 300 + " cudaMalloc failed"
    with pytest.raises(LLMResourceError) as info:
        await provider(FakeOllama(chat=error(500, text))).chat(MESSAGES, options=OPTIONS)
    assert len(str(info.value)) < 260


async def test_model_not_found_message_names_pull_command() -> None:
    fake = FakeOllama(chat=lambda r: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(LLMModelNotFoundError, match=f"ollama pull {MODEL}"):
        await provider(fake).chat(MESSAGES, options=OPTIONS)


# ---------------------------------------------------------------- health

HEALTH_PATHS = {"/api/version", "/api/tags", "/api/ps"}


def _models(*names: str):  # noqa: ANN202
    return lambda r: httpx.Response(200, json={"models": [{"name": n, "model": n} for n in names]})


def _json(body: object):  # noqa: ANN202
    # Serialised explicitly: httpx.Response(json=None) would send an EMPTY body, not `null`.
    return lambda r: httpx.Response(200, content=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json"})


@pytest.mark.parametrize(
    ("fake_kwargs", "status", "installed", "loaded", "version"),
    [
        ({}, LLMHealthStatus.INSTALLED, True, False, "0.40.14"),
        ({"ps": _models(MODEL)}, LLMHealthStatus.LOADED, True, True, "0.40.14"),
        ({"tags": _models("llama3:8b")}, LLMHealthStatus.MODEL_NOT_INSTALLED, False, False,
         "0.40.14"),
        ({"version": raises(httpx.ConnectError("down"))}, LLMHealthStatus.UNAVAILABLE, None,
         None, None),
        ({"tags": lambda r: httpx.Response(500)}, LLMHealthStatus.UNAVAILABLE, None, None, None),
        ({"ps": lambda r: httpx.Response(500)}, LLMHealthStatus.INSTALLED, True, None, "0.40.14"),
    ],
)
async def test_health_states(fake_kwargs, status, installed, loaded, version) -> None:  # noqa: ANN001
    fake = FakeOllama(**fake_kwargs)
    h = await provider(fake).health()
    assert (h.status, h.installed, h.loaded, h.version) == (status, installed, loaded, version)
    assert h.provider == "ollama" and h.model == MODEL
    # Never loads a model: only metadata endpoints, never /api/show, /api/chat, /api/generate.
    assert set(fake.paths) <= HEALTH_PATHS


@pytest.mark.parametrize("tags", [
    _json({"models": None}), _json({"models": "qwen3"}), _json({}), _json(["qwen3"]),
    _json(None), _json("text"), lambda r: httpx.Response(200, text="<html>not json</html>"),
])
async def test_malformed_tags_reports_unavailable_without_raising(tags) -> None:  # noqa: ANN001
    h = await provider(FakeOllama(tags=tags)).health()
    assert h.status is LLMHealthStatus.UNAVAILABLE


async def test_malformed_tag_entries_are_skipped() -> None:
    tags = _json({"models": [None, "x", 3, {"name": None}, {"name": 7}, {"model": MODEL}]})
    h = await provider(FakeOllama(tags=tags)).health()
    assert h.status is LLMHealthStatus.INSTALLED


@pytest.mark.parametrize("ps", [
    _json({"models": None}), _json({"models": [None, 1, "x"]}), _json([]), _json(None),
    lambda r: httpx.Response(200, text="not json"),
])
async def test_malformed_ps_reports_installed_with_unknown_load(ps) -> None:  # noqa: ANN001
    h = await provider(FakeOllama(ps=ps)).health()
    assert h.status is LLMHealthStatus.INSTALLED and h.installed is True
    assert h.loaded in (None, False)


@pytest.mark.parametrize("version", [_json(["0.40.14"]), _json({"version": 40}), _json(None)])
async def test_malformed_version_body_is_tolerated(version) -> None:  # noqa: ANN001
    h = await provider(FakeOllama(version=version)).health()
    assert h.status is LLMHealthStatus.INSTALLED and h.version is None


async def test_health_never_raises_even_on_unexpected_errors() -> None:
    h = await provider(FakeOllama(tags=raises(RuntimeError("boom")))).health()
    assert h.status is LLMHealthStatus.UNAVAILABLE


async def test_health_matches_implicit_latest_tag() -> None:
    fake = FakeOllama(tags=_models("mistral:latest"), ps=_models("mistral:latest"))
    h = await OllamaProvider(settings(chat_model="mistral"), transport=fake.transport).health()
    assert h.status is LLMHealthStatus.LOADED


async def test_health_does_not_confuse_similar_tags() -> None:
    fake = FakeOllama(tags=_models("qwen3:1.7b-q8_0", "qwen3:4b"))
    h = await provider(fake).health()
    assert h.status is LLMHealthStatus.MODEL_NOT_INSTALLED


# ---------------------------------------------------------------- proxy environment

async def _start_fake_ollama_server() -> tuple[asyncio.Server, int]:
    """A real HTTP server on 127.0.0.1 answering the health endpoints (no external network)."""
    bodies = {"/api/version": {"version": "0.40.14"},
              "/api/tags": {"models": [{"name": MODEL, "model": MODEL}]},
              "/api/ps": {"models": []}}

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        path = head.split(b" ", 2)[1].decode()
        payload = json.dumps(bodies.get(path, {})).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(payload) + payload)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def test_environment_proxy_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    server, port = await _start_fake_ollama_server()
    dead_proxy = "http://127.0.0.1:9"  # discard port: nothing listens there
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy",
                "all_proxy"):
        monkeypatch.setenv(var, dead_proxy)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Control: a client that trusts the environment is routed into the dead proxy.
        async with httpx.AsyncClient(base_url=base_url, trust_env=True, timeout=2) as control:
            with pytest.raises(httpx.HTTPError):
                await control.get("/api/version")
        p = OllamaProvider(settings(base_url=base_url, health_timeout_seconds=2))
        try:
            h = await p.health()
        finally:
            await p.aclose()
        assert h.status is LLMHealthStatus.INSTALLED and h.version == "0.40.14"
    finally:
        server.close()
        await server.wait_closed()
