# Development guide

## Prerequisites
| Tool | Tested version |
|---|---|
| Python | 3.13.17 (3.12+ supported) |
| Docker Desktop | 29.1 / Compose v2.40 |
| Ollama | 0.40.x (needed from Phase 2) |
| Node | 24.x (needed from Phase 8) |

## Environment
All configuration lives in the repo-root `.env`, read by `backend/proofloom/core/config.py`.
Variables use the `PL_` prefix, and nested groups use a double underscore, e.g. `PL_LLM__CHAT_MODEL`.
Start from `.env.example`. Generate a JWT secret with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The app refuses to start outside `PL_ENV=test` without a JWT secret of at least 32 characters.

## Day-to-day workflow
For the lowest memory use on an 8 GB machine, run Postgres in Docker and the backend natively.

```powershell
docker compose up -d postgres                 # 127.0.0.1:5433
cd backend
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\python -m proofloom --reload  # http://127.0.0.1:8000/api/docs
```

### Always start the server with `python -m proofloom`
On Windows, uvicorn defaults to the `ProactorEventLoop`, and psycopg's async driver rejects it:
the first query fails with `Psycopg cannot use the 'ProactorEventLoop'`. The launcher pins a
`SelectorEventLoop`. If you call uvicorn directly, pass
`--loop proofloom.database.session:selector_loop_factory`.

## Tests
```powershell
cd backend
.\.venv\Scripts\python -m pytest                   # everything
.\.venv\Scripts\python -m pytest tests/unit        # no external services
.\.venv\Scripts\python -m pytest -m integration    # needs docker compose postgres
```
Integration tests use `PL_TEST_DATABASE_URL`, and refuse to run against any database whose name doesn't end in
`_test`, because they drop and recreate the schema. If Postgres is unreachable they're reported as
**skipped with the reason** in the summary. Set `PL_REQUIRE_DB=1` to make that a failure instead.

Lint: `.\.venv\Scripts\ruff check proofloom tests migrations`.

## Migrations
```powershell
.\.venv\Scripts\alembic revision --autogenerate -m "describe change"   # then review the file by hand
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\alembic downgrade -1
.\.venv\Scripts\alembic check        # fails if models and migrations disagree
```
LangGraph's checkpointer owns its tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
`checkpoint_migrations`) and creates them itself. `migrations/env.py` excludes them from
autogenerate, along with any other table not declared in our models, so a migration can never drop
them. `tests/integration/test_migrations.py` verifies this.

## Local LLM (Ollama)
The backend talks to Ollama through a provider interface (`proofloom/llm/`). Only
`llm/ollama.py` knows Ollama's API. Application code uses `LLMService` (from the `LLMDep`
dependency, or `app.state.llm`).

> **Data-egress setting: `PL_LLM__BASE_URL`.** Every prompt and model output goes to this URL.
> That includes questions, fetched page text and evidence passages. The default
> `http://127.0.0.1:11434` keeps them on this machine. The value is operator configuration and
> **is not validated to be local**: pointing it at another host sends all of that data there.
> Web content can't influence it, so it isn't an SSRF route; it's a deliberate operator choice.
> The client is built with `trust_env=False`, so `HTTP(S)_PROXY`/`ALL_PROXY` can never silently
> route LLM traffic off the machine. A test (`test_safe_transport.py::test_only_http_client_is_the_local_llm_client`)
> fails if that flag is removed. The Docker setup's `host.docker.internal` target is still on this
> machine.

```powershell
ollama list                                    # qwen3:1.7b must be listed
curl http://127.0.0.1:8000/api/v1/health/llm   # with the backend running
```

### `/api/v1/health/llm`
It's separate from `/ready`, because the app (auth, reading reports) works without the LLM. It calls only
Ollama's `/api/version`, `/api/tags` and `/api/ps`, so it **never loads the model**.

| `status` | HTTP | Meaning |
|---|---|---|
| `unavailable` | 503 | Ollama is unreachable. On Windows a closed localhost port takes ~2 s to refuse. |
| `model_not_installed` | 503 | Reachable, but the configured `PL_LLM__CHAT_MODEL` tag isn't installed. The spec's `qwen3:1.7b-q4_K_M` tag doesn't exist; the installed `qwen3:1.7b` *is* Q4_K_M. |
| `installed` | 200 | Usable. The first generation pays the model load time. |
| `loaded` | 200 | The model is in memory (it unloads after `PL_LLM__KEEP_ALIVE` of inactivity). |

The response is deliberately minimal: no base URL, no error text. Details go to the server log.

### Structured generation
`LLMService.generate_structured(messages, PydanticModel)` works as follows:
- **Thinking is off** (`think: false`). It's sent only when the model reports the capability, looked up once from `/api/show`.
- **Output is constrained** to the model's JSON schema with Ollama `format`, and also described in the system prompt.
- **Strict parsing.**
  - Only whitespace is trimmed. Code fences or `<think>` tags are **never silently removed**; they count as invalid output.
  - `NaN`, `Infinity`, `-Infinity`, out-of-range floats (`1e999`) and **duplicate keys** are rejected as invalid JSON.
  - Validation uses Pydantic **strict JSON mode**: `"5"` isn't accepted for an `int`, `5.0` isn't accepted for an `int`, and `true` isn't a number. JSON-native forms are still accepted: an int for a float, and a string for an enum, `Literal`, date or UUID.
- **Retries cover output problems only:** invalid JSON, schema violations, reasoning in the content, and truncation. There are at most `PL_LLM__MAX_RETRIES` (≤ 2) retries. **Timeouts, connection failures, missing models, out-of-memory, a busy server and context overflows are never retried here.**
- **Retry corrections are built from the schema, never from the output.**
  - Each error becomes an instruction such as `sources.0.url must be a string of at least 8 characters` or `label must be one of: 'supported' or 'refuted'`, followed by the required top-level fields.
  - The invalid output is never quoted.
  - Text from custom validators (which can echo input) is replaced by `has an invalid value`.
  - Location segments that aren't property or `$defs` names from the schema, such as dict keys the model invented, become `<key>` in corrections, logs and `LLMOutputValidationError.errors`.
- **A reasoning field returned while thinking was disabled** raises `LLMThinkingNotDisabledError` immediately.
- **Truncation:**
  - The cap doubles **once**, limited by the remaining context budget.
  - It doesn't retry if the cap can't grow, or if the measured tokens/s show the larger attempt would miss the deadline.
- **Deadline:** `PL_LLM__TOTAL_TIMEOUT_SECONDS` bounds the whole request, including waiting for the concurrency slot.
  - Each provider call, including the first `/api/show` capability lookup, runs under an `asyncio.timeout` for the time left, so a hung provider can't hold a request past its deadline.
  - Each attempt's read timeout is also clipped to the time left.

### LLM errors over HTTP
An `LLMError` that reaches a route is turned into the standard envelope by `core/errors.py`. The response carries a **fixed message**, never the exception text (which can contain provider output) or `last_output`:
```json
{"error": {"code": "llm_timeout", "message": "The language model did not respond in time.",
           "details": {"reason": "deadline", "retryable": true}}}
```
| Exception | `code` | HTTP | `retryable` |
|---|---|---|---|
| `LLMUnavailableError` | `llm_unavailable` | 503 | yes |
| `LLMModelNotFoundError` | `llm_model_not_installed` | 503 | no |
| `LLMResourceError` (`busy`) | `llm_busy` | 503 + `Retry-After: 5` | yes |
| `LLMResourceError` (other) | `llm_resources` | 503 | yes |
| `LLMTimeoutError` | `llm_timeout` | 504 | yes |
| `LLMContextOverflowError` | `input_too_large` | 422 | no |
| `LLMOutputValidationError` / `LLMOutputTruncatedError` | `llm_bad_output` | 502 | yes |
| `LLMThinkingNotDisabledError` | `llm_misconfigured` | 502 | no |
| `LLMProviderError` (`schema_rejected`) | `llm_schema_rejected` | 500 | no |
| `LLMProviderError` (other) | `llm_provider_error` | 502 | yes |
| any other `LLMError` | `llm_error` | 502 | no |

- **The codes and statuses are an API contract** (the frontend relies on them).
- `reason` is the internal reason string set by our own code (e.g. `deadline`, `busy`, `http_500`).
- The server log gets one `llm error` warning with `code`, `reason`, `error_type` and `path`, with no message and no traceback.
- `proofloom.llm.error_summary(exc)` returns the same `{code, reason, retryable}`. It is the **only** form in which LLM errors are persisted (job, task and agent-run `error` columns).

### Context budget: the local estimate is the safeguard
Before every attempt, using that attempt's own output cap:
`estimated prompt + output cap + PL_LLM__CONTEXT_SAFETY_MARGIN_TOKENS ≤ PL_LLM__NUM_CTX`.
- **The prompt estimate is a conservative heuristic, not a guaranteed upper bound:** UTF-8 bytes ÷ 3, plus chat-template overhead. It over-counts typical English, but CJK text, emoji or minified data can produce more tokens than estimated.
- **Ollama's reported count (`prompt_eval_count`) is diagnostic evidence, not proof of the prompt size.**
  - In v0.40.14 it is `cache_n + prompt_n` from llama-server, i.e. cached plus newly evaluated tokens. The cached part is reported as `prompt_eval_cached_count` and exposed as `prompt_cached_tokens`.
  - If llama-server leaves out `cache_n`, the count covers only newly evaluated tokens.
  - In every case it's counted **after** any truncation Ollama applied, so it's **not an upper bound**.
- **It's used in one direction only:**
  - A count **above** the budget proves an overflow: the output is **discarded** and `LLMContextOverflowError` is raised.
  - A count above the heuristic raises, but never lowers, the next retry's estimate.
  - A count within the budget proves nothing.
- **Silent truncation is prevented at the source.** Every `/api/chat` request sends `truncate: false` and `shift: false`, so an oversized prompt fails with HTTP 400 (`LLMContextOverflowError`, reason `provider_error`) instead of being cut. See below.

### Ollama v0.40.14 behaviour (verified from source)
This was checked against the official source at tag `v0.40.14` (commit `9a3e817`) and llama.cpp `b11963`, which Ollama builds against.
- **Default silent truncation.** With `truncate` unset, Ollama drops the **oldest non-system messages** until the prompt fits `num_ctx` (`server/prompt.go` `chatPrompt`).
  - On our retries that would be the original **user task**, leaving the system prompt and the correction.
  - With context shift on (the qwen3 default) it then keeps only the first `num_keep` tokens (default 4) plus the tail (`llm/llama_server.go` `completionPromptForRequest`).
  - We disable both. Oversized prompts get HTTP 400: *"the prompt is longer than the context length currently available to the model; …"*.
- **⚠ `shift` is a model-load setting.** A request whose `shift` differs from the loaded runner's **forces a model reload** (`server/sched.go` `needsReload`). This backend always sends `shift: false`. If another client uses the default (`shift` true), for example `ollama run qwen3:1.7b` or another app, alternating between them reloads the model every time. That costs seconds and up to ~2 GB of churn on an 8 GB machine. Don't share the model with other clients while the backend is working.
- **Schema → grammar.** `format` is passed as llama-server `json_schema` and converted by llama.cpp (`common/json-schema.cpp`, `common/json-schema-to-grammar.cpp`).
  - **Supported:** same-document `$ref` into `$defs`, `anyOf`/`oneOf`/`allOf`, `enum`, `const`, nested objects with `required`/`additionalProperties`, arrays with `minItems`/`maxItems`, strings with `minLength`/`maxLength`/`pattern`/`date`/`time`/`date-time`/`uuid` formats, and integer bounds.
  - **Ignored:** `title`, `default` and `description`; number bounds and unknown formats (e.g. `uri`) aren't enforced by the grammar. Pydantic still validates them.
  - **Rejected:** an unresolvable `$ref`, or a non-`#/` `$ref`, gives *"JSON schema conversion failed: …"*, mapped to `LLMProviderError(reason="schema_rejected")`.
  - `tests/unit/test_llm_schemas.py` checks our generated schemas only use supported keywords. Acceptance by the installed server is confirmed only by the live test.
- **Error mapping** (`llm/ollama.py`, exact source strings in `tests/unit/test_llm_ollama.py`):
  - 404 *"model … not found, try pulling it first"* → `LLMModelNotFoundError`
  - 400/413 context-length texts → `LLMContextOverflowError`
  - Ollama's out-of-memory substrings and *"model runner has unexpectedly stopped, this may be due to resource limitations…"* → `LLMResourceError("resources")`
  - 503 *"server busy …"* → `LLMResourceError("busy")`
  - *"invalid format: …"* / schema conversion errors → `schema_rejected`
- **`keep_alive`** strings go through Go's `time.ParseDuration`, so unit-less values other than `"0"` (e.g. `"-1"`, `"10"`) fail every request. Config therefore requires a unit (`5m`, `1h30m`, `-1m` = keep loaded).
- **Health** endpoints (`/api/version`, `/api/tags`, `/api/ps`) and `/api/show` never touch the scheduler, so they never load a model. Malformed bodies degrade the health answer and never raise, so startup can't fail because of them.
- **The HTTP client ignores proxy environment variables** (`trust_env=False`), so prompts are never sent through `HTTP(S)_PROXY` / `ALL_PROXY`.

### Concurrency model
`PL_LIMITS__MAX_CONCURRENT_LLM_CALLS` is enforced by an `asyncio.Semaphore` inside `LLMService`.
**It limits concurrency within one backend process only.** It doesn't coordinate:
- several uvicorn workers,
- a native server and a Docker backend running at the same time,
- separate containers.

Across processes, the only throttle is Ollama's own `OLLAMA_NUM_PARALLEL`. Proof-Loom runs a single
process by design: the launcher and the Dockerfile start one worker, and startup logs
`llm concurrency limit=1 (per-process)`. Don't run the native and Docker backends against the same Ollama
at the same time on an 8 GB machine.

### Live model tests (opt-in)
Unit tests use a fake Ollama and never need the model. `tests/live/` exercises the real model and is
**deselected by default**. It loads `qwen3:1.7b` (~2 GB RAM at 4096 context), so check free memory and
close heavy apps first:
```powershell
ollama ps                                      # should list nothing, for the cold-state test
.\.venv\Scripts\python -m pytest -m live -s
```
Tests run in file order:
1. **Cold-state health test.** It skips unless `/api/ps` is empty, because every later test loads the model.
2. Structured generation.
3. Identical-prompt cache semantics: checks that `prompt_eval_count` is the full size on a cache hit.
4. Nested-schema acceptance.
5. Oversized-prompt rejection: must be HTTP 400, never truncated.
6. Loaded-after-call.

## Outbound fetching and SSRF protection (Phase 3)
`proofloom/tools/` holds the security-critical outbound layer. Every web request the research
pipeline makes goes through `SafeFetcher` (`tools/fetcher.py`). Nothing in `tools/` may use
`httpx.AsyncClient`, a default transport or environment proxies; a source-scan test enforces this.

### Request URL vs canonical URL (`tools/urls.py`)
- **`request_url`** is the **only** form ever sent. Scheme and host are lower-cased, the host is IDNA-encoded, an explicit default port is dropped, and the fragment is dropped.
  - Path and query are passed through exactly as httpx encodes them. httpx encodes space, `<>"` and non-ASCII characters, and removes dot segments.
  - Query order, duplicate keys, empty values, escape case (`%2F` vs `%2f`) and tracking parameters are **never** changed.
  - Redirect `Location`s are resolved with `resolve_reference`, which keeps a defined-but-empty query (`/p?`). httpx's `join` drops it.
- **`canonical_url`** / **`url_hash`** are for **deduplication only**. They also drop tracking parameters, stably sort the query by key, upper-case escape hex and decode escaped unreserved characters. That can map distinct request URLs to one hash, which only affects duplicate detection.
- **Storage contract (Stage 5):** fetch `task_sources.url`, never `sources.normalized_url`.
- **Rejected before any network I/O:** non-http(s) schemes, credentials in the URL, IPv6 zone IDs, non-canonical numeric hosts (`2130706433`, `0x7f.1`, `127.1`), `localhost` / `*.localhost` / `*.local` / `*.internal` / `*.home.arpa`, single-label names, and ports outside `PL_FETCH__ALLOWED_PORTS`.

### DNS, IP and connection are bound together (`tools/net_guard.py`)
`SafeNetworkBackend.connect_tcp` works in this order:
1. checks the port;
2. resolves **once**;
3. validates **every** answer — one blocked answer refuses the whole host, and scoped addresses are refused;
4. dials **only the vetted IP literals**, with no hostname fallback;
5. reads the actual peer back and fails closed if it isn't the vetted address.

The address policy: an address must be `is_global` and not multicast. IPv4-mapped, IPv4-compatible and NAT64 `64:ff9b::/96` addresses are unwrapped and judged by their embedded IPv4. `64:ff9b:1::/48`, 6to4 and Teredo are blocked.

httpcore sets the TLS `server_hostname` from the URL's host, so certificate verification checks the **hostname** even though an IP literal is dialled. The TLS context uses certifi CAs, `CERT_REQUIRED`, TLS ≥ 1.2, and ignores `SSL_CERT_FILE`/`SSL_CERT_DIR`. httpcore is pinned (`httpcore==1.0.9`) alongside `httpx==0.28.1`; upgrading either requires re-reviewing this boundary (`test_safe_transport.py` has a version guard).

### Limits
- **Content types:** `text/html`, `application/xhtml+xml`, `text/plain`. Anything else is refused before the body is read.
- **Size:** a `Content-Length` over `PL_FETCH__MAX_BYTES` → refused without reading. Bodies are decoded by `BoundedDecoder`:
  - gzip, including concatenated members, and zlib-wrapped or raw deflate;
  - at most 64 KiB per decompress call;
  - stops the moment the decoded size passes the limit, so decompression bombs can't expand in memory;
  - malformed, truncated or trailing-garbage streams → `decode_error`.
- **Time:** per-hop connect/read timeouts, plus `PL_FETCH__TOTAL_TIMEOUT_SECONDS` around the whole redirect chain.
- **robots.txt:** RFC 9309. 4xx → allow; 5xx, 429, timeout or blocked → disallow (`robots_unavailable`, cached 10 min); parsed results are cached 1 h.
  - Reading stops at 512 KiB.
  - It's fetched through the same guard and politeness gate, is never itself robots-checked, and uses one fetch per origin even with concurrent callers.

### Politeness, admission and concurrency (`tools/scheduling.py`)
One `asyncio.Condition` guards all scheduling state; waiters re-check their predicate under the lock, so no wake-up can be lost. Three resources:
- **Admission (before the connection pool is touched):** at most **one** request per host may be past admission and not yet dispatched. Politeness waiting happens here, holding no permit and no connection, so one busy host can't starve others.
- **`P` pre-dispatch permits** (`= concurrency`): held from admission until the dispatch grant.
- **`S` active-exchange permits** (`= concurrency`): held from the dispatch grant until the exchange closes. The pool has `concurrency + P` connections, so an admitted request always gets one.

**Per-host spacing is enforced at the actual dispatch:** the first request write on the network stream (`GatedStream`). The next request to a host may start writing only `PL_FETCH__PER_DOMAIN_DELAY_SECONDS` after the previous dispatch write **completed**. Writes require a valid exchange ticket: the right transport, origin and owner task, exactly one grant, and binding to one connection. Anything else fails closed.

**Ordering guarantees:** a free `P` goes to the oldest host-eligible ticket, and a free `S` to the oldest grant-waiting ticket. A newer request can never overtake an older one that is already host-eligible or grant-waiting. Only older tickets can go first, and that set is fixed and finite (bounded overtaking).

**Shutdown:** `aclose()` sets `closing` synchronously and wakes every waiter. After that, nothing is admitted or granted, no new connection is dialled, and no request bytes are written on any connection, new or reused. The pool is closed exactly once.

### Assumptions and limitations
| # | Assumption or limitation | Consequence or remedy |
|---|---|---|
| A1 | Every exchange ends in finite time (timeouts, cancellation-safe waits). It fails only if synchronous code blocks the event loop. | Liveness (every request eventually completes) depends on it; the no-overtaking guarantees don't. |
| L1 | **Network-specific NAT64 prefixes can't be identified.** Only the well-known `64:ff9b::/96` is unwrapped. | Assumes the backend doesn't run on an IPv6-only DNS64 network whose NAT64 prefix reaches internal IPv4. If it does, add that prefix to the block list in `net_guard.py` or disable IPv6 fetching. |
| L2 | Canonical dedup can map distinct request URLs to one hash. | Matching only. Fetches always use the original URL. |
| L3 | Fairness is **age-ordered, not equal-share**: an older backlog on one host goes first. | Newer work never overtakes. |
| L4 | **No wall-clock bound** on waiting or completion is promised or tested. | Only bounded overtaking, plus liveness under A1. |
| L5 | Relies on httpcore writing request bytes via `stream.write` in the caller's task, over HTTP/1.1. | Pinned and tested; HTTP/2 stays off; re-review on upgrade. |
| L6 | Spacing seen by a server differs from the client-side guarantee by network-latency variance. | Client side is exact (FakeTime tests); wire tests allow 10 ms. |
| L7 | Per-host connection setup is serialised (admission capacity 1). | Several requests to one host can still be *active* at once. |
| L8 | 6to4 and Teredo are blocked, and any mixed public/private DNS answer is refused. | Rare legitimate hosts may be unreachable. |
| L9 | robots "unavailable" means disallow (RFC 9309). | Cached for 10 minutes only. |
| L10 | `notify_all` wakes every waiter, which re-checks. | Fine at this scale (tens of requests). |
| L11 | `concurrency=1` means a slow robots.txt request occupies the only active-exchange permit. | Other origins wait for that permit (not for the robots lock). Use `concurrency ≥ 2` to overlap. |

### Tests (all local, no internet)
| File | What it proves |
|---|---|
| `test_urls.py` | Rejection rules; the request-target table; canonical-only normalisation; redaction. |
| `test_net_guard.py` | Policy table; IP-literal-only dialling; mixed/scoped answers; DNS rebinding; peer verification; retries through the guard. |
| `test_tls_hostname.py` | Uses a test CA and a `good.test` certificate under `tests/fixtures/tls`. |
| `test_safe_transport.py` | Version/pool guards; HTTP, HTTPS and redirect paths; proxy environment ignored; lifecycle; shutdown races. |
| `test_decoding.py` | Bombs, malformed and truncated streams, concatenated gzip. |
| `test_fetcher.py` | Redirect revalidation; wire preservation; limits; cancellation; spacing measured by server timestamps; log redaction. |
| `test_robots.py` | Outcomes, cache, single flight, the 512 KiB stop; no deadlock with `concurrency=1`. |
| `test_scheduling.py`, `test_timer.py`, `test_tickets.py`, `test_fairness.py` | Deterministic `FakeTime` tests, including tests where the Condition's wake order deliberately differs from age order. |

## Extraction, chunking, ranking and source quality (Phase 3 Stage 3)
Pure, offline code: no network, no LLM, no database. It receives only a `FetchResult` produced by
`SafeFetcher`. Persistence is Stage 5 (see the column mapping in `docs/database.md`).
```
FetchResult ─► tools/extract.py ─► tools/text.py ─► tools/chunking.py ─► tools/ranking.py (BM25)
                                                                      └► tools/evidence.py (selection)
            └─► tools/quality.py (query-independent signals)
```

### Extraction (`tools/extract.py`, `tools/text.py`)
- **Formats:** HTML/XHTML go through `trafilatura.extract(..., output_format="xml")`. Its structured XML is parsed with the stdlib into blocks: headings with their level, paragraphs, `- ` list items, and ` | ` table rows. `text/plain` is split on blank lines. Any other type gives `unsupported_type`.
- **Never fetches:** trafilatura only ever receives bytes or a string. A test asserts that only `trafilatura.extract` and `__version__` are used.
- **Never raises:** malformed or empty input yields `ExtractionFailure("extraction_empty")`.
- **Decoding:** a declared, known charset is decoded with `errors="replace"`. Otherwise trafilatura detects the encoding, honouring the page's own `<meta charset>`.
- **Metadata:** title, date and canonical URL come from trafilatura. Language comes from `<html lang>`, because trafilatura's XML doesn't carry it.
- **Normalisation:** NFC, not NFKC, so ligatures, fullwidth forms and superscripts are kept. Control characters, zero-width characters, BOM and soft hyphens are removed. Whitespace inside a block collapses to a single space. Blocks are joined by exactly `"\n\n"`. `content_hash` is the sha256 of the final text.
- **Bounds:**
  - input ≤ `max_bytes` (Stage 2);
  - output ≤ `min(PL_FETCH__MAX_TEXT_CHARS, 500 000)`, cut at a whole block, with `truncated` recorded;
  - at most 10 000 blocks.
- **Event loop:** `extract_async` runs extraction in a worker thread.
- **Consent filter:** an exact-phrase list ("we use cookies", "accept all cookies", …) drops short blocks of 300 characters or fewer. Headings and longer text about cookies are kept.

**Measured memory (trafilatura 2.3.1, Windows, isolated `python -I` process, `GetProcessMemoryInfo`):**

| Point | Working set |
|---|---|
| Baseline (proofloom fetcher imported) | 42.1 MB |
| After `import trafilatura` | 51.9 MB (+9.8) |
| After all extractions + `gc.collect()` | 66.6 MB (+24.5 retained) |
| **Peak** (OS-tracked, all spikes included) | **99.5 MB (+57.4)** |

The workload was ten ~53 KB pages ×10, a 1.49 MB page ×20, and a 2 MB page (the `max_bytes` cap) ×5. The pages were synthetic and generated at those sizes. The gate was a peak increment of at most 150 MB.

### Chunking (`tools/chunking.py`)
- **Verbatim spans:** every chunk is a span of the stored text, so `chunk.text == text[start:end]` always holds. The chunker never cleans or rewrites text.
- **Size:** `len(chunk.text) ≤ PL_EVIDENCE__CHUNK_CHARS` always holds.
- **Packing:** whole blocks are packed together. A heading always starts a new chunk.
- **Long blocks:**
  - A block too long for one chunk is split at sentence ends: `.!?` followed by whitespace, or `。！？`.
  - A sentence too long for one chunk is cut at the last space. Unbroken text is cut at the limit, but never inside an emoji ZWJ sequence, a skin-tone modifier, a variation selector or a combining mark.
- **Overlap:** only between pieces of the same split block, at most `PL_EVIDENCE__CHUNK_OVERLAP` characters, always starting at a sentence. There's never overlap across blocks or headings, and chunks always make progress.
- **`heading_path`:** built only from heading blocks that are present in the extracted text. Nothing is inferred; the page title isn't added. `heading_in_text` marks a chunk that begins with its own heading.
- **Repeats:** a chunk whose text and `heading_path` both equal the previous chunk's isn't emitted. Its offsets are kept on the surviving chunk as `repeat_count` plus up to 16 `repeat_spans`.
- **Limits and ids:**
  - at most 256 chunks per source, with `truncated` set when that's reached;
  - `chunk_id = content_hash[:16]:index`;
  - `chunker = "chunk-v1/<chars>/<overlap>"`.

### BM25 (`tools/ranking.py`) and selection (`tools/evidence.py`)
- **Tokeniser** (for matching only): NFKC + casefold, then `\w+`. Single characters are dropped unless they're digits. An English stopword list is removed. No stemming.
- **Scoring:**
  - Okapi BM25 with `k1 = 1.2`, `b = 0.75` and Lucene's IDF `ln(1 + (N − df + 0.5)/(df + 0.5))`, which is never negative.
  - Each chunk is indexed as one token list: its text, then its heading context. `tf`, `|d|`, `avgdl` and `df` all come from that same list, so heading terms count like body terms. Each heading counts once per chunk.
- **Corpus:** one task's non-duplicate sources. Raw scores are comparable only within that task.
- **Ties:** broken deterministically by (−score, source position, chunk index).
- **Selection:** greedy in rank order.
  - per-source cap;
  - no character overlap within one source;
  - one copy of each `passage_hash` per task;
  - per-task cap;
  - optional `min_relative_score` (unvalidated, off by default).
- **Scores kept separate:** `ranking_score` is the raw score; `relevance_score` is raw ÷ best in the task, between 0 and 1. Neither is a probability.
- **Task-level duplicates:** the first source with a given `content_hash` is kept. Later ones become `duplicate` / `duplicate_content`, with `duplicate_of` set. They're excluded from the corpus and produce no evidence.

### Source quality (`tools/quality.py`)
- **`source_type`:** a heuristic site-kind label using the existing `SourceType` values only. It isn't a trust rating.
- **Rule order:**
  1. `government` (`.gov`/`.mil`, `gov.<cc>`);
  2. `academic` (`.edu`, `ac.<cc>`, listed domains);
  3. `documentation` (`docs.`/`developer.` first label, listed domains);
  4. `news`, `blog`, `forum` (listed domains);
  5. `article` if a date was extracted;
  6. otherwise `other`.

  Matching is on whole labels, so `gov.evil.com` and `notreddit.com` don't match.
- **Signals:** facts only. `https`, publication date and `age_days`, sizes, extraction ratio, language, title present, truncation flags (`extraction_truncated`, `body_truncated`), `redirect_count` and the matched rule. These are observations, **not quality scores**. Ranking (BM25), evidence selection and any later trust decision don't read them; any future use must be designed and evaluated separately.
- **No score:** there's no aggregate score or threshold, and nothing task-relative. Quality is never mixed with relevance.

### Known limitations
| # | Limitation | Effect |
|---|---|---|
| X1 | **CJK and other scripts written without spaces are not meaningfully searchable.** `\w+` turns each unbroken run, often a whole sentence, into one token. A query matches only if it contains that exact run. | BM25 gives essentially no useful retrieval for Chinese, Japanese or Thai. A language-specific tokenizer (segmenter or character n-grams) would be needed; none is included. |
| X2 | **Code blocks lose their line breaks during extraction** (whitespace is collapsed into one line). The chunker can't restore them. | Code passages are readable but not layout-faithful. |
| X3 | **trafilatura 2.3.1 strips ZWJ/ZWNJ (U+200D/U+200C) from HTML** (`utils.remove_control_characters`). | Emoji code points survive but family/profession sequences come apart. Arabic, Persian and Indic text loses joiner hints. Our normaliser, the chunker and the `text/plain` path keep them. |
| X4 | Precision mode can drop short legitimate sections, such as a forum page's `h1` or author lines. | `heading_path` is then shorter. It's never filled in. |
| X5 | JavaScript-rendered pages yield `extraction_empty`. | There's no headless browser. |
| X6 | Sentence detection is punctuation-based. | "e.g. " can end a sentence inside a long paragraph. |
| X7 | BM25 is lexical only: no synonyms, no stemming, English stopwords only. | Paraphrased evidence can be missed. |
| X8 | The cookie/consent filter is a short exact-phrase list. | Unusual banners can survive. |
| X9 | `source_type` lists are short and illustrative. | Most hosts end up as `article` or `other`. |

### Tests (all local, no internet)
| File | What it proves |
|---|---|
| `test_extract.py`, `test_text.py` | Boilerplate and secret removal; decoding paths; truncation at block boundaries; consent filter; Unicode; no socket use; the X3 limitation pinned. |
| `test_chunking.py` | Span invariant; size bound; sentence splitting; overlap rules; heading paths only from present headings; repeats and their offsets; Unicode-safe cuts; a randomised invariant check. |
| `test_ranking.py` | A hand-computed 3-chunk BM25 example (to 1e-12); heading counted once in `tf` and `|d|`; IDF never negative; deterministic ties. |
| `test_evidence_selection.py` | Task-level duplicates excluded from the corpus; caps; no overlap; passage dedup; raw vs relative scores; source-position links. |
| `test_quality.py` | Every mapping row; look-alike hosts; only existing enum values; signals JSON-safe with no score or task-relative keys. |
| `test_research_flow_offline.py` | Real `SafeFetcher` path (only the test-only resolver/loopback injection) → extract → select → quality. Production defaults still block 127.0.0.1 with zero connections. |
| `test_safe_transport.py` (audit) | Network-capable imports are confined to an allowlist (`net_guard`, `fetcher`, `robots` (URL type), `urls`, `llm/ollama`, and since Stage 4 `search/searxng`). trafilatura is used for extraction only. No `urlopen`/`set_url`/`fetch_url`/raw sockets. The only HTTP clients are the two operator-configured endpoints (local LLM, SearXNG), both with `trust_env=False`. |

## Search providers (Phase 3 Stage 4)
`proofloom/search/` **discovers URLs only**. A provider sends the query to its one configured endpoint and returns untrusted candidate URLs plus display metadata. Nothing in the package fetches a result page, resolves a result host or follows a result URL. Pages are fetched, if at all, by `SafeFetcher`, which re-applies every Stage 2 rule (DNS/IP binding, redirects, robots, limits).
```
query ─► normalize_query ─► provider.search (SearXNG JSON | ddgs.text) ─► RawHit (untrusted)
      ─► normalize_hits (parse_fetchable, IP-literal policy, dedup by url_hash, ranks) ─► SearchHit
      ─► (Stage 5) task_sources rows ─► SafeFetcher.fetch(hit.url) ─► Stage 3 extraction ...
```

### Modules
| File | Role |
|---|---|
| `types.py` | `RawHit` (untrusted, any types), `SearchHit` (url in request form, `url_hash`, `rank`, `provider_rank`, `provider`, title/snippet/engine), `RejectedHit`, `SearchResponse`. Field names match `task_sources`. |
| `errors.py` | `SearchError(reason, status, retryable)` and its subclasses. Messages are fixed reason codes. Provider exceptions are re-raised `from None` (their text can echo the query or internal addresses). |
| `normalize.py` | Pure and deterministic. Query rules, per-hit validation, dedup, ranking, `merge_responses`. |
| `service.py` | `SearchService`: pacing, deadlines, bounded retries, cancellation, logs. |
| `searxng.py`, `ddgs_provider.py` | Adapters. |
| `factory.py` | `build_search_provider` / `build_search_service`. Adapters are imported lazily. |

### Query and result rules
- **Query:** must be a `str`. C0/C1 controls are rejected; tab and newline count as whitespace. Bidi controls are removed, then NFC and whitespace collapsing. Engine directives are neutralized: `!bang` / `!!bang` tokens and `:lang` tokens are dropped, and a leading `\` (DuckDuckGo's "go to first result") is stripped. The result must be 1 to `max_query_chars` long. The normalized query is what's sent and logged (as a hash only).
- **Hit URL** (reason codes match `FetchFailureReason` / `task_sources.reason`). Checks, in order:
  - Must be a non-empty `str`, otherwise `malformed_hit`.
  - No whitespace/controls/bidi characters and at most 2048 characters, otherwise `invalid_url`.
  - One level of DuckDuckGo's `duckduckgo.com/l/?uddg=` wrapper is unwrapped (only when exactly one `uddg` value is present).
  - Then `parse_fetchable(url, fetch.allowed_ports)`: scheme, credentials, port, blocked names, numeric IP spellings.
  - IP literals must pass `is_public_address` (`blocked_address`). This is an early copy of the connect-time policy, which still applies.
  - Hosts of the provider itself are dropped as `provider_internal`.
  - No DNS lookups at search time.
- **Dedup and ranking:** by `url_hash` (the canonical form); the first occurrence wins, later ones are `duplicate`. Ranks run 1..n in provider order. Processing stops after `max_results` *accepted* hits, so rejected items never use up slots, and at most 100 raw items are examined. `merge_responses` interleaves several queries by (rank, query position), dedups again and re-ranks.
- **Text:** title (300 characters) and snippet (1 000) get NFC, control/invisible/bidi removal and whitespace collapsing. Non-string optional fields become `None`; they never reject a hit.
- **Determinism:** identical raw provider output always gives identical hits, ranks and rejections. Live engine results are not deterministic.
- **Snippets are untrusted text and never evidence.** Evidence comes only from fetched pages (prompt-injection relevance for later LLM stages).

### Service behavior (`SearchService`)
- **Pacing:** provider-call starts, retries included, are at least `min_interval_seconds` apart, also under concurrency (one FIFO lock around the start slot). A caller cancelled while waiting takes no slot. Per process only.
- **Deadline:** each attempt runs under `asyncio.timeout(timeout_seconds)`. Waiting for a slot or a backoff is outside the attempt; the caller's task deadline bounds it.
- **Retries:** at most `max_retries` (0–2), only for `retryable` errors: timeouts, 429/rate-limit, connection failures, 5xx and transport errors. Backoff is `retry_backoff_seconds · 2^n`, capped at 30 s. Never retried: config, query, malformed-payload, redirect, 4xx, busy and closed errors, and cancellation. A deadline timeout is retryable only when the provider says so (`timeouts_retryable`).
- **Unexpected exceptions** from a provider become `SearchProviderError("provider_error")`; only the exception type is logged.
- **Logs:** provider, `query_sha` (first 12 hex characters of sha256), `query_chars`, attempt, reason, counts and elapsed time. Never the query or a URL.

### SearXNG (`searxng.py`)
- **Setup:** run your own instance, e.g. the official container bound to `127.0.0.1:8888`. Enable JSON in its `settings.yml` (`search: formats: [html, json]`); otherwise it answers 403, which maps to `json_format_disabled`. Then set `PL_SEARCH__PROVIDER=searxng` and `PL_SEARCH__SEARXNG_URL=http://127.0.0.1:8888`. A path prefix (`https://host/searx`) is supported. Credentials, query and fragment are refused at startup.
- **Request:** `GET {searxng_url}/search?q=…&format=json&pageno=1&categories=general&safesearch=0|1|2[&language=…]`. The endpoint is fixed at construction and never derived from a result.
- **Trust model:** like the Ollama URL, it is an operator-chosen service, so it doesn't go through `SafeTransport`, whose SSRF policy is for untrusted page URLs and would correctly refuse loopback. The httpx client is locked down instead:
  - `trust_env=False`: no proxy env, netrc or env certificates;
  - `follow_redirects=False`: any 3xx is `redirect`, which also stops "external bang" redirects;
  - cookies are cleared after each response;
  - `Accept-Encoding: identity`, and encoded responses are refused, so no decompression bomb;
  - `max_response_bytes` is checked against the declared length first, then while streaming;
  - `application/json` only, strict UTF-8, checked top-level shape;
  - malformed items are rejected one by one.
- **Status map:** 3xx → `redirect`, 403 → `json_format_disabled` (config), 429 → `rate_limited`, 5xx → `http_5xx` (retryable), any other non-200 → `http_error`.
- **Limitations:** no authentication support, and one results page only. `unresponsive_engines` isn't surfaced. SearXNG's own upstream engines can still rate-limit or block it.

### DuckDuckGo via `ddgs` (`ddgs_provider.py`): enabled, hardened for ddgs 9.16.1
- **Status:** `ddgs==9.16.1` and `primp==2.0.1` are installed, pinned and listed in `AUDITED_DDGS_VERSIONS`. Any other installed version is refused (`provider_not_audited`); an upgrade of either package needs a new audit. Only the `duckduckgo` backend is accepted (the one audited engine); any other name is `unknown_backend`.
- **Hardening.** Every call runs these steps in the worker thread. Any deviation fails closed with `SearchConfigError`; there is no fallback client and no unprotected path.
  1. **Proxy environment refused:** if any of `DDGS_PROXY`, `PRIMP_PROXY`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` is present (any case, any value, empty included), the call fails with `proxy_env_set`. Only variable *names* are logged, and the environment is never modified. `NO_PROXY` alone is fine. The check runs on the event-loop side (no thread is started) and again in the worker before and after the client is built.
  2. **Pinned internals:** `DDGS(proxy=None, timeout, verify=True)`, then the single engine via `DDGS._get_engines("text", "duckduckgo")`.
  3. **Structure validated:** the engine is exactly `ENGINES["text"]["duckduckgo"]`, a `BaseSearchEngine` with the right `name`/`category`; its `http_client` is exactly `ddgs.http_client.HttpClient`; that client is exactly `primp.Client`; `DDGS._proxy is None`; the engine cache holds only that engine. A mismatch is `ddgs_internal_mismatch`.
  4. **primp locked down:** `primp_client.proxy = None` and `primp_client.follow_redirects = False`, then both are read back.
  5. **Same instance:** a second `_get_engines` call must return that same hardened instance, because `.text()` resolves engines from the same cache. Only then is `.text()` called.
  6. **Re-check after `.text()`:** if the state changed (redirects re-enabled, proxy set, an extra engine such as an `auto` fallback, or a swapped client), the results are discarded with `ddgs_internal_mismatch`.
- **Empty results are ambiguous:** ddgs raises exactly `DDGSException("No results found.")` both for a genuine empty result and when the engine answered non-200, which includes rate limiting (202/403/429/5xx). That exact exception is mapped to an **empty result**. **A rate limit therefore can't be told apart from zero hits**, and `RatelimitException` is never raised by 9.16.1. Any other `DDGSException`, including one carrying the same text plus extra arguments, stays `provider_error`. `TimeoutException` is `timeout` (retryable).
- **Boundary:**
  - Only `_get_engines` and `text` are called on the client. Never `extract` (which fetches arbitrary URLs), images, news or videos.
  - ddgs receives only the query string. The engine POSTs to `https://html.duckduckgo.com/html/`; result pages are fetched, if at all, by SafeFetcher.
  - `ddgs.ddgs` and `ddgs.http_client` are imported lazily in the worker thread. Building the provider reads package metadata only, and `ddgs`/`primp` stay out of `sys.modules` until the first search.
- **Own HTTP client:** primp is outside the Stage 2 guard. It only ever contacts DuckDuckGo's endpoint, and with redirects off a 3xx answer is not followed (it ends as an empty result). It uses primp's built-in TLS roots; `SSL_CERT_FILE`/`PRIMP_CA_BUNDLE` handling was not probed. It impersonates a random browser (`impersonate="random"`, set by ddgs).
- **Threads:** ddgs is synchronous, so calls run in a dedicated one-thread executor (A1: the event loop is never blocked) and are serialized by a lock. A fresh `DDGS` client is built per call (no cookies carried over). primp's timeout is 80 % of `timeout_seconds`.
  - When the deadline passes first, the worker can't be killed. It finishes on primp's timeout, the timeout is reported as **not retryable**, and calls made meanwhile get `provider_busy` without reaching ddgs.
  - `aclose()` never waits for a worker. At interpreter exit Python joins it, which is bounded by primp's timeout.
- **Results:** `href`/`title`/`body` map to a `RawHit`. ddgs URL-unquotes `href` and drops `y.js` ads. The scheme-relative `//duckduckgo.com/l/?uddg=` wrapper is unwrapped by the normalizer. Because ddgs unquotes the whole `href` *before* we unwrap, a target URL whose own query contains `&` loses everything after it; the first parameter survives.
- **Not applied by this backend:** `safesearch` (the `duckduckgo` engine sends only `q`, `b`, `l`).
- **Audit record** (source review plus local-only loopback probes, 2026-11-06): proxy env honored by primp despite `proxy=None` (mitigated by steps 1 and 4); redirects followed to any host incl. loopback (mitigated by step 4); unknown backend silently becomes `auto` (mitigated by the allowlist and step 3); no telemetry, file writes or subprocesses; no environment reads other than `DDGS_PROXY` in ddgs itself; import adds about 4.7 MiB working set; dependency tree adds only `primp` (`click` and `lxml` already present; httpx/httpcore pins unchanged).
- **Caveats:** ddgs scrapes a public search engine without an official API. Expect throttling (seen here as empty results), changing HTML (which would surface as empty results or a parse failure), and terms-of-use constraints. Keep `min_interval_seconds` >= 2.

### Limitations
| # | Limitation | Consequence |
|---|---|---|
| S1 | Pacing, retries and the ddgs worker are **per process**. | Several backend processes don't coordinate their search rate. |
| S2 | A ddgs worker past its deadline can't be cancelled. | The provider reports `provider_busy` until it ends (bounded by primp's timeout). |
| S6 | DDGS rate limits look like empty results. | A throttled search returns no hits instead of an error; callers can't retry on it. |
| S7 | The DDGS hardening depends on ddgs 9.16.1 internals (`_get_engines`, `_engines_cache`, `_proxy`, `http_client.client`). | Pinned exactly; any change fails closed (`ddgs_internal_mismatch`); upgrades need a new audit. |
| S3 | Only DuckDuckGo's `uddg` wrapper is unwrapped. | Other wrapper URLs are kept as is; SafeFetcher validates every redirect hop they lead to. |
| S4 | Rejected URLs on ports outside `fetch.allowed_ports` report `port_not_allowed` even when the host is also private. | The first failing rule is reported. |
| S5 | Live provider behavior isn't tested here. | Opt-in web runs are Stage 7 (separate approval). |

### Tests (all local, no internet)
Every search test module uses `no_external_dns` (from `tests/unit/search_fakes.py`), which fails on any non-loopback name resolution.

| File | What it proves |
|---|---|
| `test_search_normalize.py` | Query table and directive neutralization; each rejection reason (schemes, credentials, ports, blocked names, numeric IPs, private/metadata/IPv6-mapped literals, provider-internal); request form kept; `uddg` unwrapped once and re-validated; canonical dedup; dense ranks; the `max_results` cut; malformed optional fields; text caps; determinism; merge. |
| `test_search_service.py` | Retry matrix (retryable vs never-retried); doubling backoff; deadline (retryable or not, per provider); cancellation during an attempt, a backoff and a slot wait; start spacing under concurrency (manual clock and real clock); close semantics; logs free of query text and URLs. |
| `test_search_searxng.py` | Request shape; fixed endpoint; no cookies; fixture parsing and the end-to-end hits; malformed JSON (incl. recursion and int bombs); status/content-type/encoding matrix; byte cap (declared and streamed); transport-error mapping; locked-down client; real loopback socket with hostile proxy env vars; redirect not followed on the wire. |
| `test_search_ddgs.py` | **Fake binding** (strict replica of the pinned internals): every proxy variable in upper and lower case refused before any client or thread, also when set after the loop-side check; values never logged; environment unchanged; the client's state *at `.text()` time* is proxy `None`, redirects off; 23 internal-API changes each fail closed before `.text()` with no second client; state changes during `.text()` discard results; exact "No results found." -> empty, anything else stays an error; threads, deadline/busy, close, cancellation. **Real package** (only `HttpClient.request` replaced by a local recorder): the real `primp.Client` has proxy `None` and redirects off at request time; one POST to the DDG HTML endpoint; fixture parsed end to end; non-200 -> empty; timeout/transport mapping; proxy env and an internal change block every request; unknown backend refused instead of `auto`; building the provider doesn't import ddgs. |
| `test_search_boundaries.py` | AST import allowlist per module (httpx only in `searxng.py`; no sockets/other clients/ddgs static import/fetcher); no extract/download/crawl calls; only `_get_engines`/`text` are called on the ddgs client, constructed once with `proxy=None`, `verify=True`; the `proxy = None` / `follow_redirects = False` assignments are present; `import_module` only in `load_ddgs_binding`, for `ddgs.ddgs` and `ddgs.http_client`; the SearXNG client is built locked down with one request site to `self.endpoint`. |
| `test_search_flow_offline.py` | Local SearXNG stand-in → `SearchService` → hostile hits rejected with no contact to any result host → accepted hits fetched **only** via `SafeFetcher` (Stage 2 test injection) → extract → select → quality; passages never come from snippets; production fetcher defaults still block loopback; multi-query merge. |

## Acquisition pipeline (Phase 3 Stage 5)
`research/pipeline.py` (`TaskAcquisition.run(owner_id, task_id, queries=None, rerun=False)`) turns one research task into persisted candidates, sources and evidence. It makes no LLM calls; Phase 4 agents will supply the queries. Persistence goes through the `AcquisitionStore` protocol (`research/store.py`): `SqlAcquisitionStore` for PostgreSQL (`research/sql_store.py`, over `database/repositories/`), or the in-memory `FakeStore` in the unit tests, which enforces the same constraints.
```
begin (tx) ─► search (network) ─► record candidates (tx) ─► cache lookup (tx)
         ─► fetch + extract + quality (child tasks, network) ─► select_evidence (CPU)
         ─► finish (ONE tx: upsert sources, outcomes, evidence, events, task status)
```
No transaction spans network I/O.

### Executions and event idempotency
- `research_tasks.result_summary.execution` numbers each logical run of a task.
- **Task status decides what a run does:**

  | Status | Run |
  |---|---|
  | `pending` | Starts execution n+1. |
  | `running` (interrupted: crash or cancellation) | **Resumes** execution n with its stored candidates; no second search if they were recorded. |
  | `completed` / `failed` | Returns the stored report and does no work, unless `rerun=True`. |
  | any, with `rerun=True` | Starts n+1 and deletes the task's previous links and evidence; earlier events stay as history. |
  | `skipped` | Refused. |

- **Event keys** are `{task_id}:x{n}:{slot}`. Slots name a *fact*, not an outcome: `task.started`, `search`, `source:{rank}`, `evidence`, `task.finished`. A retry of execution n therefore can't add a duplicate or contradicting event, and `task.completed`/`task.failed` share one slot.
- **Outcome events are atomic with their facts:** they are written in the finish transaction, so an interrupted execution leaves none.
- **Stale runners:** writes apply only while the task is `running` with the same n, under a row lock. Otherwise the store raises `ExecutionSupersededError`.
- **Live progress (trade-off):** per-source events appear when the task finishes, not as each fetch completes.

### Scheduling, in rank order
- **Cache:** a fresh, layout-valid cached source counts as a success without a network attempt.
- **Starting a fetch:** only while `successes < PL_LIMITS__MAX_SOURCES_PER_TASK`, `attempts < PL_LIMITS__MAX_FETCHES_PER_TASK` and fewer than `PL_FETCH__CONCURRENCY` are in flight. After the attempt limit no fetch is ever started again (later cached candidates may still be used).
- **Untried candidates stay `candidate`.**
- **Completions are consumed one at a time, lowest rank first,** then the free slot is refilled. So what is attempted and persisted is a deterministic function of the per-candidate outcomes, never of completion timing. The cost is head-of-line waiting behind a slow lower rank, bounded by the fetch timeout.
- **Successes beyond the cap:** in-flight successes that arrive after the cap are kept as sources but become `rejected` / `source_limit`. The kept set is always the first N by rank.

### Deadline (`PL_LIMITS__MAX_TASK_SECONDS`)
One absolute deadline covers the run. When it expires during the fetch phase:
1. Completed results are kept.
2. Outstanding child tasks are cancelled **and awaited**.
3. The expired timeout context is left.
4. The outcome is persisted in a fresh transaction.

The outcome is either `completed` with `result_summary.partial = true`, or `failed` / `task_deadline` when nothing succeeded. Cancelled in-flight candidates are `failed` / `task_deadline`; never-started ones stay `candidate`. A deadline during search fails the task (`task_deadline`) before any candidate is stored. Outer cancellation and fetcher shutdown (`TransportClosedError`) persist nothing and leave the task `running` (resumable). An extraction thread already running can't be interrupted; it's bounded by `PL_FETCH__MAX_BYTES`.

### Outcomes
| Result | `task_sources` |
|---|---|
| Fetched, extracted, kept | `fetched` (`relevance_raw`, `evidence_count`) |
| Reused from the cache | `cached` |
| Same content as an earlier candidate | `duplicate` / `duplicate_content` |
| Policy fetch failure (SSRF, robots, type, size, …) | `rejected` / its reason |
| Technical fetch failure | `failed` / its reason (`http_<status>` for HTTP errors) |
| Extraction failure | `failed` / `extraction_empty` … |
| Beyond the source cap | `rejected` / `source_limit` |
| Cut off by the deadline | `failed` / `task_deadline` |
| Unexpected attempt error | `failed` / `internal_error` (type logged only) |
| Rejected by the search layer | `rejected` / its reason (`search_rank` NULL) |

**Task status:**
- `completed` when at least one source is usable.
- Otherwise `failed`, with reason `search_<reason>`, `no_search_results`, `no_usable_sources` or `task_deadline`.

Events and logs carry counts, ranks, `scheme://host`, reason codes and query hashes only, never page text, titles, full URLs or query text.

### Development CLI (`python -m proofloom.cli`)
| Command | Effect |
|---|---|
| `run-task --user EMAIL --question TEXT [--query Q ...]` | Creates a dev project/job/task and runs it. **Database and live network.** |
| `rerun-task --user EMAIL TASK_ID` | Runs an existing task as a new execution. |
| `show-task --user EMAIL TASK_ID` | Status, summary and candidate links (owner-scoped). |
| `purge-source-text --older-than-days N (--dry-run \| --yes)` | Retention (see `docs/database.md`). |
| `run-job --user EMAIL --topic TEXT [--description TEXT] [--auto-approve]` | Creates a dev job and runs the agent driver (Phase 4). **Database, Ollama and live network.** Stops at the plan approval unless `--auto-approve`. See `docs/agents.md`. |
| `resume-job --user EMAIL JOB_ID [--auto-approve]` | Runs the driver again; finished steps are reused. |
| `decide-plan --user EMAIL JOB_ID (--approve \| --reject) [--feedback TEXT]` | Decides the job's pending plan approval. |

The CLI always runs on the selector loop. Errors print the exception class only.

### Limitations
| # | Limitation | Consequence |
|---|---|---|
| P1 | Per-source events are written at finish, not live. | SSE (Stage 6) shows progress per task phase, not per fetch. |
| P2 | Head-of-line waiting behind a slow lower-ranked fetch. | Bounded by `PL_FETCH__TOTAL_TIMEOUT_SECONDS`; the price of determinism. |
| P3 | One runner per task is assumed. | A second runner serializes on the row lock and fails as superseded; there's no lease or heartbeat. |
| P4 | Fetched sources are persisted only at finish. | A crash during the fetch phase loses that phase's downloads, and the retry fetches again. |
| P5 | A refetch replaces global text. | Older evidence keeps its passages; offset checks need a matching `source_content_hash`. |
| P6 | Two URLs redirecting to one page are two sources. | Deduplicated per task by content hash only. |

### Tests
| File | What it proves |
|---|---|
| `test_research_mapping.py` | Every `FetchFailureReason` mapped; cached sources re-chunk **identically** (5 fixtures, through JSON); 13 corrupt-layout variants refused; row builders (identity, offsets, `source_content_hash`, JSON-safe). |
| `test_research_pipeline.py` | FakeStore + scripted provider + scripted fetcher. Happy path and transaction order (no tx during network I/O); search-rejected rows; failures and reasons; content duplicates; cache hit, stale, purged, no layout, TTL 0; **scheduling boundaries with gates** (success cap, in-flight `source_limit` by rank, attempt cap with later cache hits, any concurrency, failure replacement, identical results for three different completion orders, run-to-run determinism); **deadline** (partial, all-failed, during search, children cancelled and awaited before the finish tx, no leftover tasks); outer cancellation then resume; **executions** (no-op on finished, rerun = new keys, retry after a crash in two places with no duplicate events, stale runner refused); ownership; D6 across tasks of one job vs. other jobs; no leaks in events or logs. |
| `test_cli.py` | Dispatch, usage errors, purge safety (`--dry-run`/`--yes` required, negative days refused), selector loop, sanitized errors, `python -m proofloom.cli --help`. |
| `tests/integration/test_research_pipeline_db.py` | PostgreSQL `_test` DB: pipeline end to end; retry/rerun key uniqueness; stale runner under the row lock; ownership; D6; the residual rule rolls back the whole finish; cross-job evidence rejected by the FK; two concurrent pipelines on one source; JSONB layout round trip and cached re-chunking; purge; event `seq` paging. |

## Full Docker stack
```powershell
docker compose --profile full up -d --build     # backend on 127.0.0.1:8000
```
The container reaches Ollama on the host at `http://host.docker.internal:11434`. If that connection is
refused, Ollama is probably listening only on 127.0.0.1. Setting the Windows environment variable
`OLLAMA_HOST=0.0.0.0` and restarting Ollama fixes it. This changes system configuration, so decide
deliberately. It's not needed for the native workflow.

## Memory tuning (8 GB machines)
Measured idle footprint: Postgres container ~42 MiB, backend container ~71 MiB.
Optional settings, all **system-level changes you apply yourself**:
- **Cap the Docker/WSL VM.** By default it may take up to ~4 GB. Create `%UserProfile%\.wslconfig`:
  ```ini
  [wsl2]
  memory=2GB
  ```
  Then run `wsl --shutdown` and restart Docker Desktop.
- **Ollama.** Set the user environment variables `OLLAMA_MAX_LOADED_MODELS=1` and
  `OLLAMA_NUM_PARALLEL=1` so only one model is resident and generations run one at a time.
- Close heavy browser sessions while research jobs run.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| Every DB connection takes ~8 s | `localhost` resolves to IPv6 `::1` first, but the container publishes on IPv4. Use `127.0.0.1` in DB URLs, as `.env.example` does. |
| `port is already allocated` on 5432 | A native PostgreSQL is installed. Compose uses host port 5433 (`POSTGRES_HOST_PORT`). |
| `Psycopg cannot use the 'ProactorEventLoop'` | Start the server with `python -m proofloom` (see above). |
| `PL_AUTH__JWT_SECRET must be set` | Add a secret to `.env`. |
| Integration tests skipped | Run `docker compose up -d postgres`. The skip reason is printed in the summary. |
| `/health/llm` → `unavailable` | Start Ollama. Check that `PL_LLM__BASE_URL` uses `127.0.0.1`. |
| `/health/llm` → `model_not_installed` | `ollama pull <PL_LLM__CHAT_MODEL>`, or fix the tag (`ollama list`). |
| `LLMResourceError` (not enough memory) | Close other apps. The model needs ~2 GB free. |
