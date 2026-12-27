"""DuckDuckGo adapter over the third-party ``ddgs`` package, HARDENED for ddgs 9.16.1 / primp 2.0.1.

Why hardening is needed (audit, docs/development.md "Search providers"): ddgs talks to the
engine through its own HTTP client (``primp``), outside the Stage 2 guard, and

* ``DDGS(proxy=None)`` falls back to ``DDGS_PROXY``; primp honours ``HTTP(S)_PROXY``,
  ``ALL_PROXY`` and ``PRIMP_PROXY`` from the environment;
* primp follows redirects by default (up to 20, to any host, loopback included);
* an unknown backend silently falls back to ``auto`` (every engine).

What this adapter does, per call, in the worker thread:

1. Refuses to run (``SearchConfigError("proxy_env_set")``) if any proxy variable is present,
   case-insensitively and whatever its value. The environment is never modified.
2. Builds ``DDGS(proxy=None, ...)`` and obtains the single ``duckduckgo`` engine through the
   pinned internal ``DDGS._get_engines("text", "duckduckgo")``.
3. Validates the exact internal structure (engine class from ``ENGINES``, ``BaseSearchEngine``,
   ``ddgs.http_client.HttpClient``, ``primp.Client``, an engine cache holding only that engine),
   sets ``primp_client.proxy = None`` and ``primp_client.follow_redirects = False`` and reads both
   back. ANY difference fails closed with ``SearchConfigError("ddgs_internal_mismatch")``; there
   is no fallback client and no unprotected path.
4. Checks that ``_get_engines`` returns that same hardened instance again (``.text()`` takes
   engines from the same cache), re-checks the environment, then calls ``.text()``.
5. Re-verifies the hardened state afterwards; if it changed, the results are discarded.

ddgs reports "No results found." both for genuine empty results and when the engine answered
non-200 (which includes rate limiting): it is mapped to an EMPTY result, so a rate limit cannot
be distinguished from zero hits.

Boundary: only ``_get_engines`` and ``text`` are called on the client (never ``extract``,
``images``, ...); ddgs receives only the query string, never a result URL. The real package is
used only if its installed version is in ``AUDITED_DDGS_VERSIONS``; any upgrade needs a new audit.

Threads: ddgs is synchronous, so calls run in a dedicated one-thread executor (the event loop is
never blocked; assumption A1), serialised by an ``asyncio.Lock``. A thread cannot be killed: past
its deadline the worker is left to finish on its own (bounded by primp's timeout), the timeout is
NOT retryable, and calls made meanwhile fail fast with ``SearchBusyError``. ``aclose()`` never
waits for a worker.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import importlib.util
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from proofloom.core.config import SearchSettings
from proofloom.search.errors import (
    SearchBusyError,
    SearchClosedError,
    SearchConfigError,
    SearchError,
    SearchProviderError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.normalize import MAX_RAW_HITS
from proofloom.search.types import RawHit

logger = logging.getLogger(__name__)

# Versions whose source has been reviewed AND that pass the hardened-adapter tests.
AUDITED_DDGS_VERSIONS: frozenset[str] = frozenset({"9.16.1"})

# Only the audited engine. Its own hosts: results there are ads or internal links.
BACKEND_HOSTS: dict[str, frozenset[str]] = {
    "duckduckgo": frozenset({"duckduckgo.com"}),
}

PROXY_ENV_VARS: tuple[str, ...] = (
    "DDGS_PROXY", "PRIMP_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")

NO_RESULTS_MESSAGE = "No results found."
_MISMATCH = "ddgs_internal_mismatch"
_MAX_INSPECT_BODY_CHARS = 4096
_RATE_LIMIT_BODY_MARKERS = ("too many requests", "rate limit", "ratelimit")


@dataclass(frozen=True, slots=True)
class _ObservedResponse:
    status_code: int
    headers: dict[str, str]
    body_snippet: str


def _extract_headers(resp: Any) -> dict[str, str]:
    raw = getattr(resp, "headers", None)
    if raw is None:
        raw = getattr(getattr(resp, "_resp", None), "headers", None)
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, str):
            out[k.lower()] = v[:256]
    return out


def _attach_observer(http_client: Any) -> Callable[[], _ObservedResponse | None]:
    """Wrap ``http_client.request`` on this single per-call instance to observe HTTP status,
    headers and a bounded body snippet without altering ddgs's security or return contract."""
    orig_request = getattr(http_client, "request", None)
    if not callable(orig_request):
        return lambda: None
    observed: list[_ObservedResponse] = []

    def tracked_request(*args: Any, **kwargs: Any) -> Any:
        resp = orig_request(*args, **kwargs)
        status = getattr(resp, "status_code", None)
        if isinstance(status, int):
            text = getattr(resp, "text", None)
            snippet = text[:_MAX_INSPECT_BODY_CHARS] if isinstance(text, str) else ""
            observed.append(_ObservedResponse(
                status_code=status,
                headers=_extract_headers(resp),
                body_snippet=snippet,
            ))
        return resp

    http_client.request = tracked_request
    return lambda: observed[-1] if observed else None


def _classify_non_200(obs: _ObservedResponse) -> SearchError:
    """Map an observed non-200 HTTP response from duckduckgo to an explicit SearchError."""
    status = obs.status_code
    if status == 429:
        return SearchRateLimitedError("rate_limited", status=status, retryable=True)
    if 500 <= status < 600:
        return SearchProviderError("http_5xx", status=status, retryable=True)
    if status == 202:
        headers = obs.headers
        body_lower = obs.body_snippet.lower()
        if ("retry-after" in headers
                or headers.get("x-ratelimit-remaining") == "0"
                or any(m in body_lower for m in _RATE_LIMIT_BODY_MARKERS)):
            return SearchRateLimitedError("rate_limited", status=status, retryable=True)
        return SearchProviderError("blocked_challenge", status=status, retryable=False)
    if 300 <= status < 400:
        return SearchProviderError("redirect", status=status, retryable=False)
    if status == 403:
        return SearchProviderError("http_forbidden", status=status, retryable=False)
    return SearchProviderError("http_error", status=status, retryable=False)


def proxy_env_vars_set(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Upper-cased names of the proxy variables present (any value, any case)."""
    env = os.environ if environ is None else environ
    wanted = frozenset(PROXY_ENV_VARS)
    return tuple(sorted({key.upper() for key in env if key.upper() in wanted}))


def refuse_proxy_env(environ: Mapping[str, str] | None = None) -> None:
    names = proxy_env_vars_set(environ)
    if names:
        # Variable NAMES only; their values may contain credentials.
        logger.warning("ddgs refused: proxy environment variables present",
                       extra={"variables": list(names)})
        raise SearchConfigError("proxy_env_set")


def _check_installed() -> None:
    """Metadata only: never imports the package."""
    if importlib.util.find_spec("ddgs") is None:
        raise SearchUnavailableError("provider_not_installed", retryable=False)
    try:
        version = importlib.metadata.version("ddgs")
    except importlib.metadata.PackageNotFoundError:
        raise SearchUnavailableError("provider_not_installed", retryable=False) from None
    if version not in AUDITED_DDGS_VERSIONS:
        raise SearchConfigError("provider_not_audited")


# ---------------------------------------------------------------------- the pinned internals


@dataclass(frozen=True, slots=True)
class DdgsBinding:
    """The ddgs 9.16.1 internals the adapter depends on (tests inject a fake binding)."""

    ddgs_cls: type
    engines: Mapping[str, Mapping[str, type]]
    base_engine_cls: type
    http_client_cls: type
    primp_client_cls: type
    error_cls: type  # ddgs.exceptions.DDGSException


def load_ddgs_binding() -> DdgsBinding:
    """Import the real package (worker thread only) and bind the pinned internals."""
    core = importlib.import_module("ddgs.ddgs")
    http = importlib.import_module("ddgs.http_client")
    try:
        binding = DdgsBinding(
            ddgs_cls=core.DDGS, engines=core.ENGINES, base_engine_cls=core.BaseSearchEngine,
            http_client_cls=http.HttpClient, primp_client_cls=http.primp.Client,
            error_cls=core.DDGSException)
    except AttributeError:
        raise SearchConfigError(_MISMATCH) from None
    if core.HttpClient is not http.HttpClient or not isinstance(core.ENGINES, Mapping):
        raise SearchConfigError(_MISMATCH)
    return binding


@dataclass(frozen=True, slots=True)
class HardenedClient:
    client: Any
    engine: Any
    engine_cls: type
    primp_client: Any


def _mismatch() -> SearchConfigError:
    return SearchConfigError(_MISMATCH)


def _verify(h: HardenedClient) -> None:
    """The hardened state must hold exactly; otherwise fail closed."""
    try:
        if h.client._proxy is not None:
            raise _mismatch()
        cache = h.client._engines_cache
        if (not isinstance(cache, dict) or len(cache) != 1
                or cache.get(h.engine_cls) is not h.engine):
            raise _mismatch()
        if h.engine.http_client.client is not h.primp_client:
            raise _mismatch()
        if h.primp_client.proxy is not None or h.primp_client.follow_redirects is not False:
            raise _mismatch()
    except (AttributeError, TypeError):
        raise _mismatch() from None


def harden_client(binding: DdgsBinding, backend: str, *, timeout: int) -> HardenedClient:
    text_engines = binding.engines.get("text") if isinstance(binding.engines, Mapping) else None
    engine_cls = text_engines.get(backend) if isinstance(text_engines, Mapping) else None
    if engine_cls is None:
        raise SearchConfigError("unknown_backend")  # ddgs itself would fall back to 'auto'
    try:
        client = binding.ddgs_cls(proxy=None, timeout=timeout, verify=True)
        if client._proxy is not None:
            raise _mismatch()
        cache = client._engines_cache
        if not isinstance(cache, dict) or cache:
            raise _mismatch()
        if not callable(client._get_engines) or not callable(client.text):
            raise _mismatch()
        engines = client._get_engines("text", backend)
        if not isinstance(engines, list) or len(engines) != 1:
            raise _mismatch()
        engine = engines[0]
        if (type(engine) is not engine_cls or not isinstance(engine, binding.base_engine_cls)
                or engine.name != backend or engine.category != "text"):
            raise _mismatch()
        http_client = engine.http_client
        if type(http_client) is not binding.http_client_cls:
            raise _mismatch()
        primp_client = http_client.client
        if type(primp_client) is not binding.primp_client_cls:
            raise _mismatch()
        primp_client.proxy = None
        primp_client.follow_redirects = False
    except (AttributeError, TypeError, ValueError):
        raise _mismatch() from None
    hardened = HardenedClient(client=client, engine=engine, engine_cls=engine_cls,
                              primp_client=primp_client)
    _verify(hardened)
    # .text() resolves engines through the same cache: it must hand back this exact instance.
    try:
        again = client._get_engines("text", backend)
    except (AttributeError, TypeError, ValueError):
        raise _mismatch() from None
    if not isinstance(again, list) or len(again) != 1 or again[0] is not engine:
        raise _mismatch()
    _verify(hardened)
    return hardened


def _map_error(exc: BaseException) -> SearchError:
    """Map by class name (the package is not imported on the event-loop side). Never uses the
    message, which can contain the query or primp's error text."""
    if isinstance(exc, SearchError):
        return exc
    names = [cls.__name__.lower() for cls in type(exc).__mro__]
    if any("ratelimit" in n for n in names):
        return SearchRateLimitedError("rate_limited")
    if any("timeout" in n for n in names):
        return SearchTimeoutError("timeout")        # the worker itself finished: retryable
    return SearchProviderError("provider_error")


class DdgsProvider:
    name = "ddgs"
    timeouts_retryable = False

    def __init__(self, settings: SearchSettings, *, binding: DdgsBinding | None = None) -> None:
        if settings.ddgs_backend not in BACKEND_HOSTS:
            raise SearchConfigError("unknown_backend")
        if binding is None:
            _check_installed()
        self.settings = settings
        self.backend = settings.ddgs_backend
        self.internal_hosts = BACKEND_HOSTS[self.backend]
        # primp's own request timeout sits below our deadline, so a slow engine normally ends the
        # worker itself (a retryable timeout) before the deadline orphans it.
        self.client_timeout = max(1, int(settings.timeout_seconds * 0.8))
        self._binding = binding
        self._executor: ThreadPoolExecutor | None = None
        self._inflight: Future[Any] | None = None
        self._lock = asyncio.Lock()
        self._closed = False

    @property
    def worker_running(self) -> bool:
        return self._inflight is not None and not self._inflight.done()

    async def aclose(self) -> None:
        """Never waits for a running worker (it ends on primp's own timeout)."""
        self._closed = True
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------ worker side (thread)

    def _run(self, query: str, max_results: int) -> Any:
        refuse_proxy_env()
        binding = self._binding if self._binding is not None else load_ddgs_binding()
        hardened = harden_client(binding, self.backend, timeout=self.client_timeout)
        observe = _attach_observer(hardened.engine.http_client)
        refuse_proxy_env()
        try:
            results = hardened.client.text(
                query, region=self.settings.region, safesearch=self.settings.safesearch,
                max_results=max_results, backend=self.backend)
        except Exception as exc:
            if type(exc) is not binding.error_cls or exc.args != (NO_RESULTS_MESSAGE,):
                raise
            _verify(hardened)
            obs = observe()
            if obs is not None and obs.status_code != 200:
                mapped = _classify_non_200(obs)
                logger.warning("ddgs non-200 response", extra={
                    "provider": self.name, "http_status": obs.status_code,
                    "reason": mapped.reason, "retryable": mapped.retryable})
                raise mapped from None
            results = []          # genuine HTTP 200 empty search result (or fake binding)
        _verify(hardened)         # state changed during the call: discard the results
        obs = observe()
        if not results and obs is not None and obs.status_code != 200:
            mapped = _classify_non_200(obs)
            logger.warning("ddgs non-200 response", extra={
                "provider": self.name, "http_status": obs.status_code,
                "reason": mapped.reason, "retryable": mapped.retryable})
            raise mapped from None
        return results

    # ------------------------------------------------------------ event-loop side

    async def search(self, query: str, *, max_results: int) -> Sequence[RawHit]:
        if self._closed:
            raise SearchClosedError("closed")
        refuse_proxy_env()        # fail fast, without starting a thread
        async with self._lock:
            if self._closed:
                raise SearchClosedError("closed")
            if self.worker_running:
                raise SearchBusyError("provider_busy")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1,
                                                    thread_name_prefix="proofloom-ddgs")
            future = self._executor.submit(self._run, query, max_results)
            self._inflight = future
            try:
                async with asyncio.timeout(self.settings.timeout_seconds):
                    results = await asyncio.wrap_future(future)
            except TimeoutError:
                if not future.done():   # the worker keeps running: orphaned, not retryable
                    raise SearchTimeoutError("timeout", retryable=False) from None
                error = future.exception()          # finished in the same instant
                if error is not None:
                    raise _map_error(error) from None
                results = future.result()
            except Exception as exc:
                if not isinstance(exc, SearchError):
                    logger.warning("ddgs raised", extra={"error_type": type(exc).__name__})
                raise _map_error(exc) from None
        return self._to_raw(results)

    def _to_raw(self, results: Any) -> list[RawHit]:
        if not isinstance(results, list):
            raise SearchProviderError("invalid_payload")
        raw: list[RawHit] = []
        for item in results[:MAX_RAW_HITS]:
            if isinstance(item, dict):
                raw.append(RawHit(url=item.get("href"), title=item.get("title"),
                                  snippet=item.get("body"), engine=self.backend))
            else:
                raw.append(RawHit(url=None))
        return raw
