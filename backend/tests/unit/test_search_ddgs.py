"""DDGS adapter (hardened for ddgs 9.16.1 / primp 2.0.1). All offline.

Two kinds of tests:

* FAKE binding: a strict replica of the pinned internals (DDGS, ENGINES, BaseSearchEngine,
  HttpClient, primp.Client). Covers the proxy-environment refusal, the hardening and its
  read-back, every internal-structure mismatch (fail closed, ``.text`` never reached), state
  changes during ``.text``, empty-result mapping, threads, deadlines, busy, close, cancellation.
* REAL package: the installed ddgs/primp with ONLY ``ddgs.http_client.HttpClient.request``
  replaced by a recorder that returns a local HTML fixture, so no request is ever sent. Proves the
  real primp client has proxy and redirects disabled at the moment a request would go out.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import importlib.util
import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from proofloom.core.config import SearchSettings
from proofloom.search import ddgs_provider
from proofloom.search.ddgs_provider import (
    AUDITED_DDGS_VERSIONS,
    NO_RESULTS_MESSAGE,
    PROXY_ENV_VARS,
    DdgsBinding,
    DdgsProvider,
    harden_client,
    load_ddgs_binding,
    proxy_env_vars_set,
)
from proofloom.search.errors import (
    SearchBusyError,
    SearchClosedError,
    SearchConfigError,
    SearchProviderError,
    SearchRateLimitedError,
    SearchTimeoutError,
    SearchUnavailableError,
)
from proofloom.search.service import SearchService
from proofloom.search.types import RawHit
from tests.unit.search_fakes import no_external_dns  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("no_external_dns")

DDG_HTML = (Path(__file__).resolve().parents[1] / "fixtures" / "search" /
            "ddg_html_results.html").read_text(encoding="utf-8")
ALL_PROXY_NAMES = [*PROXY_ENV_VARS, *(n.lower() for n in PROXY_ENV_VARS)]

RESULTS = [
    {"title": "Solar efficiency", "href": "https://a.example/solar", "body": "24 percent"},
    {"title": "Ad", "href": "https://duckduckgo.com/y.js?ad=1", "body": "ad"},
    {"title": "Metadata", "href": "http://169.254.169.254/", "body": "x"},
    {"title": "Docs", "href": "https://b.example/docs", "body": None},
]


# ====================================================================== fake pinned internals


class FakePrimpClient:
    def __init__(self) -> None:
        self.proxy: str | None = None
        self.follow_redirects: bool | None = True


class FakeHttpClient:
    def __init__(self, proxy: str | None = None, timeout: int | None = None, *,
                 verify: bool = True) -> None:
        self.client = FakePrimpClient()


class FakeBaseEngine:
    pass


class FakeDuckduckgo(FakeBaseEngine):
    name = "duckduckgo"
    category = "text"

    def __init__(self, proxy: str | None = None, timeout: int | None = None, *,
                 verify: bool = True) -> None:
        self.http_client = FakeHttpClient(proxy, timeout, verify=verify)


class FakeDDGSException(Exception):
    pass


class FakeTimeoutException(FakeDDGSException):
    pass


class RatelimitException(FakeDDGSException):
    pass


_ALLOWED_CLIENT_ATTRS = {"_proxy", "_engines_cache", "_get_engines", "text"}


class FakeDDGS:
    """Strict replica: any attribute outside the pinned interface fails the test."""

    instances: list[FakeDDGS] = []
    behaviour: Any = RESULTS
    release: threading.Event | None = None
    during_text: Any = None
    active = 0
    peak = 0
    lock = threading.Lock()

    def __init__(self, proxy: str | None = None, timeout: int | None = 5, *,
                 verify: bool = True) -> None:
        d = object.__getattribute__(self, "__dict__")
        d.update(kwargs={"proxy": proxy, "timeout": timeout, "verify": verify}, calls=[],
                 seen=[], thread=None, _proxy=proxy, _engines_cache={})
        FakeDDGS.instances.append(self)

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("__") or name in {"kwargs", "calls", "seen", "thread"}:
            return object.__getattribute__(self, name)
        if name not in _ALLOWED_CLIENT_ATTRS:
            raise AssertionError(f"ddgs client attribute {name!r} must not be used")
        return object.__getattribute__(self, name)

    ENGINES: dict[str, dict[str, type]] = {}

    def _get_engines(self, category: str, backend: str) -> list[Any]:
        cls = (type(self).ENGINES or FAKE_ENGINES)[category][backend]
        cache = self._engines_cache
        if cls not in cache:
            cache[cls] = cls(proxy=self._proxy, timeout=5, verify=True)
        return [cache[cls]]

    def text(self, query: str, **kwargs: Any) -> Any:
        d = object.__getattribute__(self, "__dict__")
        d["thread"] = threading.get_ident()
        self.calls.append((query, kwargs))
        self.seen.extend((type(e).__name__, e.http_client.client.proxy,
                          e.http_client.client.follow_redirects)
                         for e in self._engines_cache.values())
        with FakeDDGS.lock:
            FakeDDGS.active += 1
            FakeDDGS.peak = max(FakeDDGS.peak, FakeDDGS.active)
        try:
            if FakeDDGS.during_text is not None:
                FakeDDGS.during_text(self)
            if FakeDDGS.release is not None:
                FakeDDGS.release.wait(5)
            behaviour = FakeDDGS.behaviour
            if isinstance(behaviour, BaseException):
                raise behaviour
            if callable(behaviour):
                return behaviour()
            return behaviour
        finally:
            with FakeDDGS.lock:
                FakeDDGS.active -= 1


FAKE_ENGINES: dict[str, dict[str, type]] = {"text": {"duckduckgo": FakeDuckduckgo}}


def fake_binding(**overrides: Any) -> DdgsBinding:
    base: dict[str, Any] = {
        "ddgs_cls": FakeDDGS, "engines": FAKE_ENGINES, "base_engine_cls": FakeBaseEngine,
        "http_client_cls": FakeHttpClient, "primp_client_cls": FakePrimpClient,
        "error_cls": FakeDDGSException}
    base.update(overrides)
    if "engines" in overrides and "ddgs_cls" not in overrides:
        # the fake client must resolve engines from the same map the binding declares
        base["ddgs_cls"] = type("FakeDDGSVariant", (FakeDDGS,), {"ENGINES": overrides["engines"]})
    return DdgsBinding(**base)


@pytest.fixture(autouse=True)
def clean_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in ALL_PROXY_NAMES:                       # this test process only
        monkeypatch.delenv(name, raising=False)
    FakeDDGS.instances = []
    FakeDDGS.behaviour = RESULTS
    FakeDDGS.release = None
    FakeDDGS.during_text = None
    FakeDDGS.active = FakeDDGS.peak = 0
    yield
    if FakeDDGS.release is not None:
        FakeDDGS.release.set()                         # never leave a worker blocked


def settings(**overrides: Any) -> SearchSettings:
    base: dict[str, Any] = {"timeout_seconds": 2.0, "min_interval_seconds": 0.0,
                            "max_retries": 0}
    base.update(overrides)
    return SearchSettings(**base)


def provider(binding: DdgsBinding | None = None, **overrides: Any) -> DdgsProvider:
    return DdgsProvider(settings(**overrides), binding=binding or fake_binding())


def wait_until(predicate: Any, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.005)


# ====================================================================== package gating


def test_pinned_version_is_installed_and_audited() -> None:
    assert importlib.metadata.version("ddgs") == "9.16.1"
    assert importlib.metadata.version("primp") == "2.0.1"
    assert AUDITED_DDGS_VERSIONS == frozenset({"9.16.1"})


def test_unaudited_version_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.16.2")
    with pytest.raises(SearchConfigError, match="provider_not_audited"):
        DdgsProvider(settings())


def test_missing_package_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SearchUnavailableError) as info:
        DdgsProvider(settings())
    assert info.value.reason == "provider_not_installed" and not info.value.retryable


@pytest.mark.parametrize("backend", ["bing", "brave", "google", "yahoo", "lycos"])
def test_only_the_audited_backend_is_accepted(backend: str) -> None:
    with pytest.raises(SearchConfigError, match="unknown_backend"):
        DdgsProvider(settings(ddgs_backend=backend), binding=fake_binding())


def test_construction_does_not_import_ddgs_in_a_fresh_interpreter() -> None:
    import subprocess

    code = ("import sys; from proofloom.core.config import SearchSettings; "
            "from proofloom.search.factory import build_search_provider; "
            "p = build_search_provider(SearchSettings(), user_agent='ua'); "
            "print(type(p).__name__, 'ddgs' in sys.modules, 'primp' in sys.modules)")
    # fixed literal command (this interpreter + a constant script): no untrusted input
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,  # noqa: S603
                         cwd=Path(__file__).resolve().parents[2], timeout=60, check=True)
    assert out.stdout.split() == ["DdgsProvider", "False", "False"]


# ====================================================================== proxy environment


@pytest.mark.parametrize("name", ALL_PROXY_NAMES)
async def test_every_proxy_variable_refuses_before_any_client_or_thread(
    monkeypatch: pytest.MonkeyPatch, name: str, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="proofloom.search")
    monkeypatch.setenv(name, "http://user:hunter2@proxy.invalid:3128")
    p = provider()
    with pytest.raises(SearchConfigError) as info:
        await p.search("q", max_results=5)
    err = info.value
    assert (err.reason, err.retryable) == ("proxy_env_set", False)
    assert "hunter2" not in repr(err) and "proxy.invalid" not in str(err)
    assert FakeDDGS.instances == [] and p._executor is None
    for record in caplog.records:
        assert "hunter2" not in repr(record.__dict__)
    await p.aclose()


@pytest.mark.parametrize("name", ALL_PROXY_NAMES)
def test_worker_side_refusal_covers_env_set_after_the_loop_check(
    monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    p = provider()
    monkeypatch.setenv(name, "socks5://127.0.0.1:9150")
    with pytest.raises(SearchConfigError, match="proxy_env_set"):
        p._run("q", 5)                                   # what the worker thread executes
    assert FakeDDGS.instances == []


@pytest.mark.parametrize("name", ALL_PROXY_NAMES)
def test_detection_is_case_insensitive_on_any_mapping(name: str) -> None:
    # os.environ upper-cases keys on Windows; a plain mapping keeps the original case.
    assert proxy_env_vars_set({name: "x", "PATH": "y"}) == (name.upper(),)
    assert proxy_env_vars_set({name: ""}) == (name.upper(),)     # present = refused
    assert proxy_env_vars_set({"NO_PROXY": "*", "MY_HTTP_PROXY_X": "1", "PROXY": "1"}) == ()


async def test_empty_proxy_value_is_still_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "")
    if "HTTPS_PROXY" not in __import__("os").environ:    # some platforms drop empty values
        pytest.skip("platform does not keep empty environment variables")
    with pytest.raises(SearchConfigError, match="proxy_env_set"):
        await provider().search("q", max_results=5)


async def test_no_proxy_alone_is_not_a_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "*")
    assert await provider().search("q", max_results=5)


def test_environment_is_never_modified(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    before = dict(os.environ)
    with pytest.raises(SearchConfigError):
        provider()._run("q", 5)
    assert dict(os.environ) == before


# ====================================================================== hardening (fake)


async def test_client_is_hardened_before_text_executes() -> None:
    raw = await provider().search("solar panels", max_results=7)
    (client,) = FakeDDGS.instances
    assert client.kwargs == {"proxy": None, "timeout": 1, "verify": True}
    assert client.seen == [("FakeDuckduckgo", None, False)]     # state AT .text() time
    assert client.calls == [("solar panels", {"region": "wt-wt", "safesearch": "moderate",
                                              "max_results": 7, "backend": "duckduckgo"})]
    assert raw[0] == RawHit(url="https://a.example/solar", title="Solar efficiency",
                            snippet="24 percent", engine="duckduckgo")


def test_harden_overrides_a_client_that_starts_unprotected() -> None:
    class EnvProxyPrimp(FakePrimpClient):
        def __init__(self) -> None:
            self.proxy = "http://env-proxy:3128"     # as if picked up from the environment
            self.follow_redirects = True

    class Http(FakeHttpClient):
        def __init__(self, *a: Any, **k: Any) -> None:
            self.client = EnvProxyPrimp()

    class Engine(FakeDuckduckgo):
        def __init__(self, *a: Any, **k: Any) -> None:
            self.http_client = Http()

    binding = fake_binding(engines={"text": {"duckduckgo": Engine}}, http_client_cls=Http,
                           primp_client_cls=EnvProxyPrimp)
    h = harden_client(binding, "duckduckgo", timeout=3)
    assert (h.primp_client.proxy, h.primp_client.follow_redirects) == (None, False)


# --------------------------------------------------------------------- internal API changes


class _Sub(FakeDuckduckgo):
    pass


def _engine_attr(**attrs: Any) -> type:
    return type("Engine", (FakeDuckduckgo,), attrs)


class _StickyProxyPrimp(FakePrimpClient):
    @property
    def proxy(self) -> str:                           # setter silently ignored
        return "http://env-proxy:3128"

    @proxy.setter
    def proxy(self, value: Any) -> None:
        pass


class _StickyRedirectPrimp(FakePrimpClient):
    @property
    def follow_redirects(self) -> bool:
        return True

    @follow_redirects.setter
    def follow_redirects(self, value: Any) -> None:
        pass


class _ReadOnlyRedirectPrimp(FakePrimpClient):
    def __init__(self) -> None:
        self.proxy = None

    @property
    def follow_redirects(self) -> bool:
        return True


def _primp_variant(primp_cls: type) -> dict[str, Any]:
    http = type("Http", (FakeHttpClient,), {"__init__": lambda self, *a, **k: setattr(
        self, "client", primp_cls())})
    engine = type("Engine", (FakeDuckduckgo,), {"__init__": lambda self, *a, **k: setattr(
        self, "http_client", http())})
    return {"engines": {"text": {"duckduckgo": engine}}, "http_client_cls": http,
            "primp_client_cls": primp_cls}


def _ddgs_variant(**methods: Any) -> dict[str, Any]:
    return {"ddgs_cls": type("Changed", (FakeDDGS,), methods)}


def _many(self: Any, category: str, backend: str) -> list[Any]:
    return FakeDDGS._get_engines(self, category, backend) * 2


def _wrong_class(self: Any, category: str, backend: str) -> list[Any]:
    return [_Sub()]


def _uncached(self: Any, category: str, backend: str) -> list[Any]:
    engine = FakeDuckduckgo()
    self._engines_cache[FakeDuckduckgo] = engine
    return [engine]


def _init_with_env_proxy(self: Any, proxy: Any = None, timeout: Any = 5, *, verify: Any = True
                         ) -> None:
    FakeDDGS.__init__(self, proxy, timeout, verify=verify)
    object.__getattribute__(self, "__dict__")["_proxy"] = "socks5://127.0.0.1:9150"


def _init_prefilled_cache(self: Any, proxy: Any = None, timeout: Any = 5, *, verify: Any = True
                          ) -> None:
    FakeDDGS.__init__(self, proxy, timeout, verify=verify)
    object.__getattribute__(self, "__dict__")["_engines_cache"] = {_Sub: _Sub()}


def _init_list_cache(self: Any, proxy: Any = None, timeout: Any = 5, *, verify: Any = True
                     ) -> None:
    FakeDDGS.__init__(self, proxy, timeout, verify=verify)
    object.__getattribute__(self, "__dict__")["_engines_cache"] = []


def _init_no_proxy_attr(self: Any, proxy: Any = None, timeout: Any = 5, *, verify: Any = True
                        ) -> None:
    FakeDDGS.__init__(self, proxy, timeout, verify=verify)
    del object.__getattribute__(self, "__dict__")["_proxy"]


def _ctor_new_signature(self: Any, *, proxies: Any = None) -> None:
    FakeDDGS.__init__(self)


MISMATCHES: dict[str, tuple[dict[str, Any], str]] = {
    "no text category": ({"engines": {"images": {"duckduckgo": FakeDuckduckgo}}},
                         "unknown_backend"),
    "engine removed": ({"engines": {"text": {"bing": FakeDuckduckgo}}}, "unknown_backend"),
    "engines not a mapping": ({"engines": [("text", {})]}, "unknown_backend"),
    "constructor signature changed": (_ddgs_variant(__init__=_ctor_new_signature),
                                      "ddgs_internal_mismatch"),
    "_get_engines removed": (_ddgs_variant(_get_engines=None), "ddgs_internal_mismatch"),
    "two engines": (_ddgs_variant(_get_engines=_many), "ddgs_internal_mismatch"),
    "no engines": (_ddgs_variant(_get_engines=lambda self, c, b: []),
                   "ddgs_internal_mismatch"),
    "not a list": (_ddgs_variant(_get_engines=lambda self, c, b: (FakeDuckduckgo(),)),
                   "ddgs_internal_mismatch"),
    "engine subclass": (_ddgs_variant(_get_engines=_wrong_class), "ddgs_internal_mismatch"),
    "engine not cached": (_ddgs_variant(_get_engines=_uncached), "ddgs_internal_mismatch"),
    "_proxy from env": (_ddgs_variant(__init__=_init_with_env_proxy), "ddgs_internal_mismatch"),
    "_proxy attr removed": (_ddgs_variant(__init__=_init_no_proxy_attr),
                            "ddgs_internal_mismatch"),
    "cache prefilled": (_ddgs_variant(__init__=_init_prefilled_cache),
                        "ddgs_internal_mismatch"),
    "cache not a dict": (_ddgs_variant(__init__=_init_list_cache), "ddgs_internal_mismatch"),
    "engine renamed": ({"engines": {"text": {"duckduckgo": _engine_attr(name="ddg")}}},
                       "ddgs_internal_mismatch"),
    "engine category": ({"engines": {"text": {"duckduckgo": _engine_attr(category="news")}}},
                        "ddgs_internal_mismatch"),
    "base class changed": ({"base_engine_cls": type("OtherBase", (), {})},
                           "ddgs_internal_mismatch"),
    "no http_client": ({"engines": {"text": {"duckduckgo": _engine_attr(
        __init__=lambda self, *a, **k: None)}}}, "ddgs_internal_mismatch"),
    "http client type": ({"http_client_cls": type("OtherHttp", (), {})},
                         "ddgs_internal_mismatch"),
    "primp client type": ({"primp_client_cls": type("OtherPrimp", (), {})},
                          "ddgs_internal_mismatch"),
    "proxy setter ignored": (_primp_variant(_StickyProxyPrimp), "ddgs_internal_mismatch"),
    "redirect setter ignored": (_primp_variant(_StickyRedirectPrimp),
                                "ddgs_internal_mismatch"),
    "redirects read-only": (_primp_variant(_ReadOnlyRedirectPrimp), "ddgs_internal_mismatch"),
}


@pytest.mark.parametrize("case", list(MISMATCHES), ids=list(MISMATCHES))
async def test_internal_api_changes_fail_closed_before_text(case: str) -> None:
    overrides, reason = MISMATCHES[case]
    binding = fake_binding(**overrides)
    p = DdgsProvider(settings(), binding=binding)
    with pytest.raises(SearchConfigError) as info:
        await p.search("q", max_results=5)
    assert info.value.reason == reason and not info.value.retryable
    assert all(not c.calls for c in FakeDDGS.instances)      # .text() never reached
    assert len(FakeDDGS.instances) <= 1                       # no second (fallback) client
    await p.aclose()


@pytest.mark.parametrize("mutation", ["redirects_on", "proxy_set", "extra_engine",
                                      "engine_swapped"])
async def test_state_changed_during_text_discards_results(mutation: str) -> None:
    def mutate(client: Any) -> None:
        engine = next(iter(client._engines_cache.values()))
        if mutation == "redirects_on":
            engine.http_client.client.follow_redirects = True
        elif mutation == "proxy_set":
            engine.http_client.client.proxy = "http://127.0.0.1:1"
        elif mutation == "extra_engine":             # e.g. a silent fallback to 'auto'
            client._engines_cache[_Sub] = _Sub()
        else:
            engine.http_client.client = FakePrimpClient()

    FakeDDGS.during_text = mutate
    with pytest.raises(SearchConfigError, match="ddgs_internal_mismatch"):
        await provider().search("q", max_results=5)


async def test_injected_binding_never_loads_the_real_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom() -> None:
        raise AssertionError("real package must not be loaded")

    monkeypatch.setattr(ddgs_provider, "load_ddgs_binding", boom)
    assert await provider().search("q", max_results=5)


def test_no_unhardened_path_in_run() -> None:
    """Static: the only client construction and the only .text() call in the module are inside
    harden_client / _run, after hardening."""
    import ast

    tree = ast.parse(Path(ddgs_provider.__file__).read_text(encoding="utf-8"))
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    text_calls = [f for f, node in funcs.items() for c in ast.walk(node)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                  and c.func.attr == "text"]
    assert text_calls == ["_run"]
    ctor_calls = [f for f, node in funcs.items() for c in ast.walk(node)
                  if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                  and c.func.attr == "ddgs_cls"]
    assert ctor_calls == ["harden_client"]
    calls = sorted((c for c in ast.walk(funcs["_run"]) if isinstance(c, ast.Call)),
                   key=lambda c: (c.lineno, c.col_offset))
    run_calls = [c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
                 for c in calls]
    order = [n for n in run_calls if n in ("refuse_proxy_env", "harden_client", "text",
                                           "_verify")]
    assert order[:3] == ["refuse_proxy_env", "harden_client", "refuse_proxy_env"]
    assert "text" in order and order[-1] == "_verify"


# ====================================================================== results and errors


async def test_no_results_message_is_an_empty_result() -> None:
    FakeDDGS.behaviour = FakeDDGSException(NO_RESULTS_MESSAGE)
    assert await provider().search("q", max_results=5) == []


async def test_empty_result_through_service() -> None:
    FakeDDGS.behaviour = FakeDDGSException(NO_RESULTS_MESSAGE)
    service = SearchService(provider(), settings(), allowed_ports=[80, 443])
    response = await service.search("q")
    assert (response.hits, response.rejected, response.attempts) == ((), (), 1)
    await service.aclose()


@pytest.mark.parametrize("exc", [
    FakeDDGSException("No results found"),                  # not the exact message
    FakeDDGSException(NO_RESULTS_MESSAGE, "extra"),
    FakeDDGSException("ConnectError: secret query"),
])
async def test_other_ddgs_exceptions_stay_errors(exc: Exception) -> None:
    FakeDDGS.behaviour = exc
    with pytest.raises(SearchProviderError, match="provider_error"):
        await provider().search("q", max_results=5)


async def test_no_results_subclass_is_not_treated_as_empty() -> None:
    FakeDDGS.behaviour = FakeTimeoutException(NO_RESULTS_MESSAGE)
    with pytest.raises(SearchTimeoutError) as info:
        await provider().search("q", max_results=5)
    assert info.value.retryable


async def test_through_service_rejects_internal_and_private_hits() -> None:
    service = SearchService(provider(), settings(), allowed_ports=[80, 443])
    response = await service.search("solar")
    assert [h.url for h in response.hits] == ["https://a.example/solar", "https://b.example/docs"]
    assert [r.reason for r in response.rejected] == ["provider_internal", "blocked_address"]
    assert {h.provider for h in response.hits} == {"ddgs"}
    await service.aclose()


@pytest.mark.parametrize("payload", [None, {"results": []}, "text", 3])
async def test_non_list_payload_is_invalid(payload: Any) -> None:
    FakeDDGS.behaviour = lambda: payload
    with pytest.raises(SearchProviderError, match="invalid_payload"):
        await provider().search("q", max_results=5)


async def test_malformed_items_become_rejectable_raw_hits() -> None:
    FakeDDGS.behaviour = lambda: ["x", {"href": 5}, {"title": "no href"}, *RESULTS[:1]]
    raw = await provider().search("q", max_results=5)
    assert [r.url for r in raw] == [None, 5, None, "https://a.example/solar"]


@pytest.mark.parametrize(("exc", "cls", "reason", "retryable"), [
    (RatelimitException("202 Ratelimit secret"), SearchRateLimitedError, "rate_limited", True),
    (FakeTimeoutException("timed out: secret"), SearchTimeoutError, "timeout", True),
    (TimeoutError("secret"), SearchTimeoutError, "timeout", True),
    (FakeDDGSException("RequestError: secret"), SearchProviderError, "provider_error", False),
    (ValueError("secret"), SearchProviderError, "provider_error", False),
])
async def test_errors_mapped_by_class_and_sanitised(exc: Exception, cls: type, reason: str,
                                                    retryable: bool) -> None:
    FakeDDGS.behaviour = exc
    with pytest.raises(cls) as info:
        await provider().search("secret", max_results=5)
    err = info.value
    assert (err.reason, err.retryable) == (reason, retryable)
    assert "secret" not in str(err) and err.__cause__ is None and err.__suppress_context__


# ====================================================================== threads and lifecycle


async def test_runs_in_a_worker_thread_without_blocking_the_loop() -> None:
    def slow() -> list[dict[str, str]]:
        time.sleep(0.2)
        return RESULTS

    FakeDDGS.behaviour = slow
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    p = provider()
    t = asyncio.create_task(ticker())
    await p.search("q", max_results=5)
    t.cancel()
    assert FakeDDGS.instances[0].thread != threading.get_ident()
    assert ticks >= 5
    await p.aclose()


async def test_deadline_orphans_worker_then_busy_until_it_finishes() -> None:
    FakeDDGS.release = threading.Event()
    p = provider(timeout_seconds=0.05)
    with pytest.raises(SearchTimeoutError) as info:
        await p.search("q1", max_results=5)
    assert not info.value.retryable and p.worker_running
    with pytest.raises(SearchBusyError):
        await p.search("q2", max_results=5)
    assert len(FakeDDGS.instances) == 1
    FakeDDGS.release.set()
    wait_until(lambda: not p.worker_running)
    FakeDDGS.release = None
    assert await p.search("q3", max_results=5)
    assert [c.calls[0][0] for c in FakeDDGS.instances] == ["q1", "q3"]
    await p.aclose()


async def test_service_does_not_retry_orphaning_timeout_or_busy() -> None:
    FakeDDGS.release = threading.Event()
    p = provider(timeout_seconds=0.05)
    service = SearchService(p, settings(timeout_seconds=0.05, max_retries=2,
                                        retry_backoff_seconds=0.0), allowed_ports=[80, 443])
    with pytest.raises(SearchTimeoutError):
        await service.search("q")
    with pytest.raises(SearchBusyError):
        await service.search("q")
    assert len(FakeDDGS.instances) == 1
    FakeDDGS.release.set()
    await service.aclose()


async def test_calls_are_serialised() -> None:
    def slow() -> list[dict[str, str]]:
        time.sleep(0.05)
        return RESULTS

    FakeDDGS.behaviour = slow
    p = provider()
    await asyncio.gather(*(p.search(f"q{i}", max_results=5) for i in range(3)))
    assert FakeDDGS.peak == 1 and len(FakeDDGS.instances) == 3   # a fresh client per call
    await p.aclose()


async def test_aclose_does_not_wait_for_a_stuck_worker() -> None:
    FakeDDGS.release = threading.Event()
    p = provider(timeout_seconds=5.0)
    task = asyncio.create_task(p.search("q", max_results=5))
    await asyncio.to_thread(wait_until, lambda: FakeDDGS.active == 1)
    started = time.perf_counter()
    await p.aclose()
    assert time.perf_counter() - started < 0.5
    with pytest.raises(SearchClosedError):
        await p.search("again", max_results=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    FakeDDGS.release.set()
    await asyncio.to_thread(wait_until, lambda: FakeDDGS.active == 0)


async def test_cancellation_propagates_and_leaves_worker_marked_busy() -> None:
    FakeDDGS.release = threading.Event()
    p = provider(timeout_seconds=5.0)
    task = asyncio.create_task(p.search("q", max_results=5))
    await asyncio.to_thread(wait_until, lambda: FakeDDGS.active == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert p.worker_running and not p._lock.locked()
    with pytest.raises(SearchBusyError):
        await p.search("q2", max_results=5)
    FakeDDGS.release.set()
    await asyncio.to_thread(wait_until, lambda: not p.worker_running)
    await p.aclose()


async def test_closed_before_first_call_creates_no_thread() -> None:
    p = provider()
    await p.aclose()
    with pytest.raises(SearchClosedError):
        await p.search("q", max_results=5)
    assert p._executor is None and FakeDDGS.instances == []


# ====================================================================== REAL pinned package


class RequestRecorder:
    """Replaces ddgs.http_client.HttpClient.request: records the REAL primp client's state at
    the moment a request would be sent, and answers from a local fixture. Nothing is sent."""

    def __init__(self, status: int = 200, body: str = DDG_HTML,
                 headers: dict[str, str] | None = None,
                 raises: BaseException | None = None) -> None:
        self.status, self.body, self.headers, self.raises = status, body, headers or {}, raises
        self.calls: list[dict[str, Any]] = []

    def __call__(self, http_client: Any, method: str, url: str, **kwargs: Any) -> Any:
        client = http_client.client
        self.calls.append({"method": method, "url": url, "client_type": type(client),
                           "proxy": client.proxy, "follow_redirects": client.follow_redirects,
                           "data": kwargs.get("data"), "thread": threading.get_ident()})
        if self.raises is not None:
            raise self.raises
        return SimpleNamespace(status_code=self.status, text=self.body,
                               headers=self.headers, content=b"")


@pytest.fixture
def real_request(monkeypatch: pytest.MonkeyPatch) -> Any:
    import ddgs.http_client as http

    def install(**kwargs: Any) -> RequestRecorder:
        recorder = RequestRecorder(**kwargs)
        monkeypatch.setattr(http.HttpClient, "request",
                            lambda self, method, url, **kw: recorder(self, method, url, **kw))
        return recorder

    return install


def test_real_binding_matches_the_pinned_internals() -> None:
    import ddgs.base
    import ddgs.ddgs
    import ddgs.engines.duckduckgo
    import ddgs.http_client
    import primp

    b = load_ddgs_binding()
    assert b.ddgs_cls is ddgs.ddgs.DDGS and b.http_client_cls is ddgs.http_client.HttpClient
    assert b.primp_client_cls is primp.Client and b.base_engine_cls is ddgs.base.BaseSearchEngine
    assert b.engines["text"]["duckduckgo"] is ddgs.engines.duckduckgo.Duckduckgo
    h = harden_client(b, "duckduckgo", timeout=4)
    assert type(h.primp_client) is primp.Client
    assert (h.primp_client.proxy, h.primp_client.follow_redirects) == (None, False)
    assert h.client._engines_cache == {ddgs.engines.duckduckgo.Duckduckgo: h.engine}


def test_real_unknown_backend_refused_instead_of_auto_fallback() -> None:
    with pytest.raises(SearchConfigError, match="unknown_backend"):
        harden_client(load_ddgs_binding(), "lycos", timeout=4)


async def test_real_package_hardened_end_to_end(real_request: Any) -> None:
    recorder = real_request()
    service = SearchService(DdgsProvider(settings()), settings(), allowed_ports=[80, 443])
    response = await service.search("solar efficiency")
    await service.aclose()
    import primp

    (call,) = recorder.calls
    assert call["client_type"] is primp.Client
    assert (call["proxy"], call["follow_redirects"]) == (None, False)   # at request time
    assert (call["method"], call["url"]) == ("POST", "https://html.duckduckgo.com/html/")
    assert call["data"]["q"] == "solar efficiency" and call["thread"] != threading.get_ident()
    assert [h.url for h in response.hits] == [
        "https://www.energy-research.example/solar", "https://docs.pv-standards.example/modules",
        "https://news.example/2026/solar"]
    assert [r.reason for r in response.rejected] == ["blocked_address"]   # ad dropped by ddgs
    assert response.hits[0].title == "Solar efficiency 2026"


async def test_real_http_200_empty_is_genuine_empty_result(real_request: Any) -> None:
    recorder = real_request(status=200, body="<html><body><div>No results</div></body></html>")
    assert await DdgsProvider(settings()).search("solar efficiency", max_results=5) == []
    assert len(recorder.calls) == 1


@pytest.mark.parametrize("body", [
    "",
    "<html><body><div class='anomaly-modal'>Please complete the challenge</div></body></html>",
])
async def test_real_http_202_challenge_is_non_retryable_provider_error(
    real_request: Any, body: str,
) -> None:
    recorder = real_request(status=202, body=body)
    service = SearchService(DdgsProvider(settings()),
                            settings(max_retries=2, retry_backoff_seconds=0.0),
                            allowed_ports=[80, 443])
    with pytest.raises(SearchProviderError) as info:
        await service.search("solar efficiency")
    await service.aclose()
    assert info.value.reason == "blocked_challenge"
    assert info.value.status == 202
    assert not info.value.retryable
    assert len(recorder.calls) == 1   # never hammers a blocked provider


async def test_real_http_202_with_rate_limit_signal_is_retryable(real_request: Any) -> None:
    recorder = real_request(status=202, body="", headers={"Retry-After": "5"})
    service = SearchService(DdgsProvider(settings()),
                            settings(max_retries=1, retry_backoff_seconds=0.0),
                            allowed_ports=[80, 443])
    with pytest.raises(SearchRateLimitedError) as info:
        await service.search("solar efficiency")
    await service.aclose()
    assert info.value.reason == "rate_limited"
    assert info.value.status == 202
    assert info.value.retryable
    assert len(recorder.calls) == 2


async def test_real_http_429_is_retryable_rate_limit(real_request: Any) -> None:
    recorder = real_request(status=429, body="Too many requests")
    service = SearchService(DdgsProvider(settings()),
                            settings(max_retries=2, retry_backoff_seconds=0.0),
                            allowed_ports=[80, 443])
    with pytest.raises(SearchRateLimitedError) as info:
        await service.search("solar efficiency")
    await service.aclose()
    assert info.value.reason == "rate_limited" and info.value.status == 429
    assert len(recorder.calls) == 3


async def test_real_http_500_is_retryable_provider_error(real_request: Any) -> None:
    recorder = real_request(status=500, body="Internal Server Error")
    service = SearchService(DdgsProvider(settings()),
                            settings(max_retries=1, retry_backoff_seconds=0.0),
                            allowed_ports=[80, 443])
    with pytest.raises(SearchProviderError) as info:
        await service.search("solar efficiency")
    await service.aclose()
    assert info.value.reason == "http_5xx" and info.value.status == 500
    assert info.value.retryable and len(recorder.calls) == 2


async def test_real_http_403_is_non_retryable(real_request: Any) -> None:
    recorder = real_request(status=403, body="Forbidden")
    service = SearchService(DdgsProvider(settings()),
                            settings(max_retries=2, retry_backoff_seconds=0.0),
                            allowed_ports=[80, 443])
    with pytest.raises(SearchProviderError) as info:
        await service.search("solar efficiency")
    await service.aclose()
    assert info.value.reason == "http_forbidden" and info.value.status == 403
    assert not info.value.retryable and len(recorder.calls) == 1


async def test_real_timeout_and_transport_errors_are_mapped(real_request: Any) -> None:
    from ddgs.exceptions import DDGSException, TimeoutException

    real_request(raises=TimeoutException("timed out for secret query"))
    with pytest.raises(SearchTimeoutError) as info:
        await DdgsProvider(settings()).search("secret query", max_results=5)
    assert info.value.retryable and "secret" not in str(info.value)
    real_request(raises=DDGSException("ConnectError: secret"))
    with pytest.raises(SearchProviderError) as err:
        await DdgsProvider(settings()).search("secret query", max_results=5)
    assert err.value.reason == "provider_error" and "secret" not in repr(err.value)


async def test_real_proxy_env_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, real_request: Any,
) -> None:
    recorder = real_request()
    for name in ("DDGS_PROXY", "primp_proxy", "https_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        with pytest.raises(SearchConfigError, match="proxy_env_set"):
            await DdgsProvider(settings()).search("q", max_results=5)
        monkeypatch.delenv(name)
    assert recorder.calls == []


async def test_real_internal_change_blocks_requests(monkeypatch: pytest.MonkeyPatch,
                                                    real_request: Any) -> None:
    import ddgs.ddgs

    recorder = real_request()
    real = ddgs.ddgs.DDGS._get_engines
    monkeypatch.setattr(ddgs.ddgs.DDGS, "_get_engines",
                        lambda self, c, b: real(self, c, b) + real(self, c, "auto"))
    with pytest.raises(SearchConfigError, match="ddgs_internal_mismatch"):
        await DdgsProvider(settings()).search("q", max_results=5)
    assert recorder.calls == []
