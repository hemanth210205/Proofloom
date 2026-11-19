"""/health/llm endpoint, app startup wiring and provider factory (fake Ollama only)."""

from __future__ import annotations

import logging

import httpx
import pytest

from proofloom.core.config import Settings
from proofloom.llm.factory import create_llm_service, create_provider
from proofloom.llm.ollama import OllamaProvider
from proofloom.llm.service import LLMService
from proofloom.main import create_app
from tests.unit.llm_fakes import MODEL, FakeOllama, raises, settings
from tests.unit.test_api_basics import _DownDatabase, _UpDatabase


def _app(fake: FakeOllama, database: object | None = None):  # noqa: ANN202
    llm = LLMService(OllamaProvider(settings(), transport=fake.transport), settings())
    app = create_app(Settings(_env_file=None), database=database or _UpDatabase(), llm=llm)
    return app, llm


def _client(app) -> httpx.AsyncClient:  # noqa: ANN001
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _models(*names: str):  # noqa: ANN202
    return lambda r: httpx.Response(200, json={"models": [{"name": n, "model": n} for n in names]})


@pytest.mark.parametrize(
    ("fake_kwargs", "http", "status", "installed", "loaded"),
    [
        ({}, 200, "installed", True, False),
        ({"ps": _models(MODEL)}, 200, "loaded", True, True),
        ({"tags": _models("other:1b")}, 503, "model_not_installed", False, False),
        ({"version": raises(httpx.ConnectError("down"))}, 503, "unavailable", None, None),
    ],
)
async def test_llm_health_endpoint(fake_kwargs, http, status, installed, loaded) -> None:  # noqa: ANN001
    fake = FakeOllama(**fake_kwargs)
    app, _ = _app(fake)
    async with _client(app) as c:
        r = await c.get("/api/v1/health/llm")
    assert r.status_code == http
    assert r.json() == {
        "status": status, "provider": "ollama",
        "model": {"name": MODEL, "installed": installed, "loaded": loaded},
        "version": None if status == "unavailable" else "0.40.14",
    }
    assert set(fake.paths) <= {"/api/version", "/api/tags", "/api/ps"}  # never loads the model


async def test_llm_health_response_is_minimal() -> None:
    app, _ = _app(FakeOllama(version=raises(httpx.ConnectError("secret-host:1234 refused"))))
    async with _client(app) as c:
        r = await c.get("/api/v1/health/llm")
    assert "ollama.test" not in r.text and "secret-host" not in r.text and "refused" not in r.text


async def test_ready_is_independent_of_llm() -> None:
    app, _ = _app(FakeOllama(version=raises(httpx.ConnectError("down"))))
    async with _client(app) as c:
        assert (await c.get("/api/v1/health/ready")).status_code == 200
        assert (await c.get("/api/v1/health/llm")).status_code == 503
    app2, _ = _app(FakeOllama(), database=_DownDatabase())
    async with _client(app2) as c:
        assert (await c.get("/api/v1/health/ready")).status_code == 503
        assert (await c.get("/api/v1/health/llm")).status_code == 200


async def test_startup_logs_concurrency_scope_and_survives_llm_down(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, llm = _app(FakeOllama(version=raises(httpx.ConnectError("down"))))
    # create_app() -> configure_logging() replaces root handlers (intended); re-attach capture.
    logging.getLogger().addHandler(caplog.handler)
    with caplog.at_level(logging.INFO, logger="proofloom.main"):
        async with app.router.lifespan_context(app):
            pass
    messages = [r.getMessage() for r in caplog.records]
    assert "llm concurrency limit=1 (per-process)" in messages
    status = next(r for r in caplog.records if r.getMessage() == "llm status")
    assert status.levelno == logging.WARNING and status.llm_status == "unavailable"
    # An injected service is owned by the caller and must not be closed by the app.
    assert not llm.provider._client.is_closed  # type: ignore[attr-defined]


def test_factory_builds_configured_provider() -> None:
    svc = create_llm_service(Settings(_env_file=None))
    assert isinstance(svc.provider, OllamaProvider)
    assert svc.max_concurrency == 1


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unknown LLM provider 'openai'"):
        create_provider(settings(provider="openai"))


# ---------------------------------------------------------------- startup / shutdown cleanup (M2)

class _Events:
    def __init__(self) -> None:
        self.log: list[str] = []


class _FakeDatabase:
    def __init__(self, events: _Events, *, fail_dispose: bool = False) -> None:
        self.events, self.fail_dispose = events, fail_dispose
        events.log.append("db:init")

    async def dispose(self) -> None:
        self.events.log.append("db:dispose")
        if self.fail_dispose:
            raise RuntimeError("dispose failed")


class _FakeLLM:
    def __init__(self, events: _Events, *, health_error: Exception | None = None,
                 concurrency_error: Exception | None = None, fail_close: bool = False) -> None:
        self.events, self.health_error, self.fail_close = events, health_error, fail_close
        self.concurrency_error = concurrency_error
        events.log.append("llm:init")

    @property
    def max_concurrency(self) -> int:
        if self.concurrency_error:
            raise self.concurrency_error
        return 1

    async def health(self) -> object:
        if self.health_error:
            raise self.health_error
        return type("H", (), {"status": type("S", (), {"usable": True, "value": "installed"})(),
                              "provider": "fake", "model": "m"})()

    async def aclose(self) -> None:
        self.events.log.append("llm:close")
        if self.fail_close:
            raise RuntimeError("close failed")


def _owned_app(  # noqa: ANN202
    monkeypatch: pytest.MonkeyPatch, events: _Events, *, db_error: Exception | None = None,
    llm_error: Exception | None = None, db_kwargs: dict | None = None,
    llm_kwargs: dict | None = None,
):
    def make_db(_settings: object) -> _FakeDatabase:
        if db_error:
            raise db_error
        return _FakeDatabase(events, **(db_kwargs or {}))

    def make_llm(_settings: object) -> _FakeLLM:
        if llm_error:
            raise llm_error
        return _FakeLLM(events, **(llm_kwargs or {}))

    monkeypatch.setattr("proofloom.main.Database", make_db)
    monkeypatch.setattr("proofloom.main.create_llm_service", make_llm)
    return create_app(Settings(_env_file=None))  # owns both resources


async def test_database_init_failure_creates_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events, db_error=RuntimeError("bad url"))
    with pytest.raises(RuntimeError, match="bad url"):
        async with app.router.lifespan_context(app):
            pass
    assert events.log == []


async def test_llm_init_failure_after_db_init_disposes_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events, llm_error=ValueError("Unknown LLM provider"))
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        async with app.router.lifespan_context(app):
            pass
    assert events.log == ["db:init", "db:dispose"]


async def test_failure_after_both_resources_exist_releases_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events,
                     llm_kwargs={"concurrency_error": RuntimeError("late startup failure")})
    with pytest.raises(RuntimeError, match="late startup failure"):
        async with app.router.lifespan_context(app):
            pass
    assert events.log == ["db:init", "llm:init", "llm:close", "db:dispose"]


async def test_raising_health_check_does_not_block_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events, llm_kwargs={"health_error": TypeError("malformed")})
    async with app.router.lifespan_context(app):
        events.log.append("serving")
    assert events.log == ["db:init", "llm:init", "serving", "llm:close", "db:dispose"]


async def test_failing_llm_close_still_disposes_database(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events, llm_kwargs={"fail_close": True})
    async with app.router.lifespan_context(app):
        pass
    assert events.log[-2:] == ["llm:close", "db:dispose"]


async def test_failing_database_dispose_is_contained(monkeypatch: pytest.MonkeyPatch) -> None:
    events = _Events()
    app = _owned_app(monkeypatch, events, db_kwargs={"fail_dispose": True})
    async with app.router.lifespan_context(app):  # exits cleanly; failure is logged
        pass
    assert events.log[-2:] == ["llm:close", "db:dispose"]


async def test_failure_while_serving_releases_owned_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A failure raised while serving (propagated into the lifespan) still releases everything.
    events = _Events()
    app = _owned_app(monkeypatch, events)
    with pytest.raises(KeyError):
        async with app.router.lifespan_context(app):
            raise KeyError("boom")
    assert events.log == ["db:init", "llm:init", "llm:close", "db:dispose"]


async def test_injected_resources_are_never_closed_by_the_app() -> None:
    events = _Events()
    db, llm = _FakeDatabase(events), _FakeLLM(events)
    app = create_app(Settings(_env_file=None), database=db, llm=llm)  # type: ignore[arg-type]
    async with app.router.lifespan_context(app):
        pass
    assert events.log == ["db:init", "llm:init"]
