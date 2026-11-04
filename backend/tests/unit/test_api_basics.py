"""API behaviour that needs no database: error envelope, health, request ids, auth guard."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from pydantic import BaseModel

from proofloom.core.config import Settings
from proofloom.core.errors import ConflictError, register_error_handlers
from proofloom.main import create_app


class _Body(BaseModel):
    password: str
    n: int


def _error_app() -> FastAPI:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/conflict")
    async def conflict() -> None:
        raise ConflictError("already exists", details={"field": "email"})

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("secret internals")

    @app.post("/validate")
    async def validate(body: _Body) -> dict[str, int]:
        return {"n": body.n}

    return app


class _DownDatabase:
    async def ping(self) -> None:
        raise ConnectionError("db down")


class _NoQuerySession:
    """Stands in for AsyncSession; fails loudly if any query is attempted."""

    async def __aenter__(self) -> _NoQuerySession:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"unexpected database access: session.{name}")


class _UpDatabase:
    session_factory = _NoQuerySession

    async def ping(self) -> None:
        return None


def _client(app: FastAPI) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


async def test_app_error_envelope() -> None:
    async with _client(_error_app()) as c:
        r = await c.get("/conflict")
    assert r.status_code == 409
    assert r.json() == {
        "error": {"code": "conflict", "message": "already exists", "details": {"field": "email"}}
    }


async def test_unhandled_error_hides_internals() -> None:
    async with _client(_error_app()) as c:
        r = await c.get("/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "secret internals" not in r.text


async def test_validation_error_does_not_echo_input() -> None:
    async with _client(_error_app()) as c:
        r = await c.post("/validate", json={"password": "hunter2-secret", "n": "not-int"})
    assert r.status_code == 422
    body = r.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["details"][0]["loc"] == ["body", "n"]
    assert "hunter2-secret" not in r.text


async def test_unknown_route_uses_envelope() -> None:
    app = create_app(Settings(_env_file=None), database=_UpDatabase())  # type: ignore[arg-type]
    async with _client(app) as c:
        r = await c.get("/api/v1/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(("db", "status", "state"), [
    (_UpDatabase(), 200, "ok"),
    (_DownDatabase(), 503, "unavailable"),
])
async def test_readiness(db: object, status: int, state: str) -> None:
    app = create_app(Settings(_env_file=None), database=db)  # type: ignore[arg-type]
    async with _client(app) as c:
        live = await c.get("/api/v1/health/live")
        ready = await c.get("/api/v1/health/ready")
    assert live.status_code == 200
    assert ready.status_code == status
    assert ready.json()["checks"]["database"] == state
    assert "db down" not in ready.text


async def test_request_id_generated_and_propagated() -> None:
    app = create_app(Settings(_env_file=None), database=_UpDatabase())  # type: ignore[arg-type]
    async with _client(app) as c:
        generated = await c.get("/api/v1/health/live")
        echoed = await c.get("/api/v1/health/live", headers={"X-Request-ID": "abc-123"})
        rejected = await c.get("/api/v1/health/live", headers={"X-Request-ID": "bad id\n"})
    assert len(generated.headers["x-request-id"]) == 32
    assert echoed.headers["x-request-id"] == "abc-123"
    assert rejected.headers["x-request-id"] != "bad id\n"


async def test_me_requires_bearer_token() -> None:
    app = create_app(Settings(_env_file=None), database=_UpDatabase())  # type: ignore[arg-type]
    async with _client(app) as c:
        r = await c.get("/api/v1/auth/me")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthorized"
