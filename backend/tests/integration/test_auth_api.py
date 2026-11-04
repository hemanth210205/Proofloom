"""Auth endpoints against real PostgreSQL."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import psycopg
import pytest

from proofloom.core.config import Settings
from proofloom.database.session import Database
from proofloom.main import create_app

pytestmark = pytest.mark.integration

PASSWORD = "correct horse battery"


@pytest.fixture
async def client(clean_db: str) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings(_env_file=None)
    db = Database(settings.db, url=clean_db)
    app = create_app(settings, database=db)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    await db.dispose()


async def _register(c: httpx.AsyncClient, email: str = "Ada@Example.com") -> httpx.Response:
    return await c.post(
        "/api/v1/auth/register",
        json={"email": email, "password": PASSWORD, "display_name": " Ada "},
    )


async def test_register_login_me_flow(client: httpx.AsyncClient) -> None:
    r = await _register(client)
    assert r.status_code == 201, r.text
    user = r.json()
    assert user["email"] == "ada@example.com"  # normalised
    assert user["display_name"] == "Ada"
    assert "password" not in r.text and "password_hash" not in r.text

    r = await client.post(
        "/api/v1/auth/login", json={"email": "ADA@example.com", "password": PASSWORD}
    )
    assert r.status_code == 200, r.text
    token = r.json()["access_token"]
    assert r.json()["token_type"] == "bearer"

    r = await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["id"] == user["id"]
    assert r.json()["last_login_at"] is not None


async def test_duplicate_email_conflict(client: httpx.AsyncClient) -> None:
    assert (await _register(client)).status_code == 201
    r = await _register(client, "ada@example.com")
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "conflict"


async def test_wrong_password_and_unknown_user_look_identical(client: httpx.AsyncClient) -> None:
    await _register(client)
    wrong = await client.post(
        "/api/v1/auth/login", json={"email": "ada@example.com", "password": "nope-nope"}
    )
    unknown = await client.post(
        "/api/v1/auth/login", json={"email": "ghost@example.com", "password": "nope-nope"}
    )
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


async def test_invalid_token_rejected(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/auth/me", headers={"Authorization": "Bearer garbage"})
    assert r.status_code == 401


async def test_weak_and_malformed_registration_rejected(client: httpx.AsyncClient) -> None:
    short = await client.post(
        "/api/v1/auth/register", json={"email": "a@example.com", "password": "short"}
    )
    bad_email = await client.post(
        "/api/v1/auth/register", json={"email": "not-an-email", "password": PASSWORD}
    )
    extra = await client.post(
        "/api/v1/auth/register",
        json={"email": "b@example.com", "password": PASSWORD, "is_admin": True},
    )
    assert short.status_code == bad_email.status_code == extra.status_code == 422


async def test_audit_log_written_without_secrets(
    client: httpx.AsyncClient, psycopg_url: str
) -> None:
    await _register(client)
    await client.post("/api/v1/auth/login", json={"email": "ada@example.com", "password": PASSWORD})
    await client.post("/api/v1/auth/login", json={"email": "ada@example.com", "password": "bad-pw"})
    async with await psycopg.AsyncConnection.connect(psycopg_url) as conn:
        cur = await conn.execute("SELECT action, details::text FROM audit_logs ORDER BY created_at")
        rows = await cur.fetchall()
    actions = [r[0] for r in rows]
    assert actions == ["auth.register", "auth.login", "auth.login_failed"]
    assert all(PASSWORD not in r[1] for r in rows)


async def test_readiness_against_real_db(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/health/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"database": "ok"}}
