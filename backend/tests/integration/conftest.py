"""Integration fixtures: a real PostgreSQL test database, migrated with Alembic.

The database URL comes from PL_TEST_DATABASE_URL (environment or repo-root .env) and MUST point
at a database whose name ends in ``_test`` — these tests drop and recreate the schema.

If the database is unreachable the tests are reported as SKIPPED with the reason (visible in the
``-ra`` summary). Set PL_REQUIRE_DB=1 (e.g. in CI) to turn that into a hard failure instead.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from dotenv import dotenv_values
from sqlalchemy.engine import make_url

from proofloom.core.config import REPO_ROOT, get_settings
from proofloom.database.session import Database

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _test_db_url() -> str:
    url = os.environ.get("PL_TEST_DATABASE_URL") or dotenv_values(REPO_ROOT / ".env").get(
        "PL_TEST_DATABASE_URL"
    )
    if not url:
        pytest.fail("PL_TEST_DATABASE_URL is not set (see .env.example)")
    if not (make_url(url).database or "").endswith("_test"):
        pytest.fail(f"Refusing to run destructive tests against non-test database: {url!r}")
    return url


@pytest.fixture(scope="session")
def test_db_url() -> str:
    url = _test_db_url()
    plain = make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)
    try:
        psycopg.connect(plain, connect_timeout=3).close()
    except psycopg.OperationalError as exc:
        reason = f"PostgreSQL test database unreachable ({exc.__class__.__name__}): start it " \
                 "with `docker compose up -d postgres`"
        if os.environ.get("PL_REQUIRE_DB") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return url


@pytest.fixture(scope="session")
def psycopg_url(test_db_url: str) -> str:
    return make_url(test_db_url).set(drivername="postgresql").render_as_string(hide_password=False)


def alembic_config(db_url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    cfg.attributes["db_url"] = db_url
    cfg.attributes["skip_logging_config"] = True
    return cfg


@pytest.fixture(scope="session")
def migrated_db(test_db_url: str) -> Iterator[str]:
    """Fresh schema at head for the whole session."""
    cfg = alembic_config(test_db_url)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    yield test_db_url


@pytest.fixture
async def clean_db(migrated_db: str, psycopg_url: str) -> AsyncIterator[str]:
    """Truncate all application tables before each test that needs isolation."""
    async with await psycopg.AsyncConnection.connect(psycopg_url, autocommit=True) as conn:
        await conn.execute(
            "TRUNCATE users, audit_logs, research_projects, research_jobs, sources "
            "RESTART IDENTITY CASCADE"
        )
    yield migrated_db


@pytest.fixture
async def pg(clean_db: str, psycopg_url: str) -> AsyncIterator[psycopg.AsyncConnection]:
    """A psycopg connection for seeding/inspecting (Phase 4 tests). These tests COMMIT rows,
    so the tables are truncated afterwards too."""
    async with await psycopg.AsyncConnection.connect(psycopg_url) as conn:
        yield conn
    async with await psycopg.AsyncConnection.connect(psycopg_url, autocommit=True) as conn:
        await conn.execute(
            "TRUNCATE users, audit_logs, research_projects, research_jobs, sources "
            "RESTART IDENTITY CASCADE"
        )


@pytest.fixture
async def database(clean_db: str) -> AsyncIterator[Database]:
    """The application's async engine/session factory on the test database."""
    db = Database(get_settings().db, url=clean_db)
    try:
        yield db
    finally:
        await db.dispose()
