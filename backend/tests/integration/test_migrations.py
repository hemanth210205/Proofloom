"""Migrations are reversible, drift-free, and never touch LangGraph checkpoint tables."""

from __future__ import annotations

import psycopg
import pytest
from alembic import command

from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration

APP_TABLES = {
    "users", "research_projects", "research_jobs", "research_tasks", "sources", "evidence",
    "research_claims", "claim_evidence", "agent_runs", "approvals", "reports",
    "report_revisions", "audit_logs", "research_events",
}
# Same names langgraph-checkpoint-postgres creates via AsyncPostgresSaver.setup().
CHECKPOINT_TABLES = {
    "checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations",
}


def _tables(url: str) -> set[str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        return {r[0] for r in rows}


def test_upgrade_downgrade_roundtrip(test_db_url: str, psycopg_url: str) -> None:
    cfg = alembic_config(test_db_url)

    command.upgrade(cfg, "head")
    assert _tables(psycopg_url) == APP_TABLES | {"alembic_version"}

    command.downgrade(cfg, "base")
    assert _tables(psycopg_url) == {"alembic_version"}

    command.upgrade(cfg, "head")
    assert _tables(psycopg_url) == APP_TABLES | {"alembic_version"}


def test_no_model_drift(test_db_url: str) -> None:
    cfg = alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    command.check(cfg)  # raises if models and migrations disagree


def test_checkpoint_tables_excluded_from_migrations(test_db_url: str, psycopg_url: str) -> None:
    cfg = alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    with psycopg.connect(psycopg_url, autocommit=True) as conn:
        for name in CHECKPOINT_TABLES:
            conn.execute(f"CREATE TABLE {name} (thread_id text PRIMARY KEY)")  # noqa: S608
        # An unrelated foreign table must be ignored too.
        conn.execute("CREATE TABLE some_other_tool_table (id int PRIMARY KEY)")
    try:
        # Autogenerate must not propose dropping tables it does not own.
        command.check(cfg)
        # A full downgrade must leave them untouched.
        command.downgrade(cfg, "base")
        assert CHECKPOINT_TABLES | {"some_other_tool_table"} <= _tables(psycopg_url)
    finally:
        with psycopg.connect(psycopg_url, autocommit=True) as conn:
            for name in CHECKPOINT_TABLES | {"some_other_tool_table"}:
                conn.execute(f"DROP TABLE IF EXISTS {name}")  # noqa: S608
        command.upgrade(cfg, "head")


def test_one_pending_approval_per_job_enforced(test_db_url: str, psycopg_url: str) -> None:
    command.upgrade(alembic_config(test_db_url), "head")
    with psycopg.connect(psycopg_url) as conn:
        uid = conn.execute(
            "INSERT INTO users (email, password_hash) VALUES ('mig@test.dev', 'x') RETURNING id"
        ).fetchone()[0]
        pid = conn.execute(
            "INSERT INTO research_projects (owner_id, name) VALUES (%s, 'p') RETURNING id", (uid,)
        ).fetchone()[0]
        jid = conn.execute(
            "INSERT INTO research_jobs (project_id, owner_id, thread_id, topic) "
            "VALUES (%s, %s, 't-1', 'topic') RETURNING id",
            (pid, uid),
        ).fetchone()[0]
        conn.execute("INSERT INTO approvals (job_id, plan_snapshot) VALUES (%s, '{}')", (jid,))
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute("INSERT INTO approvals (job_id, plan_snapshot) VALUES (%s, '{}')", (jid,))
        conn.rollback()


def test_invalid_status_rejected_by_check_constraint(test_db_url: str, psycopg_url: str) -> None:
    command.upgrade(alembic_config(test_db_url), "head")
    with psycopg.connect(psycopg_url) as conn:
        uid = conn.execute(
            "INSERT INTO users (email, password_hash) VALUES ('ck@test.dev', 'x') RETURNING id"
        ).fetchone()[0]
        pid = conn.execute(
            "INSERT INTO research_projects (owner_id, name) VALUES (%s, 'p') RETURNING id", (uid,)
        ).fetchone()[0]
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO research_jobs (project_id, owner_id, thread_id, topic, status) "
                "VALUES (%s, %s, 't-2', 'topic', 'bogus')",
                (pid, uid),
            )
        conn.rollback()
