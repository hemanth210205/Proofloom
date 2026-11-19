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
    "report_revisions", "audit_logs", "research_events", "task_sources",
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


def _columns(conn: psycopg.Connection, table: str) -> set[str]:
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s", (table,))
    return {r[0] for r in rows}


def test_0002_roundtrip_preserves_representative_rows(test_db_url: str, psycopg_url: str) -> None:
    """head -> 0001 -> head with real rows: data survives, the backfill relinks evidence."""
    cfg = alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    try:
        with psycopg.connect(psycopg_url) as conn:
            uid = conn.execute("INSERT INTO users (email, password_hash) "
                               "VALUES ('rt@test.dev', 'x') RETURNING id").fetchone()[0]
            pid = conn.execute("INSERT INTO research_projects (owner_id, name) "
                               "VALUES (%s, 'p') RETURNING id", (uid,)).fetchone()[0]
            jid = conn.execute(
                "INSERT INTO research_jobs (project_id, owner_id, thread_id, topic) "
                "VALUES (%s, %s, 'rt-1', 't') RETURNING id", (pid, uid)).fetchone()[0]
            tid = conn.execute("INSERT INTO research_tasks (job_id, question_key, question) "
                               "VALUES (%s, 'RQ-001', 'q') RETURNING id", (jid,)).fetchone()[0]
            sid = conn.execute(
                "INSERT INTO sources (url, normalized_url, url_hash, domain, retrieved_at, "
                "content_text) VALUES ('https://a.example/x', 'https://a.example/x', "
                "repeat('a', 64), 'a.example', now(), 'body') RETURNING id").fetchone()[0]
            conn.execute("INSERT INTO task_sources (job_id, task_id, source_id, url, url_hash, "
                         "status, evidence_count) VALUES (%s, %s, %s, 'https://a.example/x', "
                         "repeat('a', 64), 'fetched', 2)", (jid, tid, sid))
            for n in (1, 2):
                conn.execute("INSERT INTO evidence (job_id, task_id, source_id, passage, "
                             "passage_hash, relevance_score, ranking_score) "
                             "VALUES (%s, %s, %s, %s, %s, 0.5, 3.2)",
                             (jid, tid, sid, f"p{n}", str(n) * 64))
            conn.commit()

        command.downgrade(cfg, "0001")
        with psycopg.connect(psycopg_url) as conn:
            assert "task_sources" not in _tables(psycopg_url)
            assert {"content_text", "fetch_metadata"}.isdisjoint(_columns(conn, "sources"))
            assert {"ranking_score", "ranking_method"}.isdisjoint(_columns(conn, "evidence"))
            for table, expected in (("users", 1), ("research_jobs", 1), ("research_tasks", 1),
                                    ("sources", 1), ("evidence", 2)):
                assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == expected  # noqa: S608
            # The restored plain FK still ties evidence to its task.
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                conn.execute("UPDATE evidence SET task_id = gen_random_uuid()")
            conn.rollback()

        command.upgrade(cfg, "head")
        with psycopg.connect(psycopg_url) as conn:
            rows = conn.execute("SELECT job_id, task_id, source_id, status, evidence_count "
                                "FROM task_sources").fetchall()
            assert rows == [(jid, tid, sid, "fetched", 2)]  # backfilled exactly once
            assert conn.execute("SELECT count(*) FROM evidence").fetchone()[0] == 2
            # The composite FK is active again: an unlinked source cannot be quoted.
            sid2 = conn.execute(
                "INSERT INTO sources (url, normalized_url, url_hash, domain, retrieved_at) "
                "VALUES ('https://b.example', 'https://b.example', repeat('b', 64), "
                "'b.example', now()) RETURNING id").fetchone()[0]
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                conn.execute("INSERT INTO evidence (job_id, task_id, source_id, passage, "
                             "passage_hash, relevance_score) VALUES (%s, %s, %s, 'x', "
                             "repeat('c', 64), 0.1)", (jid, tid, sid2))
            conn.rollback()
    finally:
        command.upgrade(cfg, "head")
        with psycopg.connect(psycopg_url, autocommit=True) as conn:
            conn.execute("TRUNCATE users, research_projects, research_jobs, sources "
                         "RESTART IDENTITY CASCADE")
