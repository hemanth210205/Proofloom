"""Migration 0003 against the real PostgreSQL ``_test`` database (plan v6 §7, §10): backfill,
each validation aborting the WHOLE migration (schema unchanged afterwards), FK matrix
rejections, triggers, the approved-revision FK backed by the 0001 unique, and the round trip.

The "missing parent" validation branches cannot be reached on a normal schema (NOT NULL FKs to
primary keys prevent orphans), so they are covered statically by
tests/unit/test_migration_0003_static.py; the reachable branches (claim whose revision belongs
to another report, cross-job evidence citation) are exercised here.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from alembic import command

from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration

TRUNCATE = ("TRUNCATE users, audit_logs, research_projects, research_jobs, sources "
            "RESTART IDENTITY CASCADE")


@pytest.fixture
def at_0002(test_db_url: str, psycopg_url: str) -> Iterator[Any]:
    cfg = alembic_config(test_db_url)
    command.upgrade(cfg, "head")
    with psycopg.connect(psycopg_url, autocommit=True) as conn:
        conn.execute(TRUNCATE)
    command.downgrade(cfg, "0002")
    try:
        yield cfg
    finally:
        with psycopg.connect(psycopg_url, autocommit=True) as conn:
            conn.execute(TRUNCATE)
        command.upgrade(cfg, "head")


def _columns(conn: psycopg.Connection[Any], table: str) -> set[str]:
    rows = conn.execute("SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = %s", (table,))
    return {r[0] for r in rows}


def _version(conn: psycopg.Connection[Any]) -> str:
    return conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]


def _job(conn: psycopg.Connection[Any], tag: str) -> dict[str, Any]:
    uid = conn.execute("INSERT INTO users (email, password_hash) VALUES (%s, 'x') "
                       "RETURNING id", (f"{tag}@m3.dev",)).fetchone()[0]
    pid = conn.execute("INSERT INTO research_projects (owner_id, name) VALUES (%s, 'p') "
                       "RETURNING id", (uid,)).fetchone()[0]
    jid = conn.execute("INSERT INTO research_jobs (project_id, owner_id, thread_id, topic) "
                       "VALUES (%s, %s, %s, 't') RETURNING id", (pid, uid, tag)).fetchone()[0]
    tid = conn.execute("INSERT INTO research_tasks (job_id, question_key, question) "
                       "VALUES (%s, 'RQ-001', 'q') RETURNING id", (jid,)).fetchone()[0]
    sid = conn.execute(
        "INSERT INTO sources (url, normalized_url, url_hash, domain, retrieved_at) "
        "VALUES (%s, %s, md5(%s) || md5(%s), 'x.example', now()) RETURNING id",
        (f"https://{tag}.example", f"https://{tag}.example", tag, tag + "2")).fetchone()[0]
    conn.execute("INSERT INTO task_sources (job_id, task_id, source_id, url, url_hash, status) "
                 "SELECT %s, %s, id, url, url_hash, 'fetched' FROM sources WHERE id = %s",
                 (jid, tid, sid))
    eid = conn.execute("INSERT INTO evidence (job_id, task_id, source_id, passage, passage_hash, "
                       "relevance_score) VALUES (%s, %s, %s, 'p', md5(%s) || md5('e'), 0.5) "
                       "RETURNING id", (jid, tid, sid, tag)).fetchone()[0]
    rid = conn.execute("INSERT INTO reports (job_id, title, current_version) "
                       "VALUES (%s, 'r', 1) RETURNING id", (jid,)).fetchone()[0]
    vid = conn.execute("INSERT INTO report_revisions (report_id, version, content) "
                       "VALUES (%s, 1, '{}') RETURNING id", (rid,)).fetchone()[0]
    return {"job": jid, "task": tid, "source": sid, "evidence": eid, "report": rid,
            "revision": vid}


def _claim(conn: psycopg.Connection[Any], report: Any, revision: Any, evidence: Any) -> Any:
    cid = conn.execute("INSERT INTO research_claims (report_id, revision_id, claim_text) "
                       "VALUES (%s, %s, 'c') RETURNING id", (report, revision)).fetchone()[0]
    conn.execute("INSERT INTO claim_evidence (claim_id, evidence_id, relationship_type) "
                 "VALUES (%s, %s, 'supports')", (cid, evidence))
    return cid


def test_backfill_fills_both_job_ids(at_0002: Any, psycopg_url: str) -> None:
    with psycopg.connect(psycopg_url) as conn:
        a = _job(conn, "bf-a")
        cid = _claim(conn, a["report"], a["revision"], a["evidence"])
        conn.commit()
    command.upgrade(at_0002, "head")
    with psycopg.connect(psycopg_url) as conn:
        assert conn.execute("SELECT job_id FROM research_claims WHERE id = %s",
                            (cid,)).fetchone()[0] == a["job"]
        assert conn.execute("SELECT job_id FROM claim_evidence WHERE claim_id = %s",
                            (cid,)).fetchone()[0] == a["job"]


@pytest.mark.parametrize("case", ["revision_of_other_report", "cross_job_citation"])
def test_each_validation_aborts_the_whole_migration(at_0002: Any, psycopg_url: str,
                                                    case: str) -> None:
    with psycopg.connect(psycopg_url) as conn:
        a, b = _job(conn, f"{case}-a"), _job(conn, f"{case}-b")
        if case == "revision_of_other_report":
            _claim(conn, a["report"], b["revision"], a["evidence"])
            message = "0003: 1 claims whose revision belongs to another report"
        else:
            _claim(conn, a["report"], a["revision"], b["evidence"])
            message = "0003: 1 cross-job evidence citations"
        conn.commit()
    with pytest.raises(Exception, match=message):
        command.upgrade(at_0002, "head")
    with psycopg.connect(psycopg_url) as conn:
        assert _version(conn) == "0002"                         # nothing applied
        assert "job_id" not in _columns(conn, "research_claims")
        assert "lease_token" not in _columns(conn, "agent_runs")
        conn.execute("DELETE FROM research_claims")
        conn.commit()


def test_constraints_triggers_and_fk_target_after_upgrade(at_0002: Any,
                                                          psycopg_url: str) -> None:
    command.upgrade(at_0002, "head")
    with psycopg.connect(psycopg_url) as conn:
        backing = conn.execute(
            "SELECT i.relname FROM pg_constraint c JOIN pg_class i ON i.oid = c.conindid "
            "WHERE c.conname = 'fk_reports_approved_revision'").fetchone()[0]
        assert backing == "uq_report_revisions_report_id_version"
        triggers = {r[0] for r in conn.execute(
            "SELECT tgname FROM pg_trigger WHERE NOT tgisinternal")}
        assert {"evidence_immutable", "report_revisions_content_immutable"} <= triggers
        a, b = _job(conn, "fk-a"), _job(conn, "fk-b")
        conn.commit()
        # claim whose report belongs to another job
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("INSERT INTO research_claims (report_id, revision_id, job_id, "
                         "claim_text) VALUES (%s, %s, %s, 'c')",
                         (a["report"], a["revision"], b["job"]))
        conn.rollback()
        # claim whose revision belongs to another report
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("INSERT INTO research_claims (report_id, revision_id, job_id, "
                         "claim_text) VALUES (%s, %s, %s, 'c')",
                         (a["report"], b["revision"], a["job"]))
        conn.rollback()
        cid = conn.execute("INSERT INTO research_claims (report_id, revision_id, job_id, "
                           "claim_text) VALUES (%s, %s, %s, 'c') RETURNING id",
                           (a["report"], a["revision"], a["job"])).fetchone()[0]
        conn.commit()
        # citing evidence of another job (the citation FK is DEFERRED: fails at COMMIT)
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("INSERT INTO claim_evidence (claim_id, evidence_id, job_id, "
                         "relationship_type) VALUES (%s, %s, %s, 'supports')",
                         (cid, b["evidence"], a["job"]))
            conn.commit()
        conn.rollback()
        deferred = conn.execute(
            "SELECT condeferrable, condeferred, confdeltype FROM pg_constraint "
            "WHERE conname = 'fk_claim_evidence_evidence_job'").fetchone()
        assert deferred == (True, True, "a")                   # 'a' = NO ACTION
        conn.execute("INSERT INTO claim_evidence (claim_id, evidence_id, job_id, "
                     "relationship_type) VALUES (%s, %s, %s, 'supports')",
                     (cid, a["evidence"], a["job"]))
        conn.commit()
        # cited evidence cannot be deleted, directly or through a task_sources cascade
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("DELETE FROM evidence WHERE id = %s", (a["evidence"],))
            conn.commit()
        conn.rollback()
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute("DELETE FROM task_sources WHERE task_id = %s", (a["task"],))
            conn.commit()
        conn.rollback()
        assert conn.execute("SELECT count(*) FROM evidence WHERE id = %s",
                            (a["evidence"],)).fetchone()[0] == 1
        # approved_version must name an existing version of THIS report
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("UPDATE reports SET approved_version = 5 WHERE id = %s",
                         (a["report"],))
        conn.rollback()
        conn.execute("UPDATE reports SET approved_version = 1 WHERE id = %s", (a["report"],))
        conn.commit()
        # immutability triggers
        with pytest.raises(psycopg.errors.RestrictViolation):
            conn.execute("UPDATE evidence SET relevance_score = 0.9 WHERE id = %s",
                         (a["evidence"],))
        conn.rollback()
        with pytest.raises(psycopg.errors.RestrictViolation):
            conn.execute("UPDATE report_revisions SET content = '{\"x\": 1}' WHERE id = %s",
                         (a["revision"],))
        conn.rollback()
        conn.execute("UPDATE report_revisions SET critic_review = '{}', critic_score = 80 "
                     "WHERE id = %s", (a["revision"],))
        conn.commit()
        # a job delete cascades through everything (NO ACTION checked at statement end)
        conn.execute("DELETE FROM research_jobs WHERE id = %s", (a["job"],))
        conn.commit()
        assert conn.execute("SELECT count(*) FROM claim_evidence").fetchone()[0] == 0


def test_round_trip_keeps_rows_and_the_0001_unique(at_0002: Any, psycopg_url: str) -> None:
    command.upgrade(at_0002, "head")
    with psycopg.connect(psycopg_url) as conn:
        a = _job(conn, "rt3")
        cid = conn.execute("INSERT INTO research_claims (report_id, revision_id, job_id, "
                           "claim_text) VALUES (%s, %s, %s, 'c') RETURNING id",
                           (a["report"], a["revision"], a["job"])).fetchone()[0]
        conn.execute("INSERT INTO claim_evidence (claim_id, evidence_id, job_id, "
                     "relationship_type) VALUES (%s, %s, %s, 'supports')",
                     (cid, a["evidence"], a["job"]))
        conn.commit()
    command.downgrade(at_0002, "0002")
    with psycopg.connect(psycopg_url) as conn:
        assert "job_id" not in _columns(conn, "claim_evidence")
        assert conn.execute("SELECT count(*) FROM claim_evidence").fetchone()[0] == 1
        names = {r[0] for r in conn.execute("SELECT conname FROM pg_constraint")}
        assert "uq_report_revisions_report_id_version" in names
        assert "fk_claim_evidence_evidence_id_evidence" in names
        triggers = {r[0] for r in conn.execute(
            "SELECT tgname FROM pg_trigger WHERE NOT tgisinternal")}
        assert not {"evidence_immutable", "report_revisions_content_immutable"} & triggers
    command.upgrade(at_0002, "head")
    with psycopg.connect(psycopg_url) as conn:
        assert conn.execute("SELECT job_id FROM claim_evidence").fetchone()[0] == a["job"]
