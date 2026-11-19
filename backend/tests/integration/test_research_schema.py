"""Migration 0002 constraints: the ownership chain, task_sources rules and stored-text limits.

Every test runs in one transaction that is rolled back; expected violations run inside a
savepoint so the rest of the test can continue. Uses the ``proofloom_test`` database only.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import psycopg
import pytest

pytestmark = pytest.mark.integration

STATUSES = ("candidate", "fetched", "cached", "duplicate", "rejected", "failed")
NEEDS_SOURCE = {"fetched", "cached"}


def h(tag: str) -> str:
    """Deterministic 64-char 'hash' for test rows."""
    return (tag * 64)[:64]


@dataclass
class Graph:
    conn: psycopg.Connection
    user: uuid.UUID
    j1: uuid.UUID
    j2: uuid.UUID
    t1a: uuid.UUID
    t1b: uuid.UUID
    t2: uuid.UUID
    s1: uuid.UUID
    s2: uuid.UUID
    s3: uuid.UUID
    s4: uuid.UUID

    def one(self, sql: str, params: tuple = ()) -> object:
        return self.conn.execute(sql, params).fetchone()[0]

    def add_source(self, tag: str, text: str | None = None) -> uuid.UUID:
        return self.one(
            "INSERT INTO sources (url, normalized_url, url_hash, domain, retrieved_at, "
            "content_text) VALUES (%s, %s, %s, 'x.example', now(), %s) RETURNING id",
            (f"https://x.example/{tag}", f"https://x.example/{tag}", h(tag), text))

    def link(self, job: uuid.UUID, task: uuid.UUID, source: uuid.UUID | None, tag: str,
             status: str = "fetched") -> uuid.UUID:
        return self.one(
            "INSERT INTO task_sources (job_id, task_id, source_id, url, url_hash, status) "
            "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (job, task, source, f"https://x.example/{tag}", h(tag), status))

    def evidence(self, job: uuid.UUID, task: uuid.UUID, source: uuid.UUID | None,
                 tag: str) -> uuid.UUID:
        return self.one(
            "INSERT INTO evidence (job_id, task_id, source_id, passage, passage_hash, "
            "relevance_score, ranking_score, ranking_method) "
            "VALUES (%s, %s, %s, %s, %s, 1.0, 2.5, 'bm25-v1') RETURNING id",
            (job, task, source, f"passage {tag}", h(tag)))

    def count(self, table: str) -> int:
        return self.one(f"SELECT count(*) FROM {table}")  # noqa: S608


def rejected(conn: psycopg.Connection, error: type[Exception], fn, *args) -> None:  # noqa: ANN001
    with pytest.raises(error), conn.transaction():  # savepoint: undone on failure
        fn(*args)


@pytest.fixture
def g(migrated_db: str, psycopg_url: str) -> Iterator[Graph]:
    """U → P → J1 {T1a, T1b}, J2 {T2}; S1–S4; links T1a↔S1, T1b↔S2, T2↔S3; S4 unlinked."""
    with psycopg.connect(psycopg_url) as conn:
        def one(sql: str, params: tuple = ()) -> uuid.UUID:
            return conn.execute(sql, params).fetchone()[0]

        user = one("INSERT INTO users (email, password_hash) VALUES (%s, 'x') RETURNING id",
                   (f"schema-{uuid.uuid4().hex[:8]}@test.dev",))
        project = one("INSERT INTO research_projects (owner_id, name) VALUES (%s, 'p') "
                      "RETURNING id", (user,))
        jobs = [one("INSERT INTO research_jobs (project_id, owner_id, thread_id, topic) "
                    "VALUES (%s, %s, %s, 't') RETURNING id", (project, user, uuid.uuid4().hex))
                for _ in range(2)]
        t1a, t1b = (one("INSERT INTO research_tasks (job_id, question_key, question) "
                        "VALUES (%s, %s, 'q') RETURNING id", (jobs[0], key))
                    for key in ("RQ-001", "RQ-002"))
        t2 = one("INSERT INTO research_tasks (job_id, question_key, question) "
                 "VALUES (%s, 'RQ-001', 'q') RETURNING id", (jobs[1],))
        graph = Graph(conn, user, jobs[0], jobs[1], t1a, t1b, t2, *(uuid.UUID(int=0),) * 4)
        graph.s1, graph.s2, graph.s3, graph.s4 = (graph.add_source(t) for t in "1234")
        graph.link(graph.j1, t1a, graph.s1, "1")
        graph.link(graph.j1, t1b, graph.s2, "2")
        graph.link(graph.j2, t2, graph.s3, "3")
        try:
            yield graph
        finally:
            conn.rollback()


# ---------------------------------------------------------------- evidence ownership chain

def test_evidence_for_a_source_linked_to_its_own_task_is_accepted(g: Graph) -> None:
    g.evidence(g.j1, g.t1a, g.s1, "e1")
    assert g.count("evidence") == 1


def test_evidence_rejects_source_attached_to_another_task_in_the_same_job(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, g.evidence, g.j1, g.t1a, g.s2, "e")


def test_evidence_rejects_source_attached_to_a_task_in_another_job(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, g.evidence, g.j1, g.t1a, g.s3, "e")


def test_evidence_rejects_source_without_any_task_link(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, g.evidence, g.j1, g.t1a, g.s4, "e")


def test_evidence_rejects_job_that_does_not_own_the_task(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, g.evidence, g.j2, g.t1a, g.s1, "e")


def test_evidence_source_is_required(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.NotNullViolation, g.evidence, g.j1, g.t1a, None, "e")


def test_evidence_cannot_be_moved_to_an_unlinked_source(g: Graph) -> None:
    eid = g.evidence(g.j1, g.t1a, g.s1, "e1")

    def move() -> None:
        g.conn.execute("UPDATE evidence SET source_id = %s WHERE id = %s", (g.s2, eid))

    # Since migration 0003 evidence is immutable: the trigger rejects ANY move first.
    rejected(g.conn, psycopg.errors.RestrictViolation, move)

    # The 0002 ownership FK still rejects it on its own (trigger disabled inside the savepoint,
    # which is rolled back together with the failed UPDATE).
    def move_without_trigger() -> None:
        g.conn.execute("ALTER TABLE evidence DISABLE TRIGGER evidence_immutable")
        move()

    rejected(g.conn, psycopg.errors.ForeignKeyViolation, move_without_trigger)
    enabled = g.conn.execute("SELECT tgenabled FROM pg_trigger "
                             "WHERE tgname = 'evidence_immutable'").fetchone()[0]
    assert enabled == "O"                                   # re-enabled by the rollback


# ---------------------------------------------------------------- task_sources rules

def test_task_source_rejects_job_that_does_not_own_the_task(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, g.link, g.j2, g.t1a, g.s4, "x")


def test_task_source_unique_per_url_and_per_source(g: Graph) -> None:
    # Same task + same URL hash as the existing T1a↔S1 link, different source.
    rejected(g.conn, psycopg.errors.UniqueViolation, g.link, g.j1, g.t1a, g.s4, "1")
    # Same (task, job, source) via a different URL.
    rejected(g.conn, psycopg.errors.UniqueViolation, g.link, g.j1, g.t1a, g.s1, "other-url")
    # The same source may be linked to another task (sources are shared).
    g.link(g.j1, g.t1b, g.s1, "1")


def test_multiple_unfetched_candidates_coexist(g: Graph) -> None:
    g.link(g.j1, g.t1a, None, "c1", status="candidate")
    g.link(g.j1, g.t1a, None, "c2", status="failed")
    assert g.one("SELECT count(*) FROM task_sources WHERE task_id = %s AND source_id IS NULL",
                 (g.t1a,)) == 2


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("with_source", [False, True])
def test_status_source_check(g: Graph, status: str, with_source: bool) -> None:
    source = g.add_source(f"chk-{status}") if with_source else None
    if not with_source and status in NEEDS_SOURCE:
        rejected(g.conn, psycopg.errors.CheckViolation, g.link, g.j1, g.t1a, source,
                 f"u-{status}", status)
    else:
        g.link(g.j1, g.t1a, source, f"u-{status}", status)


def test_unknown_status_rejected(g: Graph) -> None:
    rejected(g.conn, psycopg.errors.CheckViolation, g.link, g.j1, g.t1a, None, "u", "bogus")


@pytest.mark.parametrize(("column", "value"), [("search_rank", 0), ("evidence_count", -1)])
def test_counter_checks(g: Graph, column: str, value: int) -> None:
    def insert() -> None:
        g.conn.execute(
            f"INSERT INTO task_sources (job_id, task_id, url, url_hash, {column}) "  # noqa: S608
            "VALUES (%s, %s, 'https://x.example/n', %s, %s)", (g.j1, g.t1a, h("n"), value))

    rejected(g.conn, psycopg.errors.CheckViolation, insert)


# ---------------------------------------------------------------- stored page text

def test_content_text_length_ceiling(g: Graph) -> None:
    g.add_source("max", "a" * 500_000)
    rejected(g.conn, psycopg.errors.CheckViolation, g.add_source, "over", "a" * 500_001)


# ---------------------------------------------------------------- deletes

def test_deleting_a_job_removes_only_its_links_and_evidence(g: Graph) -> None:
    g.evidence(g.j1, g.t1a, g.s1, "e1")
    g.link(g.j2, g.t2, g.s1, "shared")  # S1 is also used by the other job
    g.evidence(g.j2, g.t2, g.s1, "e2")
    g.conn.execute("DELETE FROM research_jobs WHERE id = %s", (g.j1,))
    assert g.one("SELECT count(*) FROM task_sources WHERE job_id = %s", (g.j1,)) == 0
    assert g.one("SELECT count(*) FROM evidence WHERE job_id = %s", (g.j1,)) == 0
    assert g.one("SELECT count(*) FROM evidence WHERE job_id = %s", (g.j2,)) == 1
    assert g.count("sources") == 4  # global sources are never cascaded


def test_deleting_a_task_cascades_to_its_links_and_evidence(g: Graph) -> None:
    g.evidence(g.j1, g.t1a, g.s1, "e1")
    g.conn.execute("DELETE FROM research_tasks WHERE id = %s", (g.t1a,))
    assert g.one("SELECT count(*) FROM task_sources WHERE task_id = %s", (g.t1a,)) == 0
    assert g.count("evidence") == 0
    assert g.one("SELECT count(*) FROM task_sources WHERE task_id = %s", (g.t1b,)) == 1


def test_quoted_or_linked_source_cannot_be_deleted(g: Graph) -> None:
    g.evidence(g.j1, g.t1a, g.s1, "e1")

    def delete(source: uuid.UUID) -> None:
        g.conn.execute("DELETE FROM sources WHERE id = %s", (source,))

    rejected(g.conn, psycopg.errors.ForeignKeyViolation, delete, g.s1)  # quoted by evidence
    rejected(g.conn, psycopg.errors.ForeignKeyViolation, delete, g.s2)  # linked to a task
    delete(g.s4)  # unlinked sources can be removed
