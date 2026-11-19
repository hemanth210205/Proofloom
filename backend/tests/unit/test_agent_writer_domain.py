"""WriterDomain: the DB mechanics of the Writer finish transaction (plan v6 §3.2 steps 3-7),
offline with the in-memory repositories: lock order, source ids derived from locked evidence
only, ownership / integrity aborts (nothing persisted, run failed with the code), snapshot and
provenance, claims per cited sentence, revision versioning, whole-transaction retry."""

from __future__ import annotations

import hashlib
import uuid
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from proofloom.agents.errors import (
    AgentError,
    EvidenceIntegrityError,
    ForeignRefError,
    RefError,
)
from proofloom.agents.render import Draft, Section, Sentence
from proofloom.agents.sql_store import (
    REPEATABLE_READ,
    WRITER_RESULT_KEY,
    CitedEvidence,
    SqlAgentStore,
    WriterCommit,
    WriterDomain,
    writer_version,
)
from proofloom.agents.store import Execution, RunOutcome, StoredOutcome
from proofloom.database.models.enums import AgentRunStatus
from tests.unit.agents_sql_fakes import FakeDB, FakeSessionFactory, install, seed_valid_binding

LEASE = 360.0
OUT = RunOutcome(duration_ms=1, output_summary={"sentences": 3})


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PgError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("x")
        self.sqlstate = sqlstate


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> FakeDB:
    install(monkeypatch)
    return FakeDB()


def seed(db: FakeDB) -> dict[str, Any]:
    job, task = uuid.uuid4(), uuid.uuid4()
    db.jobs.add(job)
    db.tasks[task] = job
    s_hi, s_lo = uuid.uuid4(), uuid.uuid4()
    db.sources[s_hi] = {"url": "https://b.example/r", "title": "Report B", "domain": "b.example",
                        "content_hash": h("text b"), "url_hash": "f" * 64}
    db.sources[s_lo] = {"url": "https://a.example/r", "title": "Report A", "domain": "a.example",
                        "content_hash": h("text a2"), "url_hash": "0" * 64}
    ev = {}
    for name, source, passage, src_hash in (("E1", s_hi, "Panels hit 24 percent.", h("text b")),
                                            ("E2", s_lo, "Costs fell 10 percent.", h("text a"))):
        i = uuid.uuid4()
        db.evidence[i] = {"job_id": job, "task_id": task, "source_id": source,
                          "passage": passage, "passage_hash": h(passage),
                          "extraction_metadata": {"source_content_hash": src_hash}}
        ev[name] = i
    seed_valid_binding(db, job, [task])                     # the revision's binding inputs
    return {"job": job, "task": task, "ev": ev, "s_hi": s_hi, "s_lo": s_lo}


def draft(refs1: tuple[str, ...] = ("T1-E1",), refs2: tuple[str, ...] = ("T1-E2", "T1-E1"),
          ) -> Draft:
    return Draft(title="Solar 2026",
                 summary=((Sentence("Efficiency rose.", refs1), Sentence("Uncited remark.")),),
                 sections=(Section("Q1", ((Sentence("Costs fell.", refs2),),)),))


def cited(world: dict[str, Any], db: FakeDB) -> dict[str, CitedEvidence]:
    return {f"T1-{n}": CitedEvidence(i, world["task"], db.evidence[i]["passage_hash"])
            for n, i in world["ev"].items()}


async def run_writer(db: FakeDB, world: dict[str, Any], commit: WriterCommit, *,
                     domain: WriterDomain | None = None, scope: str | None = None,
                     ) -> tuple[SqlAgentStore, Execution]:
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": domain or WriterDomain()},  # type: ignore[arg-type]
                          sleep=_nosleep)
    ex = await store.start(job_id=world["job"], agent="writer",
                           scope=scope or f"writer:v{commit.version}", lease_token=uuid.uuid4(),
                           lease_seconds=LEASE, input_summary={})
    assert isinstance(ex, Execution)
    await store.complete(ex, OUT, {WRITER_RESULT_KEY: commit})
    return store, ex


async def _nosleep(_: float) -> None:
    return None


def last_tx(db: FakeDB) -> list[tuple[Any, ...]]:
    idx = max(i for i, e in enumerate(db.log) if e[0] == "begin")
    return db.log[idx + 1:]


# ---------------------------------------------------------------- success


async def test_v1_commit_persists_report_revision_claims_and_snapshot(db: FakeDB) -> None:
    world = seed(db)
    order: list[str] = []

    async def hook(session: Any) -> None:
        order.append("hook")
        db.log.append(("hook",))

    await run_writer(db, world, WriterCommit(1, draft(), cited(world, db)),
                     domain=WriterDomain(before_source_lock=hook))
    tx = last_tx(db)
    names = [e[0] for e in tx]
    assert tx[0] == ("isolation", REPEATABLE_READ)
    # global lock order: job → (lease) → the job's tasks FOR SHARE (binding re-check) →
    # cited evidence → their sources
    assert names[:10] == ["isolation", "lock_job", "finish", "job_inputs", "binding_tasks",
                          "lock_evidence", "hook", "lock_sources", "citation_rows",
                          "report_for_job"]
    assert names[-2:] == ["event", "commit"]
    assert tx[4] == ("binding_tasks", world["job"], True)          # FOR SHARE
    ids = sorted(world["ev"].values())
    assert tx[5] == ("lock_evidence", tuple(ids))                  # ORDER BY id
    assert tx[7] == ("lock_sources", (world["s_lo"], world["s_hi"]))  # ORDER BY url_hash
    (report,) = db.reports.values()
    assert (report["current_version"], report["title"]) == (1, "Solar 2026")
    (rev,) = db.revisions.values()
    assert rev["version"] == 1
    citations = rev["content"]["citations"]
    assert set(citations) == {"T1-E1", "T1-E2"}
    assert citations["T1-E1"]["provenance"] == "same_text"
    assert citations["T1-E2"]["provenance"] == "source_changed"
    assert "## References" in rev["markdown"] and "https://b.example/r" in rev["markdown"]
    assert "source updated since this passage was collected" in rev["markdown"]
    assert [c["claim_text"] for c in db.claims.values()] == ["Efficiency rose.", "Costs fell."]
    assert [c["section"] for c in db.claims.values()] == ["summary", "section:1"]
    assert len(db.claim_evidence) == 3
    assert all(ce["job_id"] == world["job"] for ce in db.claim_evidence)
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.SUCCEEDED


async def test_v2_follows_v1_and_stored_outcome_loads_ids(db: FakeDB) -> None:
    world = seed(db)
    store, _ = await run_writer(db, world, WriterCommit(1, draft(), cited(world, db)))
    await run_writer(db, world, WriterCommit(2, draft(refs1=("T1-E2",)), cited(world, db)))
    (report,) = db.reports.values()
    assert report["current_version"] == 2
    assert sorted(r["version"] for r in db.revisions.values()) == [1, 2]
    stored = await store.start(job_id=world["job"], agent="writer", scope="writer:v1",
                               lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    assert isinstance(stored, StoredOutcome) and stored.result["version"] == 1


async def test_serialization_failure_retries_the_whole_transaction_once(db: FakeDB) -> None:
    world = seed(db)
    calls = {"n": 0}

    async def hook(session: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("SELECT ... FOR SHARE", {}, PgError("40001"))

    await run_writer(db, world, WriterCommit(1, draft(), cited(world, db)),
                     domain=WriterDomain(before_source_lock=hook))
    assert calls["n"] == 2
    assert len(db.revisions) == 1 and len(db.reports) == 1 and len(db.claims) == 2
    finished = [e for e in db.events if e["type"] == "agent.finished"]
    assert len(finished) == 1


# ---------------------------------------------------------------- aborts (nothing persisted)


async def _abort(db: FakeDB, world: dict[str, Any], commit: WriterCommit, exc: type[Exception],
                 code: str, *, scope: str | None = None) -> None:
    with pytest.raises(exc):
        await run_writer(db, world, commit, scope=scope)
    assert db.reports == {} and db.revisions == {} and db.claims == {}
    assert db.claim_evidence == []
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.FAILED
    assert run["outcome"]["error"]["code"] == code
    assert [e["type"] for e in db.events] == ["agent.started", "agent.failed"]


async def test_missing_evidence_is_unresolvable(db: FakeDB) -> None:
    world = seed(db)
    refs = cited(world, db)
    del db.evidence[world["ev"]["E2"]]                  # deleted by an in-place rerun
    await _abort(db, world, WriterCommit(1, draft(), refs), RefError, "unresolvable_ref")


async def test_ref_not_in_the_cited_map_is_unresolvable(db: FakeDB) -> None:
    world = seed(db)
    await _abort(db, world, WriterCommit(1, draft(refs1=("T9-E9",)), cited(world, db)),
                 RefError, "unresolvable_ref")


async def test_evidence_of_another_job_is_a_foreign_ref(db: FakeDB) -> None:
    world = seed(db)
    db.evidence[world["ev"]["E1"]]["job_id"] = uuid.uuid4()
    await _abort(db, world, WriterCommit(1, draft(), cited(world, db)), ForeignRefError,
                 "foreign_ref")


async def test_evidence_of_another_task_is_a_foreign_ref(db: FakeDB) -> None:
    world = seed(db)
    refs = cited(world, db)
    refs["T1-E1"] = CitedEvidence(world["ev"]["E1"], uuid.uuid4(), refs["T1-E1"].passage_hash)
    await _abort(db, world, WriterCommit(1, draft(), refs), ForeignRefError, "foreign_ref")


@pytest.mark.parametrize("tamper", ["stored_passage", "expected_hash"])
async def test_hash_mismatch_is_critical(db: FakeDB, tamper: str) -> None:
    world = seed(db)
    refs = cited(world, db)
    if tamper == "stored_passage":
        db.evidence[world["ev"]["E1"]]["passage"] = "Panels hit 99 percent."
    else:
        refs["T1-E1"] = CitedEvidence(world["ev"]["E1"], world["task"], "0" * 64)
    await _abort(db, world, WriterCommit(1, draft(), refs), EvidenceIntegrityError,
                 "evidence_hash_mismatch")


async def test_version_must_be_current_plus_one(db: FakeDB) -> None:
    world = seed(db)
    await _abort(db, world, WriterCommit(2, draft(), cited(world, db)), AgentError,
                 "version_conflict")


async def test_scope_and_commit_version_must_agree(db: FakeDB) -> None:
    world = seed(db)
    await _abort(db, world, WriterCommit(1, draft(), cited(world, db)), AgentError,
                 "version_conflict", scope="writer:v3")


def test_writer_scope_parsing() -> None:
    assert writer_version("writer:v12") == 12
    for bad in ("writer:v0", "writer:1", "critic:v1", "writer:v1:a1"):
        with pytest.raises(ValueError):
            writer_version(bad)
