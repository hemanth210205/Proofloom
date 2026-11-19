"""SqlAgentStore control flow, offline (plan v6 §3.2, §4): lease rules, transaction order,
isolation set before the first statement, whole-transaction retry, failure paths, and event
parity with FakeAgentStore. Repositories are replaced by in-memory fakes with the same
semantics (tests/unit/agents_sql_fakes.py); the SQL is covered by static and integration
tests."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

from proofloom.agents.errors import (
    ExecutionBusyError,
    ExecutionSupersededError,
    RefError,
    StoreContentionError,
)
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import (
    PARENT_TASK,
    READ_COMMITTED,
    REPEATABLE_READ,
    SqlAgentStore,
)
from proofloom.agents.store import Execution, RunOutcome, StoredOutcome
from proofloom.database.models.enums import AgentRunStatus
from tests.unit.agents_fakes import FakeAgentStore, FakeClock
from tests.unit.agents_sql_fakes import FakeDB, FakeSessionFactory, NullDomain, install

LEASE = 360.0


class PgError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("driver text")
        self.sqlstate = sqlstate


def serialization_failure() -> OperationalError:
    return OperationalError("SELECT ...", {}, PgError("40001"))


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> FakeDB:
    install(monkeypatch)
    database = FakeDB()
    return database


def make_store(db: FakeDB, domain: NullDomain | None = None, *, agent: str = "planner",
               sleeps: list[float] | None = None, on_sleep: Any = None,
               ) -> tuple[SqlAgentStore, NullDomain]:
    domain = domain or NullDomain()

    async def sleep(d: float) -> None:
        if sleeps is not None:
            sleeps.append(d)
        if on_sleep is not None:
            on_sleep()

    return SqlAgentStore(FakeSessionFactory(db), {agent: domain}, sleep=sleep), domain  # type: ignore[arg-type]


def new_job(db: FakeDB) -> uuid.UUID:
    job = uuid.uuid4()
    db.jobs.add(job)
    return job


async def start(store: SqlAgentStore, job: uuid.UUID, *, scope: str = "planner",
                agent: str = "planner", **kw: Any) -> Execution | StoredOutcome:
    return await store.start(job_id=job, agent=agent, scope=scope, lease_token=uuid.uuid4(),
                             lease_seconds=LEASE, input_summary={"n": 1}, **kw)


OUT = RunOutcome(duration_ms=5, retry_count=0, token_usage={"calls": 1},
                 output_summary={"questions": 3})


def transactions(db: FakeDB) -> list[list[tuple[Any, ...]]]:
    """Split the statement log into transactions (begin … commit/rollback)."""
    out: list[list[tuple[Any, ...]]] = []
    for entry in db.log:
        if entry[0] == "begin":
            out.append([])
        else:
            out[-1].append(entry)
    return out


# ---------------------------------------------------------------- start


async def test_start_inserts_attempt_1_with_started_event_under_the_parent_lock(
        db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    execution = await start(store, job)
    assert isinstance(execution, Execution)
    assert (execution.attempt, execution.key, execution.resumed) == (1, "planner:a1", False)
    (tx,) = transactions(db)
    assert [e[0] for e in tx] == ["isolation", "lock_job", "runs_for_scope", "insert_run",
                                  "on_start", "event", "commit"]
    assert tx[0] == ("isolation", READ_COMMITTED)
    assert db.keys(job) == [f"{job}:planner:a1:started"]
    assert db.events[0]["payload"] == {"agent": "planner", "attempt": 1}


async def test_live_lease_is_busy_and_writes_nothing(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    first = await start(store, job)
    assert isinstance(first, Execution)
    before = db.snapshot()
    with pytest.raises(ExecutionBusyError) as info:
        await start(store, job)
    assert info.value.lease_expires_at == pytest.approx(db.clock() + LEASE)
    assert db.snapshot() == before
    assert transactions(db)[-1][-1] == ("rollback",)


async def test_expired_lease_is_taken_over_with_the_same_attempt(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    first = await start(store, job)
    assert isinstance(first, Execution)
    db.clock.advance(LEASE + 1)
    second = await start(store, job)
    assert isinstance(second, Execution)
    assert (second.run_id, second.attempt, second.resumed) == (first.run_id, 1, True)
    assert second.lease_token != first.lease_token
    db.clock.advance(LEASE + 1)
    third = await start(store, job)
    assert isinstance(third, Execution) and third.attempt == 1
    assert db.keys(job) == [f"{job}:planner:a1:started", f"{job}:planner:a1:takeover:1",
                            f"{job}:planner:a1:takeover:2"]
    assert len(db.runs) == 1


async def test_succeeded_returns_the_stored_result_force_and_reopen_allocate_k_plus_1(
        db: FakeDB) -> None:
    store, domain = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    await store.complete(ex, OUT, {"plan": ["q1"]})
    stored = await start(store, job)
    assert isinstance(stored, StoredOutcome)
    assert (stored.attempt, stored.result) == (1, {"plan": ["q1"]})
    reopened = await start(store, job, reopen=lambda r: r.get("plan") == ["q1"])
    assert isinstance(reopened, Execution) and reopened.attempt == 2
    await store.complete(reopened, OUT, {"plan": ["q2"]})
    forced = await start(store, job, force=True)
    assert isinstance(forced, Execution) and forced.key == "planner:a3"


async def test_failed_allocates_the_next_attempt(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    await store.fail(ex, RunOutcome(duration_ms=1, error={"code": "llm_timeout"}))
    again = await start(store, job)
    assert isinstance(again, Execution) and again.attempt == 2
    assert f"{job}:planner:a1:finished" in db.keys(job)


async def test_invalid_scope_agent_and_missing_parent(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    with pytest.raises(ValueError, match="invalid scope"):
        await start(store, job, scope="x" * 65)
    with pytest.raises(ValueError, match="unknown_agent"):
        await start(store, job, agent="nobody")
    with pytest.raises(Exception, match="parent_not_found"):
        await start(store, uuid.uuid4())
    assert db.runs == {}


async def test_task_parented_domain_locks_the_task_row(db: FakeDB) -> None:
    store, _ = make_store(db, NullDomain(parent=PARENT_TASK), agent="synthesizer")
    job = new_job(db)
    task = uuid.uuid4()
    db.tasks[task] = job
    with pytest.raises(ValueError, match="task_id required"):
        await start(store, job, agent="synthesizer", scope=f"synth:{task}:x1")
    ex = await start(store, job, agent="synthesizer", scope=f"synth:{task}:x1", task_id=task)
    assert isinstance(ex, Execution)
    assert transactions(db)[-1][1] == ("lock_task", task)


# ---------------------------------------------------------------- renew / complete / fail


async def test_renew_after_expiry_without_takeover_is_superseded(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    await store.renew(ex, lease_seconds=LEASE)
    db.clock.advance(LEASE + 1)
    with pytest.raises(ExecutionSupersededError):
        await store.renew(ex, lease_seconds=LEASE)
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.RUNNING     # left for a later takeover


async def test_complete_after_expiry_writes_nothing(db: FakeDB) -> None:
    store, domain = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    db.clock.advance(LEASE + 1)
    before = db.snapshot()
    with pytest.raises(ExecutionSupersededError):
        await store.complete(ex, OUT, {"plan": []})
    assert domain.apply_calls == 0                       # guarded UPDATE is the FIRST write
    assert db.snapshot() == before
    assert f"{job}:planner:a1:finished" not in db.keys(job)


async def test_failure_path_after_expiry_writes_nothing(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    db.clock.advance(LEASE + 1)
    before = db.snapshot()
    with pytest.raises(ExecutionSupersededError):
        await store.fail(ex, RunOutcome(duration_ms=1, error={"code": "llm_timeout"}))
    assert db.snapshot() == before


async def test_old_owner_after_takeover_is_superseded_new_owner_wins(db: FakeDB) -> None:
    store, domain = make_store(db)
    job = new_job(db)
    a = await start(store, job)
    assert isinstance(a, Execution)
    db.clock.advance(LEASE + 1)
    b = await start(store, job)
    assert isinstance(b, Execution)
    with pytest.raises(ExecutionSupersededError):
        await store.renew(a, lease_seconds=LEASE)
    with pytest.raises(ExecutionSupersededError):
        await store.complete(a, OUT, {"plan": ["a"]})
    with pytest.raises(ExecutionSupersededError):
        await store.fail(a, RunOutcome(duration_ms=1, error={"code": "x"}))
    await store.complete(b, OUT, {"plan": ["b"]})
    stored = await start(store, job)
    assert isinstance(stored, StoredOutcome) and stored.result == {"plan": ["b"]}
    assert domain.apply_calls == 1


async def test_complete_order_lock_then_guard_then_domain_then_event(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    await store.complete(ex, OUT, {"plan": []})
    tx = transactions(db)[-1]
    assert [e[0] for e in tx] == ["isolation", "lock_job", "finish", "apply", "event", "commit"]
    finished = db.events[-1]
    assert finished["key"] == f"{job}:planner:a1:finished"
    assert finished["payload"] == {"attempt": 1, "questions": 3}
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.SUCCEEDED and run["token"] is None


# ---------------------------------------------------------------- REPEATABLE READ + retry


async def test_repeatable_read_is_set_before_the_first_statement_of_every_attempt(
        db: FakeDB) -> None:
    sleeps: list[float] = []
    domain = NullDomain(isolation=REPEATABLE_READ)
    domain.fail_with = [serialization_failure()]
    store, _ = make_store(db, domain, agent="writer", sleeps=sleeps)
    job = new_job(db)
    ex = await start(store, job, agent="writer", scope="writer:v1")
    assert isinstance(ex, Execution)
    await store.complete(ex, OUT, {"v": 1})
    attempts = transactions(db)[1:]
    assert len(attempts) == 2 and domain.apply_calls == 2
    for tx in attempts:
        assert tx[0] == ("isolation", REPEATABLE_READ)
        assert [e[0] for e in tx[1:3]] == ["lock_job", "finish"]   # lease re-checked each time
    assert attempts[0][-1] == ("rollback",) and attempts[1][-1] == ("commit",)
    assert sleeps == [0.05]
    assert db.keys(job).count(f"{job}:writer:v1:a1:finished") == 1


async def test_persistent_contention_fails_the_run_with_store_contention(db: FakeDB) -> None:
    sleeps: list[float] = []
    domain = NullDomain(isolation=REPEATABLE_READ)
    domain.fail_with = [serialization_failure() for _ in range(3)]
    store, _ = make_store(db, domain, agent="writer", sleeps=sleeps)
    job = new_job(db)
    ex = await start(store, job, agent="writer", scope="writer:v1")
    assert isinstance(ex, Execution)
    with pytest.raises(StoreContentionError):
        await store.complete(ex, OUT, {"v": 1})
    assert domain.apply_calls == 3 and sleeps == [0.05, 0.2]
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.FAILED
    assert run["outcome"]["error"] == {"code": "store_contention",
                                       "reason": "serialization_failure", "retryable": True}
    assert db.events[-1]["type"] == "agent.failed"
    assert transactions(db)[-1][0] == ("isolation", READ_COMMITTED)   # separate short tx
    assert domain.stored == {}
    again = await start(store, job, agent="writer", scope="writer:v1")
    assert isinstance(again, Execution) and again.attempt == 2


async def test_lease_lost_between_retries_is_superseded(db: FakeDB) -> None:
    domain = NullDomain(isolation=REPEATABLE_READ)
    domain.fail_with = [serialization_failure()]
    store, _ = make_store(db, domain, agent="writer",
                          on_sleep=lambda: db.clock.advance(LEASE + 1))
    job = new_job(db)
    ex = await start(store, job, agent="writer", scope="writer:v1")
    assert isinstance(ex, Execution)
    with pytest.raises(ExecutionSupersededError):
        await store.complete(ex, OUT, {"v": 1})
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.RUNNING and domain.apply_calls == 1
    assert [e["type"] for e in db.events] == ["agent.started"]


async def test_read_committed_domains_are_not_retried(db: FakeDB) -> None:
    domain = NullDomain()
    domain.fail_with = [serialization_failure()]
    store, _ = make_store(db, domain)
    job = new_job(db)
    ex = await start(store, job)
    assert isinstance(ex, Execution)
    with pytest.raises(OperationalError):
        await store.complete(ex, OUT, {})
    assert domain.apply_calls == 1


async def test_integrity_abort_in_the_domain_fails_the_run_with_its_code(db: FakeDB) -> None:
    domain = NullDomain(isolation=REPEATABLE_READ)
    domain.fail_with = [RefError()]
    store, _ = make_store(db, domain, agent="writer")
    job = new_job(db)
    ex = await start(store, job, agent="writer", scope="writer:v1")
    assert isinstance(ex, Execution)
    with pytest.raises(RefError):
        await store.complete(ex, OUT, {})
    (run,) = db.runs.values()
    assert run["status"] is AgentRunStatus.FAILED
    assert run["outcome"]["error"] == {"code": "unresolvable_ref", "reason": None,
                                       "retryable": False}
    assert domain.apply_calls == 1                      # integrity errors are not retried


# ---------------------------------------------------------------- recorder + parity


async def test_recorder_over_sql_store_runs_once_then_reuses(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    recorder = AgentRunRecorder(store, lease_seconds=LEASE, clock=FakeClock())
    calls = {"n": 0}

    async def body(ctx: Any) -> dict[str, Any]:
        calls["n"] += 1
        ctx.summary["questions"] = 2
        return {"plan": ["q1", "q2"]}

    first = await recorder.run(job_id=job, agent="planner", scope="planner", body=body)
    second = await recorder.run(job_id=job, agent="planner", scope="planner", body=body)
    assert (first.reused, second.reused, calls["n"]) == (False, True, 1)
    assert second.result == {"plan": ["q1", "q2"]}


async def _scenario(store: Any, job: uuid.UUID, advance: Any) -> None:
    a = await store.start(job_id=job, agent="planner", scope="planner",
                          lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    advance(LEASE + 1)
    b = await store.start(job_id=job, agent="planner", scope="planner",
                          lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    with pytest.raises(ExecutionSupersededError):
        await store.complete(a, OUT, {"r": 1})
    await store.fail(b, RunOutcome(duration_ms=1, error={"code": "llm_timeout",
                                                         "reason": None, "retryable": True}))
    c = await store.start(job_id=job, agent="planner", scope="planner",
                          lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    await store.complete(c, OUT, {"r": 2})
    stored = await store.start(job_id=job, agent="planner", scope="planner",
                               lease_token=uuid.uuid4(), lease_seconds=LEASE, input_summary={})
    assert isinstance(stored, StoredOutcome) and stored.attempt == 2


async def test_event_parity_with_fake_agent_store(db: FakeDB) -> None:
    store, _ = make_store(db)
    job = new_job(db)
    await _scenario(store, job, db.clock.advance)
    fake = FakeAgentStore()
    await _scenario(fake, job, fake.clock.advance)
    sql_events = [(e["type"], e["key"], e["payload"]) for e in db.events]
    fake_events = [(e["type"], e["key"], e["payload"]) for e in fake.events]
    assert sql_events == fake_events


def test_store_rejects_invalid_domains() -> None:
    bad = NullDomain(isolation="SERIALIZABLE")
    with pytest.raises(ValueError):
        SqlAgentStore(FakeSessionFactory(FakeDB()), {"x": bad})  # type: ignore[arg-type]
