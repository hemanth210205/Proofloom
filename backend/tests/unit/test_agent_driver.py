"""Stage 4.7 offline: plan approval (``SqlApprovalStore`` over the in-memory repositories),
the sequential driver ``run_job`` with fake agents, and the new CLI commands (dispatch only).
No database, network, Ollama or real agent job."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from typing import Any

import pytest

from proofloom import cli
from proofloom.agents import driver
from proofloom.agents.decide import Decision
from proofloom.agents.driver import (
    APPROVAL_DECIDED,
    APPROVAL_REQUESTED,
    APPROVAL_SUPERSEDED,
    AUTO_APPROVE_FEEDBACK,
    DriverDeps,
    SqlApprovalStore,
    run_job,
)
from proofloom.agents.errors import AgentError, ExecutionBusyError
from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
from proofloom.database.models.enums import ApprovalStatus, JobStatus
from proofloom.database.repositories.approvals import (
    approvals_for_job_stmt,
    lock_job_for_owner_stmt,
)
from proofloom.llm.errors import LLMUnavailableError
from proofloom.research.store import TaskNotRunnableError
from tests.unit.agents_sql_fakes import FakeDB, FakeSessionFactory, install_approvals

OWNER = uuid.UUID("00000000-0000-4000-8000-0000000000aa")
OTHER = uuid.UUID("00000000-0000-4000-8000-0000000000ab")
JOB = uuid.UUID("00000000-0000-4000-8000-0000000000bb")


def plan(attempt: int = 1, *, questions: tuple[str, ...] = ("What is X?", "Why Y?")) -> dict:
    raw = json.dumps({"questions": [{"question": q, "queries": []} for q in questions]})
    limits = PlanLimits(2, 5, 300, 2, 400)
    return build_plan(draft_schema(limits).model_validate_json(raw), attempt=attempt,
                      limits=limits)[0].to_json()


@pytest.fixture
def db(monkeypatch: pytest.MonkeyPatch) -> FakeDB:
    install_approvals(monkeypatch)
    database = FakeDB()
    database.jobs.add(JOB)
    database.job_owner[JOB] = OWNER
    database.job_status[JOB] = JobStatus.QUEUED
    database.plans[JOB] = plan(1)
    return database


def store(db: FakeDB) -> SqlApprovalStore:
    return SqlApprovalStore(FakeSessionFactory(db))  # type: ignore[arg-type]


def events(db: FakeDB, etype: str | None = None) -> list[dict[str, Any]]:
    return [e for e in db.events if etype is None or e["type"] == etype]


# ---------------------------------------------------------------- request


async def test_request_snapshots_the_current_plan_and_awaits_approval(db: FakeDB) -> None:
    view = await store(db).request(OWNER, JOB)
    (row,) = db.approvals
    assert (view.id, view.status, view.plan_attempt) == (row["id"], ApprovalStatus.PENDING, 1)
    assert row["plan_snapshot"] == db.plans[JOB] and row["interrupt_id"] == "plan:a1"
    assert row["edited_plan"] is None and row["decided_by"] is None
    assert db.job_status[JOB] is JobStatus.AWAITING_APPROVAL
    (event,) = events(db)
    assert event["type"] == APPROVAL_REQUESTED and event["agent"] == "driver"
    assert event["payload"] == {"approval_id": str(row["id"]), "plan_attempt": 1}
    assert event["key"] == f"{JOB}:approval:{row['id']}:requested"
    names = [e[0] for e in db.log]
    assert names[:3] == ["begin", "isolation", "lock_job_for_owner"]
    assert db.transactions == ["READ COMMITTED"]


async def test_request_is_idempotent(db: FakeDB) -> None:
    first = await store(db).request(OWNER, JOB)
    again = await store(db).request(OWNER, JOB)
    assert again == first and len(db.approvals) == 1 and len(events(db)) == 1


async def test_replanning_supersedes_the_pending_approval(db: FakeDB) -> None:
    old = await store(db).request(OWNER, JOB)
    db.plans[JOB] = plan(2, questions=("What is A?", "What is B?"))
    new = await store(db).request(OWNER, JOB)
    assert new.id != old.id and new.plan_attempt == 2
    assert [(a["status"], a["interrupt_id"]) for a in db.approvals] == [
        (ApprovalStatus.SUPERSEDED, "plan:a1"), (ApprovalStatus.PENDING, "plan:a2")]
    assert [e["type"] for e in events(db)] == [APPROVAL_REQUESTED, APPROVAL_SUPERSEDED,
                                               APPROVAL_REQUESTED]


# ---------------------------------------------------------------- decide


async def test_approve_records_who_when_and_runs_the_job(db: FakeDB) -> None:
    pending = await store(db).request(OWNER, JOB)
    view = await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER,
                                  feedback="  Looks   good ")
    (row,) = db.approvals
    assert (view.id, view.status) == (pending.id, ApprovalStatus.APPROVED)
    assert (row["status"], row["decided_by"], row["feedback"]) == (
        ApprovalStatus.APPROVED, OWNER, "Looks good")
    assert row["decided_at"] is not None and db.job_status[JOB] is JobStatus.RUNNING
    decided = events(db, APPROVAL_DECIDED)[0]
    assert decided["payload"] == {"approval_id": str(row["id"]), "plan_attempt": 1,
                                  "status": "approved", "auto": False}
    assert "good" not in json.dumps([e["payload"] for e in db.events]).lower()


async def test_reject_fails_the_job_with_a_code(db: FakeDB) -> None:
    await store(db).request(OWNER, JOB)
    view = await store(db).decide(OWNER, JOB, approve=False, decided_by=OWNER)
    assert view.status is ApprovalStatus.REJECTED
    assert db.job_status[JOB] is JobStatus.FAILED
    assert db.job_error[JOB] == {"code": "plan_rejected", "reason": None, "retryable": False}


async def test_repeated_decisions_are_idempotent_and_the_opposite_is_refused(
        db: FakeDB) -> None:
    await store(db).request(OWNER, JOB)
    first = await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER)
    snapshot = (json.dumps(db.approvals, default=str), dict(db.job_status), len(db.events))
    again = await store(db).decide(OWNER, JOB, approve=True, decided_by=OTHER)
    assert again == first
    with pytest.raises(AgentError) as err:
        await store(db).decide(OWNER, JOB, approve=False, decided_by=OWNER)
    assert err.value.code == "approval_already_decided"
    assert (json.dumps(db.approvals, default=str), dict(db.job_status), len(db.events)) == \
        snapshot


async def test_deciding_without_a_request_is_refused(db: FakeDB) -> None:
    with pytest.raises(AgentError) as err:
        await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER)
    assert err.value.code == "approval_missing" and db.approvals == []


async def test_a_stale_approval_is_superseded_never_approved(db: FakeDB) -> None:
    await store(db).request(OWNER, JOB)
    db.plans[JOB] = plan(2, questions=("What is A?", "What is B?"))     # re-planned
    with pytest.raises(AgentError) as err:
        await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER)
    assert err.value.code == "stale_approval"
    (row,) = db.approvals
    assert row["status"] is ApprovalStatus.SUPERSEDED and row["decided_by"] is None
    assert db.job_status[JOB] is JobStatus.AWAITING_APPROVAL            # not running
    assert [e["type"] for e in events(db)] == [APPROVAL_REQUESTED, APPROVAL_SUPERSEDED]


@pytest.mark.parametrize("method", ["request", "decide"])
async def test_only_the_owner_can_request_or_decide(db: FakeDB, method: str) -> None:
    if method == "decide":
        await store(db).request(OWNER, JOB)
    before = (json.dumps(db.approvals, default=str), dict(db.job_status))
    with pytest.raises(AgentError) as err:
        if method == "request":
            await store(db).request(OTHER, JOB)
        else:
            await store(db).decide(OTHER, JOB, approve=True, decided_by=OTHER)
    assert err.value.code == "job_not_found"
    assert (json.dumps(db.approvals, default=str), dict(db.job_status)) == before


@pytest.mark.parametrize(("stored", "code"), [(None, "plan_missing"),
                                              ({"format": "x"}, "invalid_plan")])
async def test_a_missing_or_invalid_plan_cannot_be_approved(db: FakeDB, stored: Any,
                                                            code: str) -> None:
    db.plans[JOB] = stored
    with pytest.raises(AgentError) as err:
        await store(db).request(OWNER, JOB)
    assert err.value.code == code and db.approvals == []


async def test_a_failure_inside_decide_rolls_the_whole_transaction_back(
        db: FakeDB, monkeypatch: pytest.MonkeyPatch) -> None:
    await store(db).request(OWNER, JOB)
    from tests.unit.agents_sql_fakes import FakeApprovalRepository

    async def crash(self: Any, *a: Any, **kw: Any) -> None:
        raise RuntimeError("crash after the approval row was updated")

    monkeypatch.setattr(FakeApprovalRepository, "set_job_status", crash)
    with pytest.raises(RuntimeError):
        await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER)
    (row,) = db.approvals
    assert row["status"] is ApprovalStatus.PENDING and row["decided_by"] is None
    assert db.job_status[JOB] is JobStatus.AWAITING_APPROVAL
    assert [e["type"] for e in events(db)] == [APPROVAL_REQUESTED]


async def test_feedback_is_capped_and_stays_out_of_events(db: FakeDB) -> None:
    await store(db).request(OWNER, JOB)
    await store(db).decide(OWNER, JOB, approve=False, decided_by=OWNER,
                           feedback="secret " * 1000)
    assert len(db.approvals[0]["feedback"]) == driver.MAX_FEEDBACK_CHARS
    assert "secret" not in json.dumps([e["payload"] for e in db.events])


def test_repository_sql_locks_the_owners_job_first() -> None:
    from sqlalchemy.dialects import postgresql

    def sql(stmt: Any) -> str:
        return str(stmt.compile(dialect=postgresql.dialect()))

    lock = sql(lock_job_for_owner_stmt(OWNER, JOB))
    assert "research_jobs.owner_id = " in lock and lock.rstrip().endswith("FOR NO KEY UPDATE")
    rows = sql(approvals_for_job_stmt(JOB))
    assert "ORDER BY approvals.created_at, approvals.id" in rows and "FOR UPDATE" in rows


# ---------------------------------------------------------------- run_job (fake agents)


class FakeAgents:
    def __init__(self, db: FakeDB, *, tasks: int = 2, version: int = 0,
                 decision: Decision = Decision.APPROVE, score: int = 90,
                 fail: dict[str, BaseException] | None = None,
                 attempts: list[int] | None = None) -> None:
        self.db = db
        self.tasks = [uuid.UUID(int=100 + i) for i in range(tasks)]
        self.version = version
        self.decision, self.score = decision, score
        self.fail = fail or {}
        self.attempts = attempts or [1]
        self.calls: list[str] = []

        self.reconciled: list[uuid.UUID] = []

    def _step(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail:
            raise self.fail[name]

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> None:
        self.reconciled.append(job_id)          # recorded apart from the stage calls
        if "reconcile" in self.fail:
            raise self.fail["reconcile"]

    async def plan(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        self._step("plan")
        attempt = self.attempts.pop(0) if len(self.attempts) > 1 else self.attempts[0]
        self.db.plans[job_id] = plan(attempt, questions=(f"What is X{attempt}?", "Why Y?"))
        return attempt

    async def materialize(self, job_id: uuid.UUID) -> list[uuid.UUID]:
        self._step("materialize")
        return list(self.tasks)

    async def research(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                       task_id: uuid.UUID) -> str:
        self._step(f"research:{self.tasks.index(task_id)}")
        return "completed"

    async def synthesize(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                         task_id: uuid.UUID) -> None:
        self._step(f"synthesize:{self.tasks.index(task_id)}")

    async def current_version(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        self._step("current_version")
        return self.version

    async def write(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> int:
        self._step("write")
        self.version += 1
        return self.version

    async def critique(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> tuple[Decision, int]:
        self._step("critique")
        return self.decision, self.score


def driver_deps(db: FakeDB, agents: FakeAgents) -> DriverDeps:
    return DriverDeps(agents, store(db))  # type: ignore[arg-type]


FULL = ["plan", "materialize", "research:0", "research:1", "synthesize:0", "synthesize:1",
        "current_version", "write", "critique"]


async def test_without_approval_the_driver_stops_after_planning(db: FakeDB) -> None:
    agents = FakeAgents(db)
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    assert result.stage == "awaiting_approval" and agents.calls == ["plan"]
    again = await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    assert again.stage == "awaiting_approval" and again.approval_id == result.approval_id
    assert len(db.approvals) == 1


async def test_after_a_human_approval_resume_runs_every_step_in_order(db: FakeDB) -> None:
    agents = FakeAgents(db)
    await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    await store(db).decide(OWNER, JOB, approve=True, decided_by=OWNER)
    agents.calls.clear()
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    assert agents.calls == FULL
    assert (result.stage, result.tasks, result.version, result.score) == ("approved", 2, 1, 90)
    assert result.as_summary()["stage"] == "approved"


async def test_auto_approve_is_an_auditable_approval_through_the_same_checks(
        db: FakeDB) -> None:
    agents = FakeAgents(db)
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert result.stage == "approved" and agents.calls == FULL
    (row,) = db.approvals
    assert (row["status"], row["decided_by"], row["feedback"]) == (
        ApprovalStatus.APPROVED, OWNER, AUTO_APPROVE_FEEDBACK)
    assert events(db, APPROVAL_DECIDED)[0]["payload"]["auto"] is True


async def test_a_rejected_plan_stops_the_driver(db: FakeDB) -> None:
    agents = FakeAgents(db)
    await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    await store(db).decide(OWNER, JOB, approve=False, decided_by=OWNER)
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    assert result.stage == "plan_rejected" and "materialize" not in agents.calls


async def test_a_new_plan_attempt_needs_a_new_approval(db: FakeDB) -> None:
    agents = FakeAgents(db, attempts=[1, 2])
    await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    agents.calls.clear()
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents))
    assert result.stage == "awaiting_approval" and result.plan_attempt == 2
    assert agents.calls == ["plan"]
    assert [a["status"] for a in db.approvals] == [ApprovalStatus.APPROVED,
                                                   ApprovalStatus.PENDING]


async def test_an_existing_report_is_not_rewritten(db: FakeDB) -> None:
    agents = FakeAgents(db, version=3)
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert "write" not in agents.calls and result.version == 3


@pytest.mark.parametrize(("decision", "stage"), [
    (Decision.APPROVE, "approved"), (Decision.UNRESOLVED, "unresolved"),
    (Decision.REVISE, "revision_requested"),
    (Decision.RETRY_VERIFICATION, "verification_pending"),
])
async def test_the_driver_stops_at_the_critics_decision_without_a_revision_loop(
        db: FakeDB, decision: Decision, stage: str) -> None:
    agents = FakeAgents(db, decision=decision)
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert result.stage == stage and agents.calls.count("write") == 1
    assert agents.calls.count("critique") == 1


async def test_a_held_lease_is_reported_with_its_expiry(db: FakeDB) -> None:
    agents = FakeAgents(db, fail={"synthesize:1": ExecutionBusyError(1_800_000_000.0)})
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert (result.stage, result.code, result.lease_expires_at) == (
        "lease_held", "lease_held", 1_800_000_000.0)
    assert agents.calls[-1] == "synthesize:1"


@pytest.mark.parametrize(("error", "code"), [
    (AgentError("stale_synthesis"), "stale_synthesis"),
    (LLMUnavailableError("connection refused: secret-host"), "llm_unavailable"),
    (TaskNotRunnableError("evidence_cited"), "evidence_cited"),
])
async def test_failures_are_reported_as_codes_only(db: FakeDB, error: BaseException,
                                                   code: str) -> None:
    agents = FakeAgents(db, fail={"research:0": error})
    result = await run_job(OWNER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert result.stage == "failed" and result.code is not None
    assert result.code.startswith(code.split("_")[0]) and "secret" not in json.dumps(
        result.as_summary())


async def test_the_wrong_owner_gets_nothing(db: FakeDB) -> None:
    agents = FakeAgents(db, fail={"plan": AgentError("job_not_found")})
    result = await run_job(OTHER, JOB, deps=driver_deps(db, agents), auto_approve=True)
    assert (result.stage, result.code) == ("failed", "job_not_found") and db.approvals == []


# ---------------------------------------------------------------- CLI (dispatch only)


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, argparse.Namespace]]:
    calls: list[tuple[str, argparse.Namespace]] = []

    def recorder(name: str) -> Any:
        async def command(args: argparse.Namespace) -> int:
            calls.append((name, args))
            assert isinstance(asyncio.get_running_loop(), asyncio.SelectorEventLoop)
            return 0
        return command

    monkeypatch.setattr(cli, "COMMANDS", {name: recorder(name) for name in cli.COMMANDS})
    return calls


@pytest.mark.parametrize(("argv", "command", "checks"), [
    (["run-job", "--user", "a@b.dev", "--topic", "Solar"], "run-job",
     {"topic": "Solar", "auto_approve": False, "description": None}),
    (["run-job", "--user", "a@b.dev", "--topic", "Solar", "--auto-approve"], "run-job",
     {"auto_approve": True}),
    (["resume-job", "--user", "a@b.dev", str(JOB)], "resume-job", {"job_id": JOB}),
    (["decide-plan", "--user", "a@b.dev", str(JOB), "--approve"], "decide-plan",
     {"approve": True, "reject": False, "feedback": None}),
    (["decide-plan", "--user", "a@b.dev", str(JOB), "--reject", "--feedback", "No"],
     "decide-plan", {"reject": True, "feedback": "No"}),
])
def test_new_commands_dispatch(recorded: list, argv: list[str], command: str,
                               checks: dict[str, Any]) -> None:
    assert cli.main(argv) == 0
    ((name, args),) = recorded
    assert name == command
    assert {k: getattr(args, k) for k in checks} == checks


@pytest.mark.parametrize("argv", [
    ["decide-plan", "--user", "a@b.dev", str(JOB)],                     # no verdict
    ["decide-plan", "--user", "a@b.dev", str(JOB), "--approve", "--reject"],
    ["run-job", "--user", "a@b.dev"],                                   # no topic
    ["resume-job", "--user", "a@b.dev", "not-a-uuid"],
])
def test_new_commands_usage_errors(recorded: list, argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2 and recorded == []
