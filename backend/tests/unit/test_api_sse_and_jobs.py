"""Offline tests of the SSE stream generator (ordering, replay, late commits, heartbeats,
disconnects, terminal close, bounded paging), ``Last-Event-ID`` parsing, request schemas, the
driver-stage → job-status mapping and the runner's duplicate-start guard."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from proofloom.api import sse
from proofloom.api.sse import (
    InvalidLastEventId,
    SseSettings,
    format_event,
    parse_last_event_id,
    stream_events,
)
from proofloom.database.models.enums import JobStatus
from proofloom.schemas.research import JobCreateRequest, PlanDecisionRequest
from proofloom.services import jobs as jobs_mod
from proofloom.services.jobs import InvalidJobState, JobRunner, driver_status

JOB = uuid.UUID(int=7)


def row(seq: int, etype: str = "agent.started") -> Any:
    return SimpleNamespace(seq=seq, job_id=JOB, event_type=etype, agent_name="planner",
                           created_at=datetime(2026, 1, 1, tzinfo=UTC), payload={"n": seq})


class Table:
    """The visible event rows of one job, changed between polls by the test."""

    def __init__(self, status: JobStatus = JobStatus.RUNNING) -> None:
        self.rows: list[Any] = []
        self.status: JobStatus | None = status
        self.polls = 0

    async def poll(self, _sf: Any, _job: uuid.UUID, floor: int, cursor: int,
                   limit: int) -> tuple[list[Any], list[Any], JobStatus | None]:
        self.polls += 1
        ordered = sorted(self.rows, key=lambda r: r.seq)
        late = [r for r in ordered if floor < r.seq <= cursor][:limit]
        new = [r for r in ordered if r.seq > cursor][:limit]
        return late, new, self.status


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


async def collect(table: Table, *, after: int = 0, steps: list[Any] | None = None,
                  settings: SseSettings | None = None, max_polls: int = 50,
                  disconnect_after: int | None = None) -> list[str]:
    clock = Clock()
    steps = list(steps or [])
    out: list[str] = []

    async def sleep(seconds: float) -> None:
        clock.t += seconds
        if steps:
            steps.pop(0)(table)

    async def disconnected() -> bool:
        return (disconnect_after is not None and table.polls >= disconnect_after) \
            or table.polls >= max_polls

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sse, "_poll", table.poll)
        async for chunk in stream_events(None, JOB, after=after,  # type: ignore[arg-type]
                                         disconnected=disconnected,
                                         settings=settings or SseSettings(
                                             poll_seconds=1, heartbeat_seconds=3,
                                             late_window_seconds=2, page_size=3),
                                         clock=clock, sleep=sleep):
            out.append(chunk)
    return out


def ids(chunks: list[str]) -> list[int]:
    return [int(c.split("\n", 1)[0][4:]) for c in chunks if c.startswith("id: ")]


def test_events_are_delivered_in_order_and_the_stream_ends_after_a_terminal_state() -> None:
    table = Table(JobStatus.COMPLETED)
    table.rows = [row(i) for i in (3, 1, 2)]
    chunks = asyncio.run(collect(table))
    assert ids(chunks) == [1, 2, 3]
    assert chunks[0] == ": connected\n\n"
    assert chunks[-1].startswith("event: stream.end") and '"completed"' in chunks[-1]


def test_last_event_id_replays_strictly_after_the_id() -> None:
    table = Table(JobStatus.COMPLETED)
    table.rows = [row(i) for i in range(1, 6)]
    assert ids(asyncio.run(collect(table, after=3))) == [4, 5]


def test_a_late_commit_with_a_lower_id_is_delivered_once_within_the_window() -> None:
    table = Table(JobStatus.RUNNING)
    table.rows = [row(5)]
    steps = [lambda t: t.rows.append(row(4)),                  # committed after id 5
             lambda t: None, lambda t: None,
             lambda t: setattr(t, "status", JobStatus.COMPLETED)]
    chunks = asyncio.run(collect(table, steps=steps))
    assert ids(chunks) == [5, 4]                                # out of order, but delivered
    assert ids(chunks).count(4) == 1                            # and never twice


def test_a_late_commit_outside_the_window_is_not_rescanned_forever() -> None:
    table = Table(JobStatus.RUNNING)
    table.rows = [row(5)]
    steps = [lambda t: None] * 4 + [lambda t: t.rows.append(row(4)),
                                    lambda t: setattr(t, "status", JobStatus.COMPLETED)]
    chunks = asyncio.run(collect(table, steps=steps))
    assert ids(chunks) == [5]                                   # documented at-least-once limit


def test_heartbeats_are_sent_when_idle() -> None:
    table = Table(JobStatus.AWAITING_APPROVAL)
    chunks = asyncio.run(collect(table, max_polls=8))
    assert chunks.count(": keepalive\n\n") >= 2
    assert not any(c.startswith("event: stream.end") for c in chunks)   # not terminal


def test_a_client_disconnect_stops_the_stream() -> None:
    table = Table(JobStatus.RUNNING)
    table.rows = [row(1)]
    chunks = asyncio.run(collect(table, disconnect_after=1))
    assert ids(chunks) == [1] and table.polls == 1


def test_a_backlog_is_paged_without_skipping_or_repeating() -> None:
    table = Table(JobStatus.COMPLETED)
    table.rows = [row(i) for i in range(1, 11)]
    chunks = asyncio.run(collect(table))
    assert ids(chunks) == list(range(1, 11))


def test_a_deleted_job_ends_the_stream() -> None:
    table = Table(JobStatus.RUNNING)
    table.status = None
    assert asyncio.run(collect(table))[-1] == 'event: stream.end\ndata: {"status":"deleted"}\n\n'


def test_event_format() -> None:
    text = format_event(row(9, "job.completed"))
    head, data = text.split("data: ")
    assert head == "id: 9\nevent: job.completed\n"
    assert json.loads(data) == {"id": 9, "job_id": str(JOB), "type": "job.completed",
                                "agent": "planner", "created_at": "2026-01-01T00:00:00+00:00",
                                "payload": {"n": 9}}
    assert text.endswith("\n\n")


@pytest.mark.parametrize(("header", "query", "expected"), [
    (None, None, 0), ("", None, 0), ("12", None, 12), (None, "7", 7), ("3", "9", 3)])
def test_last_event_id_parsing(header: Any, query: Any, expected: int) -> None:
    assert parse_last_event_id(header, query) == expected


@pytest.mark.parametrize("bad", ["-1", "abc", "1.5", "9" * 20, str(2**63)])
def test_invalid_last_event_ids_are_refused(bad: str) -> None:
    with pytest.raises(InvalidLastEventId):
        parse_last_event_id(bad, None)


# ====================================================================== schemas and mapping


def test_job_create_validation() -> None:
    body = JobCreateRequest(topic="  Solar\npanels  ", description="  ")
    assert body.topic == "Solar panels" and body.description is None and body.start is True
    for bad in ({"topic": "ab"}, {"topic": "   x  "}, {"topic": "a" * 501},
                {"topic": "Solar", "plan": {}}, {"topic": "Solar", "status": "approved"}):
        with pytest.raises(ValidationError):
            JobCreateRequest(**bad)
    with pytest.raises(ValidationError):
        PlanDecisionRequest(feedback="x", approved_version=1)    # type: ignore[call-arg]


@pytest.mark.parametrize(("stage", "status"), [
    ("approved", JobStatus.COMPLETED), ("unresolved", JobStatus.COMPLETED),
    ("revision_requested", JobStatus.COMPLETED), ("failed", JobStatus.FAILED),
    ("plan_rejected", JobStatus.FAILED), ("verification_pending", JobStatus.INTERRUPTED),
    ("awaiting_approval", None), ("lease_held", None)])
def test_driver_stage_to_job_status(stage: str, status: JobStatus | None) -> None:
    assert driver_status(stage) is status


async def test_the_runner_starts_one_run_per_job(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = asyncio.Event()
    calls: list[str] = []

    async def begin(self: Any, owner: Any, job: Any, run: str, mode: str) -> None:
        calls.append(mode)

    async def run(self: Any, owner: Any, job: Any, run_id: str) -> None:
        await gate.wait()

    monkeypatch.setattr(JobRunner, "_begin", begin)
    monkeypatch.setattr(JobRunner, "_run", run)
    runner = JobRunner(None, None)  # type: ignore[arg-type]
    assert await runner.start(uuid.uuid4(), JOB, mode="create") is True
    assert runner.active(JOB)
    assert await runner.start(uuid.uuid4(), JOB, mode="approved") is False
    with pytest.raises(InvalidJobState) as err:
        await runner.start(uuid.uuid4(), JOB, mode="resume")
    assert err.value.reason == "job_running" and err.value.status_code == 409
    gate.set()
    await runner.wait(JOB)
    assert not runner.active(JOB) and calls == ["create"]
    await runner.shutdown()


def test_job_event_keys_are_idempotent_per_run() -> None:
    a = jobs_mod._event(JOB, jobs_mod.JOB_STARTED, "r1:started", {})
    b = jobs_mod._event(JOB, jobs_mod.JOB_STARTED, "r1:started", {})
    assert a.idempotency_key == b.idempotency_key and len(a.idempotency_key) <= 200
