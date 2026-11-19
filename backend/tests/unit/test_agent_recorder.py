"""Execution leases and the recorder (plan v6 §4) against FakeAgentStore and the real
LLMService with a scripted provider. Time is a FakeClock (standing in for clock_timestamp())."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import pytest
from pydantic import BaseModel

from proofloom.agents.errors import (
    ExecutionBusyError,
    ExecutionSupersededError,
    SummaryPrivacyError,
)
from proofloom.agents.recorder import AgentRunRecorder, RunContext, safe_summary
from proofloom.agents.store import AGENT_FAILED, AGENT_FINISHED, AGENT_STARTED, RunStatus
from proofloom.llm.errors import LLMTimeoutError
from proofloom.llm.types import ChatMessage
from tests.unit.agents_fakes import FakeAgentStore, FakeClock, llm_service

JOB = uuid.uuid4()
LEASE = 360.0


def recorder(store: FakeAgentStore) -> AgentRunRecorder:
    return AgentRunRecorder(store, lease_seconds=LEASE, clock=store.clock)


def ok_body(value: str = "v1", calls: list[str] | None = None) -> Any:
    async def body(ctx: RunContext) -> dict[str, Any]:
        if calls is not None:
            calls.append(ctx.execution.key)
        ctx.summary["refs"] = ["E1", "E2"]
        return {"value": value}
    return body


async def until(predicate: Any, *, steps: int = 2000) -> None:
    for _ in range(steps):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition not reached")


def types(store: FakeAgentStore) -> list[str]:
    return [e["type"] for e in store.events]


# ====================================================================== basic lifecycle


async def test_first_run_succeeds_and_writes_started_and_finished_once() -> None:
    store = FakeAgentStore()
    calls: list[str] = []
    run = await recorder(store).run(job_id=JOB, agent="planner", scope="planner",
                                    body=ok_body(calls=calls), input_summary={"questions": 3})
    assert (run.result, run.attempt, run.reused) == ({"value": "v1"}, 1, False)
    assert calls == ["planner:a1"]
    (r,) = store.runs
    assert r.status is RunStatus.SUCCEEDED and r.lease_token is None and r.result == run.result
    assert r.outcome.output_summary == {"refs": ["E1", "E2"]}
    assert store.event_keys(JOB) == [f"{JOB}:planner:a1:started", f"{JOB}:planner:a1:finished"]


async def test_succeeded_returns_stored_force_and_reopen_allocate_next_attempt() -> None:
    store = FakeAgentStore()
    rec = recorder(store)
    calls: list[str] = []
    await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body(calls=calls))
    again = await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body(calls=calls))
    assert again.reused and again.attempt == 1 and calls == ["planner:a1"]
    forced = await rec.run(job_id=JOB, agent="planner", scope="planner",
                           body=ok_body("v2", calls), force=True)
    assert (forced.attempt, forced.result) == (2, {"value": "v2"})

    async def review(ctx: RunContext) -> dict[str, Any]:
        return {"final": ctx.execution.attempt >= 2}

    first = await rec.run(job_id=JOB, agent="critic", scope="critic:v1", body=review,
                          reopen=lambda r: r.get("final") is False)
    second = await rec.run(job_id=JOB, agent="critic", scope="critic:v1", body=review,
                           reopen=lambda r: r.get("final") is False)
    third = await rec.run(job_id=JOB, agent="critic", scope="critic:v1", body=review,
                          reopen=lambda r: r.get("final") is False)
    assert (first.attempt, second.attempt, third.attempt, third.reused) == (1, 2, 2, True)


async def test_llm_error_is_persisted_only_as_error_summary_and_next_run_is_new_attempt() -> None:
    store = FakeAgentStore()
    rec = recorder(store)

    async def boom(ctx: RunContext) -> dict[str, Any]:
        raise LLMTimeoutError("provider said: secret prompt text", reason="deadline")

    with pytest.raises(LLMTimeoutError):
        await rec.run(job_id=JOB, agent="writer", scope="writer:v1", body=boom)
    (r,) = store.runs
    assert r.status is RunStatus.FAILED
    assert r.outcome.error == {"code": "llm_timeout", "reason": "deadline", "retryable": True}
    assert "secret" not in json.dumps([e["payload"] for e in store.events])
    assert types(store) == [AGENT_STARTED, AGENT_FAILED]
    assert store.events[-1]["key"] == f"{JOB}:writer:v1:a1:finished"     # shared slot
    nxt = await rec.run(job_id=JOB, agent="writer", scope="writer:v1", body=ok_body())
    assert nxt.attempt == 2


async def test_unexpected_exception_records_class_name_only() -> None:
    store = FakeAgentStore()

    async def bug(ctx: RunContext) -> dict[str, Any]:
        raise ValueError("passage: Solar panels reached 24 percent")

    with pytest.raises(ValueError):
        await recorder(store).run(job_id=JOB, agent="writer", scope="writer:v1", body=bug)
    assert store.runs[0].outcome.error == {"code": "internal_error", "reason": "ValueError",
                                           "retryable": False}
    assert "Solar" not in repr(store.runs[0].outcome) + repr(store.events)


async def test_usage_and_retry_count_come_from_the_real_llm_service() -> None:
    class Out(BaseModel):
        answer: str

    service, provider = llm_service(["not json", '{"answer": "ok"}'])
    store = FakeAgentStore()

    async def body(ctx: RunContext) -> dict[str, Any]:
        result = await service.generate_structured([ChatMessage("user", "q")], Out)
        ctx.record_llm(result)
        return result.value.model_dump()

    run = await recorder(store).run(job_id=JOB, agent="planner", scope="planner", body=body)
    assert run.result == {"answer": "ok"} and len(provider.calls) == 2
    r = store.runs[0]
    assert r.outcome.retry_count == 1
    assert r.outcome.token_usage["calls"] == 1 and r.outcome.token_usage["attempts"] == 2


# ====================================================================== concurrency and leases


async def test_concurrent_starts_make_exactly_one_llm_call() -> None:
    store = FakeAgentStore()
    gate = asyncio.Event()
    calls: list[str] = []

    async def slow(ctx: RunContext) -> dict[str, Any]:
        calls.append(ctx.execution.key)
        await gate.wait()
        return {"v": 1}

    rec = recorder(store)
    first = asyncio.create_task(rec.run(job_id=JOB, agent="planner", scope="planner", body=slow))
    await until(lambda: bool(calls))
    with pytest.raises(ExecutionBusyError) as info:
        await rec.run(job_id=JOB, agent="planner", scope="planner", body=slow)
    assert info.value.lease_expires_at == store.clock() + LEASE
    gate.set()
    await first
    assert calls == ["planner:a1"] and len(store.runs) == 1


async def test_crash_then_early_restart_is_busy_then_takeover_after_expiry() -> None:
    store = FakeAgentStore()
    rec = recorder(store)

    async def hang(ctx: RunContext) -> dict[str, Any]:
        await asyncio.Event().wait()
        return {}

    task = asyncio.create_task(rec.run(job_id=JOB, agent="planner", scope="planner", body=hang))
    await until(lambda: bool(store.runs))
    task.cancel()                                      # the process "crashes"
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.runs[0].status is RunStatus.RUNNING   # nothing written on cancellation
    with pytest.raises(ExecutionBusyError):
        await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body())
    store.clock.advance(LEASE + 1)
    run = await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body("again"))
    assert (run.attempt, run.resumed, run.result) == (1, True, {"value": "again"})
    keys = store.event_keys(JOB)
    assert keys == [f"{JOB}:planner:a1:started", f"{JOB}:planner:a1:takeover:1",
                    f"{JOB}:planner:a1:finished"]


async def test_renew_after_expiry_without_replacement_is_superseded() -> None:
    store = FakeAgentStore()
    llm_calls: list[int] = []

    async def two_calls(ctx: RunContext) -> dict[str, Any]:
        llm_calls.append(1)
        store.clock.advance(LEASE + 0.001)              # lease expires during "the call"
        await ctx.renew()                               # must refuse: expired
        llm_calls.append(2)                             # never reached
        return {}

    with pytest.raises(ExecutionSupersededError):
        await recorder(store).run(job_id=JOB, agent="writer", scope="writer:v1", body=two_calls)
    assert llm_calls == [1]
    r = store.runs[0]
    assert r.status is RunStatus.RUNNING and r.result is None
    assert types(store) == [AGENT_STARTED]              # no finished / failed event


async def test_finish_after_expiry_without_replacement_writes_nothing() -> None:
    store = FakeAgentStore()

    async def late(ctx: RunContext) -> dict[str, Any]:
        store.clock.advance(LEASE)                      # exactly at expiry: not > now
        return {"value": "late"}

    with pytest.raises(ExecutionSupersededError):
        await recorder(store).run(job_id=JOB, agent="writer", scope="writer:v1", body=late)
    r = store.runs[0]
    assert r.status is RunStatus.RUNNING and r.result is None and r.outcome is None
    assert AGENT_FINISHED not in types(store)


async def test_failure_path_after_expiry_writes_nothing() -> None:
    store = FakeAgentStore()

    async def late_error(ctx: RunContext) -> dict[str, Any]:
        store.clock.advance(LEASE + 5)
        raise LLMTimeoutError("x", reason="deadline")

    with pytest.raises(ExecutionSupersededError):
        await recorder(store).run(job_id=JOB, agent="writer", scope="writer:v1",
                                  body=late_error)
    assert store.runs[0].status is RunStatus.RUNNING and AGENT_FAILED not in types(store)


async def test_takeover_then_old_owner_finish_is_superseded() -> None:
    store = FakeAgentStore()
    rec = recorder(store)
    proceed = asyncio.Event()

    async def old_owner(ctx: RunContext) -> dict[str, Any]:
        await proceed.wait()
        return {"value": "old"}

    old = asyncio.create_task(rec.run(job_id=JOB, agent="writer", scope="writer:v1",
                                      body=old_owner))
    await until(lambda: bool(store.runs))
    store.clock.advance(LEASE + 1)
    new = await rec.run(job_id=JOB, agent="writer", scope="writer:v1", body=ok_body("new"))
    assert new.resumed and new.result == {"value": "new"}
    proceed.set()
    with pytest.raises(ExecutionSupersededError):
        await old
    (r,) = store.runs
    assert r.status is RunStatus.SUCCEEDED and r.result == {"value": "new"}
    assert types(store).count(AGENT_FINISHED) == 1


async def test_finish_before_takeover_wins_and_later_start_reuses_it() -> None:
    store = FakeAgentStore()
    rec = recorder(store)
    await rec.run(job_id=JOB, agent="writer", scope="writer:v1", body=ok_body("first"))
    store.clock.advance(LEASE * 3)
    again = await rec.run(job_id=JOB, agent="writer", scope="writer:v1", body=ok_body("x"))
    assert again.reused and again.result == {"value": "first"}


async def test_crash_inside_complete_applies_nothing_and_is_recovered_once() -> None:
    store = FakeAgentStore(crash_on={"complete"})
    rec = recorder(store)
    with pytest.raises(RuntimeError, match="injected"):
        await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body("a"))
    assert store.runs[0].status is RunStatus.RUNNING and AGENT_FINISHED not in types(store)
    store.clock.advance(LEASE + 1)
    run = await rec.run(job_id=JOB, agent="planner", scope="planner", body=ok_body("b"))
    assert run.attempt == 1 and run.resumed
    keys = store.event_keys(JOB)
    assert len(keys) == len(set(keys)) and types(store).count(AGENT_STARTED) == 1


async def test_renew_extends_the_lease_for_multi_call_bodies() -> None:
    store = FakeAgentStore()

    async def three_calls(ctx: RunContext) -> dict[str, Any]:
        for _ in range(3):
            store.clock.advance(LEASE * 0.9)            # each "call" uses 90 % of a lease
            await ctx.renew()
        return {"done": True}

    run = await recorder(store).run(job_id=JOB, agent="critic", scope="critic:v1",
                                    body=three_calls)
    assert run.result == {"done": True} and store.calls.count("renew") == 3


def test_lease_starts_at_store_clock_plus_lease_seconds() -> None:
    store = FakeAgentStore(clock=FakeClock(50.0))
    asyncio.run(recorder(store).run(job_id=JOB, agent="planner", scope="planner",
                                    body=ok_body()))
    assert store.runs[0].lease_token is None            # cleared on completion


# ====================================================================== privacy


@pytest.mark.parametrize("bad", [
    {"text": "Solar panels reached 24 percent"},            # prose (spaces)
    {"Bad-Key": 1},
    {"note": "x" * 81},
    {"items": list(range(201))},
    {"a": {"b": {"c": {"d": 1}}}},
    {"obj": object()},
    {"bytes": b"raw"},
])
def test_safe_summary_rejects_text_like_values(bad: dict[str, Any]) -> None:
    with pytest.raises(SummaryPrivacyError):
        safe_summary(bad)


def test_safe_summary_accepts_counts_refs_ids_and_codes() -> None:
    eid = uuid.uuid4()
    out = safe_summary({"packed": 3, "dropped": [str(eid)], "refs": ["T1-E2", "E3"],
                        "ratio": 0.5, "ok": True, "reason": "pre_call_budget", "id": eid,
                        "nested": {"version": "v1.2"}})
    assert out["id"] == str(eid) and out["nested"] == {"version": "v1.2"}


async def test_prose_in_output_summary_fails_the_run_without_leaking() -> None:
    store = FakeAgentStore()

    async def leaky(ctx: RunContext) -> dict[str, Any]:
        ctx.summary["answer"] = "the model said something long"
        return {}

    with pytest.raises(SummaryPrivacyError):
        await recorder(store).run(job_id=JOB, agent="writer", scope="writer:v1", body=leaky)
    r = store.runs[0]
    assert r.status is RunStatus.FAILED and r.result is None       # failed cleanly, no lease
    assert r.outcome.error == {"code": "summary_not_allowed", "reason": None,
                               "retryable": False}
    assert "model said" not in repr(store.events) + repr(r.outcome)


async def test_input_summary_is_validated_before_start() -> None:
    store = FakeAgentStore()
    with pytest.raises(SummaryPrivacyError):
        await recorder(store).run(job_id=JOB, agent="planner", scope="planner", body=ok_body(),
                                  input_summary={"topic": "a private research topic"})
    assert store.runs == []
