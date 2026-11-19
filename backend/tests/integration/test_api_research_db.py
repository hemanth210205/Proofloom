"""The product API (jobs, plan approval, reports, SSE) against the real ``_test`` database.

The REAL agents run behind the API (``LiveAgents`` via an injected agents factory) with the
scripted LLM, search provider and fetcher of the driver tests: no Ollama, no network. The
full workflow — create → plan → approval → research → synthesis → write → critique → report
— goes through HTTP only."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from proofloom.agents.driver import LiveAgents
from proofloom.api.sse import SseSettings
from proofloom.core.config import Settings
from proofloom.database.session import Database
from proofloom.llm.service import LLMService
from proofloom.main import create_app
from proofloom.research.pipeline import TaskAcquisition
from proofloom.research.sql_store import SqlAcquisitionStore
from tests.integration.test_driver_db import (
    SchemaProvider,
    scripted_fetcher,
    search_service,
    settings,
)
from tests.integration.test_researcher_db import fetch

pytestmark = pytest.mark.integration

PASSWORD = "correct horse battery"
TOPIC = "Solar panels in 2026"


class Harness:
    def __init__(self, db: Database) -> None:
        self.db = db
        self.provider = SchemaProvider()
        self.settings = settings()
        self.block: asyncio.Event | None = None      # set → runs wait (cancel / race tests)

    def factory(self) -> Any:
        @asynccontextmanager
        async def agents() -> AsyncIterator[Any]:
            if self.block is not None:
                await self.block.wait()
            llm = LLMService(self.provider, self.settings.llm)
            acquisition = TaskAcquisition(
                SqlAcquisitionStore(self.db.session_factory), search_service(),
                scripted_fetcher(), fetch=self.settings.fetch,
                evidence=self.settings.evidence, limits=self.settings.limits,
                deadline_seconds=30.0)
            yield LiveAgents(session_factory=self.db.session_factory,
                             settings=self.settings, llm=llm, acquisition=acquisition)
        return agents


@pytest.fixture
async def api(clean_db: str) -> AsyncIterator[tuple[httpx.AsyncClient, Any, Harness]]:
    db = Database(Settings(_env_file=None).db, url=clean_db)
    harness = Harness(db)
    app = create_app(Settings(_env_file=None), database=db, agents_factory=harness.factory())
    app.state.sse_settings = SseSettings(poll_seconds=0.02, heartbeat_seconds=0.1,
                                         late_window_seconds=0.1)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test",
                                 timeout=30) as client:
        yield client, app, harness
    runner = getattr(app.state, "runner", None)
    if runner is not None:
        await runner.shutdown()
    await db.dispose()


async def user(client: httpx.AsyncClient, name: str) -> dict[str, str]:
    email = f"{name}-{uuid.uuid4().hex[:6]}@example.com"
    r = await client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    assert r.status_code == 201, r.text
    r = await client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


async def settle(app: Any, job_id: str) -> None:
    await app.state.runner.wait(uuid.UUID(job_id))


async def create(client: httpx.AsyncClient, h: dict[str, str], **body: Any) -> dict[str, Any]:
    r = await client.post("/api/v1/jobs", json={"topic": TOPIC, **body}, headers=h)
    assert r.status_code == 201, r.text
    return r.json()


def parse_sse(text: str) -> list[dict[str, Any]]:
    out = []
    for block in text.split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if line.startswith(":") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            fields[k] = v.strip()
        if fields:
            out.append(fields)
    return out


async def run_to_report(client: httpx.AsyncClient, app: Any,
                        h: dict[str, str]) -> dict[str, Any]:
    job = await create(client, h)
    await settle(app, job["id"])
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/approve", json={}, headers=h)
    assert r.status_code == 200, r.text
    await settle(app, job["id"])
    return job


# ====================================================================== the full workflow


async def test_the_full_workflow_through_the_api(api: Any) -> None:
    client, app, harness = api
    h = await user(client, "ada")
    job = await create(client, h, description="Efficiency and module types.")
    assert job["status"] == "planning" and job["running"] is True
    await settle(app, job["id"])
    status = (await client.get(f"/api/v1/jobs/{job['id']}/status", headers=h)).json()
    assert status["status"] == "awaiting_approval" and status["approval"]["status"] == "pending"
    assert status["report_id"] is None and status["report_approval"] is None
    plan = (await client.get(f"/api/v1/jobs/{job['id']}/plan", headers=h)).json()
    assert len(plan["questions"]) == 2 and plan["questions"][0]["key"] == "RQ-001"
    assert harness.provider.count("WriterSectionsDraft") == 0       # nothing beyond the plan

    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/approve",
                          json={"feedback": "Looks good"}, headers=h)
    assert r.status_code == 200 and r.json()["approval"]["status"] == "approved"
    await settle(app, job["id"])
    status = (await client.get(f"/api/v1/jobs/{job['id']}/status", headers=h)).json()
    assert status["status"] == "completed" and status["running"] is False
    assert status["tasks"]["completed"] == 2 and status["report_version"] == 1
    tasks = (await client.get(f"/api/v1/jobs/{job['id']}/tasks", headers=h)).json()
    assert {t["question_key"] for t in tasks} == {"RQ-001", "RQ-002"}
    assert all(t["sources"] for t in tasks)

    report = (await client.get(f"/api/v1/jobs/{job['id']}/report", headers=h)).json()
    rid = report["id"]
    review = (await client.get(f"/api/v1/reports/{rid}/review", headers=h)).json()
    assert review["reviewed"] is True and review["decision"] in (
        "approve", "revise", "unresolved")
    approval = (await client.get(f"/api/v1/reports/{rid}/approval", headers=h)).json()
    assert approval["approved"] is (review["decision"] == "approve")
    assert report["approval"] == approval
    rev = report["current_revision"]
    assert rev["version"] == 1 and rev["sections"] and rev["claims"]
    refs = {r for s in rev["sections"] for p in s["paragraphs"] for x in p for r in x["refs"]}
    citations = (await client.get(f"/api/v1/reports/{rid}/citations", headers=h)).json()
    assert {c["ref"] for c in citations} == refs | {
        r for p in rev["summary"] for x in p for r in x["refs"]}
    assert all(c["integrity"] == "ok" and c["passage"] and c["url"] for c in citations)
    history = (await client.get(f"/api/v1/reports/{rid}/revisions", headers=h)).json()
    assert [x["version"] for x in history] == [1]
    listed = (await client.get("/api/v1/reports", headers=h)).json()
    assert listed["total"] == 1 and listed["items"][0]["id"] == rid

    # the complete, ordered event history over SSE (the job is terminal → the stream ends)
    r = await client.get(f"/api/v1/jobs/{job['id']}/events", headers=h)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    messages = parse_sse(r.text)
    events = [m for m in messages if "id" in m]
    ids = [int(m["id"]) for m in events]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    types = [m["event"] for m in events]
    for expected in ("job.created", "job.started", "agent.started", "agent.finished",
                     "approval.requested", "approval.decided", "task.started",
                     "source.fetched", "evidence.selected", "job.completed"):
        assert expected in types, expected
    assert types.index("approval.requested") < types.index("approval.decided") \
        < types.index("job.completed")
    assert messages[-1]["event"] == "stream.end"
    data = json.loads(events[0]["data"])
    assert set(data) == {"id", "job_id", "type", "agent", "created_at", "payload"}

    # replay after a reconnect: strictly after Last-Event-ID, nothing missed or repeated
    middle = ids[len(ids) // 2]
    r = await client.get(f"/api/v1/jobs/{job['id']}/events",
                         headers={**h, "Last-Event-ID": str(middle)})
    replay = [int(m["id"]) for m in parse_sse(r.text) if "id" in m]
    assert replay == [i for i in ids if i > middle]
    r = await client.get(f"/api/v1/jobs/{job['id']}/events?last_event_id={ids[-1]}", headers=h)
    assert [m for m in parse_sse(r.text) if "id" in m] == []


async def test_authoritative_approval_state_ignores_the_stale_stored_status(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "stale")
    job = await run_to_report(client, app, h)
    rid = (await client.get(f"/api/v1/jobs/{job['id']}/report", headers=h)).json()["id"]
    db = app.state.db
    async with db.session_factory() as s, s.begin():
        await s.execute(__import__("sqlalchemy").text(
            "UPDATE reports SET status = 'approved', approved_version = 1 WHERE id = :r"),
            {"r": rid})
    # the stored columns now CLAIM approval; the binding decides (the review may disagree)
    state = (await client.get(f"/api/v1/reports/{rid}/approval", headers=h)).json()
    review = (await client.get(f"/api/v1/reports/{rid}/review", headers=h)).json()
    assert state["approved"] is (review["decision"] == "approve")
    async with db.session_factory() as s, s.begin():                # change a planned input
        await s.execute(__import__("sqlalchemy").text(
            "UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
            "'{synthesis,gaps}', '[\"A new gap.\"]') WHERE job_id = :j AND question_key = "
            "'RQ-002'"), {"j": job["id"]})
    state = (await client.get(f"/api/v1/reports/{rid}/approval", headers=h)).json()
    assert state["approved"] is False and state["reason"] in ("synthesis_changed",
                                                              "not_approved")
    status = (await client.get(f"/api/v1/jobs/{job['id']}/status", headers=h)).json()
    assert status["report_approval"]["approved"] is False


# ====================================================================== ownership


async def test_another_user_cannot_see_or_act_on_a_job(api: Any) -> None:
    client, app, _ = api
    owner, other = await user(client, "own"), await user(client, "oth")
    job = await run_to_report(client, app, owner)
    rid = (await client.get(f"/api/v1/jobs/{job['id']}/report", headers=owner)).json()["id"]
    jid = job["id"]
    for method, path in [("GET", f"/jobs/{jid}"), ("GET", f"/jobs/{jid}/status"),
                         ("GET", f"/jobs/{jid}/plan"), ("GET", f"/jobs/{jid}/tasks"),
                         ("GET", f"/jobs/{jid}/approval"), ("GET", f"/jobs/{jid}/events"),
                         ("GET", f"/jobs/{jid}/report"), ("POST", f"/jobs/{jid}/resume"),
                         ("POST", f"/jobs/{jid}/cancel"),
                         ("POST", f"/jobs/{jid}/plan/approve"),
                         ("GET", f"/reports/{rid}"), ("GET", f"/reports/{rid}/approval"),
                         ("GET", f"/reports/{rid}/revisions"),
                         ("GET", f"/reports/{rid}/revisions/1"),
                         ("GET", f"/reports/{rid}/citations"),
                         ("GET", f"/reports/{rid}/review")]:
        r = await client.request(method, f"/api/v1{path}", headers=other,
                                 json={} if method == "POST" else None)
        assert r.status_code == 404, (path, r.status_code, r.text)
        assert r.json()["error"]["code"] == "not_found"
    assert (await client.get("/api/v1/jobs", headers=other)).json()["total"] == 0
    assert (await client.get("/api/v1/reports", headers=other)).json()["total"] == 0
    r = await client.get(f"/api/v1/jobs/{jid}")
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


# ====================================================================== approval and state


async def test_reject_fails_the_job_and_it_cannot_be_resumed(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "rej")
    job = await create(client, h)
    await settle(app, job["id"])
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/reject",
                          json={"feedback": "Too broad"}, headers=h)
    assert r.status_code == 200 and r.json()["approval"]["status"] == "rejected"
    assert r.json()["job"]["status"] == "failed"
    assert r.json()["job"]["error"]["code"] == "plan_rejected"
    r = await client.post(f"/api/v1/jobs/{job['id']}/resume", headers=h)
    assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "plan_rejected"
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/approve", json={}, headers=h)
    assert r.status_code == 409


async def test_repeated_and_concurrent_approvals_start_one_run(api: Any) -> None:
    client, app, harness = api
    h = await user(client, "twice")
    job = await create(client, h)
    await settle(app, job["id"])
    url = f"/api/v1/jobs/{job['id']}/plan/approve"
    a, b = await asyncio.gather(client.post(url, json={}, headers=h),
                                client.post(url, json={}, headers=h))
    assert {a.status_code, b.status_code} == {200}
    await settle(app, job["id"])
    again = await client.post(url, json={}, headers=h)
    assert again.status_code == 200                                 # idempotent
    await settle(app, job["id"])
    assert harness.provider.count("WriterSectionsDraft") == 1       # one write
    async with app.state.db.session_factory() as s:
        rows = (await s.execute(__import__("sqlalchemy").text(
            "SELECT event_type FROM research_events WHERE job_id = :j"),
            {"j": job["id"]})).scalars().all()
    assert rows.count("approval.decided") == 1


async def test_approving_before_a_plan_or_twice_differently_is_refused(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "early")
    job = await create(client, h, start=False)
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/approve", json={}, headers=h)
    assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "plan_missing"
    r = await client.get(f"/api/v1/jobs/{job['id']}/plan", headers=h)
    assert r.status_code == 404 and r.json()["error"]["details"]["reason"] == "plan_not_ready"
    await client.post(f"/api/v1/jobs/{job['id']}/resume", headers=h)
    await settle(app, job["id"])
    assert (await client.post(f"/api/v1/jobs/{job['id']}/plan/approve", json={},
                              headers=h)).status_code == 200
    await settle(app, job["id"])
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/reject", json={}, headers=h)
    assert r.status_code == 409
    assert r.json()["error"]["details"]["reason"] == "approval_already_decided"
    r = await client.post(f"/api/v1/jobs/{job['id']}/resume", headers=h)
    assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "job_completed"


async def test_cancel_supersedes_the_pending_approval_and_blocks_everything(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "cancel")
    job = await create(client, h)
    await settle(app, job["id"])
    r = await client.post(f"/api/v1/jobs/{job['id']}/cancel", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert (await client.post(f"/api/v1/jobs/{job['id']}/cancel",
                              headers=h)).status_code == 200    # idempotent
    approval = (await client.get(f"/api/v1/jobs/{job['id']}/approval", headers=h)).json()
    assert approval["status"] == "superseded"
    r = await client.post(f"/api/v1/jobs/{job['id']}/plan/approve", json={}, headers=h)
    assert r.status_code == 409
    r = await client.post(f"/api/v1/jobs/{job['id']}/resume", headers=h)
    assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "job_cancelled"
    r = await client.get(f"/api/v1/jobs/{job['id']}/events", headers=h)
    messages = parse_sse(r.text)
    assert "job.cancelled" in [m.get("event") for m in messages]
    assert messages[-1]["event"] == "stream.end"
    assert json.loads(messages[-1]["data"]) == {"status": "cancelled"}


async def test_an_active_run_blocks_cancel_and_a_concurrent_resume(api: Any) -> None:
    client, app, harness = api
    h = await user(client, "busy")
    job = await create(client, h, start=False)
    harness.block = asyncio.Event()                                  # the run waits
    url = f"/api/v1/jobs/{job['id']}/resume"
    a, b = await asyncio.gather(client.post(url, headers=h), client.post(url, headers=h))
    assert sorted([a.status_code, b.status_code]) == [202, 409]
    busy = a if a.status_code == 409 else b
    assert busy.json()["error"]["details"]["reason"] == "job_running"
    r = await client.post(f"/api/v1/jobs/{job['id']}/cancel", headers=h)
    assert r.status_code == 409 and r.json()["error"]["details"]["reason"] == "job_running"
    harness.block.set()
    await settle(app, job["id"])
    status = (await client.get(f"/api/v1/jobs/{job['id']}/status", headers=h)).json()
    assert status["status"] == "awaiting_approval" and status["running"] is False


# ====================================================================== contracts


async def test_idempotent_creation_pagination_and_error_envelopes(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "page")
    key = {"Idempotency-Key": "create-1"}
    first = await client.post("/api/v1/jobs", json={"topic": TOPIC, "start": False},
                              headers={**h, **key})
    second = await client.post("/api/v1/jobs", json={"topic": TOPIC, "start": False},
                               headers={**h, **key})
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"]
    for _ in range(2):
        await create(client, h, start=False)
    page1 = (await client.get("/api/v1/jobs?limit=2&offset=0", headers=h)).json()
    page2 = (await client.get("/api/v1/jobs?limit=2&offset=2", headers=h)).json()
    assert (page1["total"], len(page1["items"]), len(page2["items"])) == (3, 2, 1)
    assert not {j["id"] for j in page1["items"]} & {j["id"] for j in page2["items"]}
    queued = (await client.get("/api/v1/jobs?status=queued", headers=h)).json()
    assert queued["total"] == 3

    r = await client.post("/api/v1/jobs", json={"topic": "x", "extra": 1}, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    r = await client.get(f"/api/v1/jobs/{uuid.uuid4()}", headers={**h, "X-Request-ID": "rq-1"})
    assert r.status_code == 404 and r.headers["x-request-id"] == "rq-1"
    assert set(r.json()["error"]) == {"code", "message", "details"}
    r = await client.get(f"/api/v1/jobs/{first.json()['id']}/events",
                         headers={**h, "Last-Event-ID": "abc"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_last_event_id"
    r = await client.post("/api/v1/jobs", json={"topic": TOPIC},
                          headers={**h, "Idempotency-Key": "bad key!"})
    assert r.status_code == 400
    r = await client.get("/api/v1/jobs?limit=0", headers=h)
    assert r.status_code == 422


async def test_responses_never_leak_internals(api: Any) -> None:
    client, app, _ = api
    h = await user(client, "leak")
    job = await run_to_report(client, app, h)
    rid = (await client.get(f"/api/v1/jobs/{job['id']}/report", headers=h)).json()["id"]
    bodies = [(await client.get(p, headers=h)).text for p in (
        f"/api/v1/jobs/{job['id']}", f"/api/v1/jobs/{job['id']}/status",
        f"/api/v1/reports/{rid}", f"/api/v1/reports/{rid}/review")]
    for text in bodies:
        assert "lease_token" not in text and "binding" not in text and "evaluated" not in text
        assert "idempotency_key" not in text and "password" not in text
    rows = await fetch_events(app, job["id"])
    blob = json.dumps(rows)                     # prompt VERSIONS are fine; prompt TEXT is not
    for marker in ("You are", "<evidence", "<finding", "<question", "Traceback"):
        assert marker not in blob


async def fetch_events(app: Any, job_id: str) -> list[Any]:
    async with app.state.db.session_factory() as s:
        return list((await s.execute(__import__("sqlalchemy").text(
            "SELECT payload FROM research_events WHERE job_id = :j"),
            {"j": job_id})).scalars().all())


def test_fetch_helper_is_importable() -> None:
    assert callable(fetch)
