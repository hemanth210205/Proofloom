"""Seeding helpers for the Phase 4 integration tests (plain SQL through psycopg, committed).

Builds the Stage 5 ownership chain: user → project → job → task → sources → task_sources
(fetched) → evidence, so the composite FKs hold exactly as in production. The fixtures ``pg``
and ``database`` live in tests/integration/conftest.py.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any

import psycopg


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class World:
    user: uuid.UUID
    job: uuid.UUID
    task: uuid.UUID
    sources: dict[str, uuid.UUID] = field(default_factory=dict)        # url_hash -> id
    evidence: dict[str, uuid.UUID] = field(default_factory=dict)       # name -> id
    passages: dict[str, str] = field(default_factory=dict)             # name -> passage


async def seed_job(conn: psycopg.AsyncConnection[Any], tag: str = "w") -> World:
    uid = (await (await conn.execute(
        "INSERT INTO users (email, password_hash) VALUES (%s, 'x') RETURNING id",
        (f"{tag}-{uuid.uuid4().hex[:8]}@test.dev",))).fetchone())[0]
    pid = (await (await conn.execute(
        "INSERT INTO research_projects (owner_id, name) VALUES (%s, 'p') RETURNING id",
        (uid,))).fetchone())[0]
    jid = (await (await conn.execute(
        "INSERT INTO research_jobs (project_id, owner_id, thread_id, topic) "
        "VALUES (%s, %s, %s, 't') RETURNING id", (pid, uid, f"t-{uuid.uuid4()}"))).fetchone())[0]
    tid = (await (await conn.execute(
        "INSERT INTO research_tasks (job_id, question_key, question) "
        "VALUES (%s, 'RQ-001', 'q') RETURNING id", (jid,))).fetchone())[0]
    await conn.commit()
    return World(uid, jid, tid)


async def add_source(conn: psycopg.AsyncConnection[Any], world: World, url_hash: str, *,
                     content_hash: str | None, title: str = "Title") -> uuid.UUID:
    sid = (await (await conn.execute(
        "INSERT INTO sources (url, normalized_url, url_hash, domain, retrieved_at, title, "
        "content_hash, content_text) VALUES (%s, %s, %s, 'x.example', now(), %s, %s, 'body') "
        "ON CONFLICT (url_hash) DO UPDATE SET title = EXCLUDED.title RETURNING id",
        (f"https://x.example/{url_hash[:8]}", f"https://x.example/{url_hash[:8]}", url_hash,
         title, content_hash))).fetchone())[0]
    await conn.execute(
        "INSERT INTO task_sources (job_id, task_id, source_id, url, url_hash, status) "
        "VALUES (%s, %s, %s, %s, %s, 'fetched') ON CONFLICT DO NOTHING",
        (world.job, world.task, sid, f"https://x.example/{url_hash[:8]}", url_hash))
    await conn.commit()
    world.sources[url_hash] = sid
    return sid


async def add_evidence(conn: psycopg.AsyncConnection[Any], world: World, name: str,
                       source_id: uuid.UUID, *, metadata: dict[str, Any] | None = None,
                       passage: str | None = None) -> uuid.UUID:
    passage = passage or f"Passage {name} about solar panels."
    eid = (await (await conn.execute(
        "INSERT INTO evidence (job_id, task_id, source_id, passage, passage_hash, "
        "relevance_score, extraction_metadata) VALUES (%s, %s, %s, %s, %s, 0.5, %s) "
        "RETURNING id",
        (world.job, world.task, source_id, passage, sha(passage),
         json.dumps(metadata or {})))).fetchone())[0]
    await conn.commit()
    world.evidence[name] = eid
    world.passages[name] = passage
    return eid


def hexes(n: int, *, seed: str = "") -> list[str]:
    return sorted(sha(f"{seed}{i}") for i in range(n))


async def bind_world(conn: psycopg.AsyncConnection[Any], world: World) -> dict[str, Any]:
    """Give the seeded job the inputs a revision is BOUND to (agents.binding): a valid
    two-question plan, the seeded task as the finished latest task of RQ-001 and a second
    finished task for RQ-002, each with a current (no-evidence) synthesis."""
    from proofloom.agents.planner import PlanLimits, build_plan, draft_schema
    from proofloom.agents.prompts.synthesizer import PROMPT_VERSION
    from proofloom.agents.synthesizer import Synthesis
    questions = ("How efficient are solar panels?", "How much do solar panels cost?")
    limits = PlanLimits(2, 5, 300, 2, 400)
    raw = json.dumps({"questions": [{"question": q, "queries": []} for q in questions]})
    plan = build_plan(draft_schema(limits).model_validate_json(raw), attempt=1,
                      limits=limits)[0].to_json()
    synthesis = Synthesis(prompt_version=PROMPT_VERSION, for_execution=1, attempt=1, refs={},
                          no_evidence=True, evidence_available=0, evidence_packed=0).to_json()
    summary = json.dumps({"execution": 1, "state": "finished", "synthesis": synthesis})
    await conn.execute("UPDATE research_jobs SET plan = %s WHERE id = %s",
                       (json.dumps(plan), world.job))
    await conn.execute("UPDATE research_tasks SET question = %s, status = 'completed', "
                       "result_summary = %s WHERE id = %s",
                       (plan["questions"][0]["question"], summary, world.task))
    await conn.execute("INSERT INTO research_tasks (job_id, question_key, question, status, "
                       "result_summary) VALUES (%s, 'RQ-002', %s, 'completed', %s)",
                       (world.job, plan["questions"][1]["question"], summary))
    await conn.commit()
    return plan
