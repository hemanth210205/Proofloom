# Proof-Loom frontend API contract (Phase 5)

This document describes the API exactly as implemented in `backend/proofloom/api/v1/`
(`auth.py`, `jobs.py`, `reports.py`) and `backend/proofloom/api/sse.py`. The interactive
OpenAPI description is served by the backend at `/api/docs` (`/api/openapi.json`).

## Basics

| Item | Value |
|---|---|
| Base URL | `http://127.0.0.1:8000/api/v1` in development (`python -m proofloom`) |
| Format | JSON (UTF-8); the event stream is `text/event-stream` |
| Authentication | `Authorization: Bearer <access_token>` on every route except register, login and health |
| Request id | Send `X-Request-ID` (`[A-Za-z0-9._-]{1,64}`) or receive a generated one; every response echoes `X-Request-ID` |
| CORS | Origins from `PL_CORS_ORIGINS`; allowed headers: `Authorization`, `Content-Type`, `Idempotency-Key`, `Last-Event-ID`, `X-Request-ID` |

### Errors

Every error has the same envelope:

```json
{"error": {"code": "not_found", "message": "Job not found", "details": null}}
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `bad_request`, `invalid_last_event_id` | malformed header values |
| 401 | `unauthorized` | missing, expired or invalid token |
| 404 | `not_found` | missing resource **or another user's resource** (never 403, so ids cannot be probed) |
| 409 | `invalid_job_state`, `conflict` | a workflow step the current state does not allow; `details.reason` says why |
| 422 | `validation_error` | request body / query validation (`details` lists `loc`, `msg`, `type`; submitted values are never echoed) |
| 500 | `internal_error` | unexpected; no trace or message is exposed |

`details.reason` values used by the research routes: `plan_not_ready`, `approval_not_requested`,
`plan_missing`, `invalid_plan`, `approval_missing`, `approval_already_decided`,
`stale_approval`, `job_running`, `job_cancelled`, `job_completed`, `approval_pending`,
`plan_rejected`, `invalid_idempotency_key`.

### Pagination

List routes take `limit` (1–100, default 20) and `offset` (≥ 0, default 0) and return:

```json
{"items": [ ... ], "total": 42, "limit": 20, "offset": 0}
```

## Authentication

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/auth/register` | `{"email", "password" (8–128), "display_name"?}` | 201 user |
| POST | `/auth/login` | `{"email", "password"}` | 200 `{"access_token", "token_type": "bearer", "expires_at"}` |
| GET | `/auth/me` | — | 200 `{"id", "email", "display_name", "is_active", "created_at", "last_login_at"}` |

Tokens are stateless JWTs with an expiry; there is **no logout endpoint** (no server-side
revocation exists). A frontend logs out by discarding the token.

## Research jobs

### Job states

| `status` | Meaning | Frontend action |
|---|---|---|
| `queued` | created, not started (`start: false`) | `POST /resume` to start |
| `planning` | a run is producing the plan | wait (events) |
| `awaiting_approval` | the plan is ready; a plan approval is pending | show the plan; approve or reject |
| `running` | research → synthesis → write → critique in progress | wait (events) |
| `completed` | the Critic decided (approve, revise or unresolved) | show the report and **its approval state** |
| `failed` | an agent failed (`error.code`), or the plan was rejected (`plan_rejected`) | `POST /resume` to retry, except `plan_rejected` |
| `interrupted` | verification pending a retry, or the server stopped during a run | `POST /resume` |
| `cancelled` | cancelled by the user | read-only |

`completed` describes the **run**, not report quality: a completed job's report can be
approved, need revision, or be unresolved. Use the report's `approval.approved`.

Typical transitions: `queued → planning → awaiting_approval → running → completed`;
`awaiting_approval → failed` (rejected); `running → failed | interrupted`;
`failed | interrupted → running` (resume); `queued | awaiting_approval | failed |
interrupted → cancelled`.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/jobs` | create (and by default start) a job |
| GET | `/jobs` | list the user's jobs (`?status=` filter, paginated, newest first) |
| GET | `/jobs/{job_id}` | details |
| GET | `/jobs/{job_id}/status` | execution status, task progress, approval, report approval |
| GET | `/jobs/{job_id}/tasks` | research questions with their sources |
| POST | `/jobs/{job_id}/resume` | resume or retry (202) |
| POST | `/jobs/{job_id}/cancel` | cancel (only while no run is active) |
| GET | `/jobs/{job_id}/plan` | the research plan |
| GET | `/jobs/{job_id}/approval` | the latest plan approval |
| POST | `/jobs/{job_id}/plan/approve` | approve the pending plan (continues the run) |
| POST | `/jobs/{job_id}/plan/reject` | reject the pending plan (the job fails) |
| GET | `/jobs/{job_id}/report` | the job's report (404 until the first revision exists) |
| GET | `/jobs/{job_id}/events` | live events (SSE) |

**Create** — `POST /jobs`, optional header `Idempotency-Key: <1–100 of [A-Za-z0-9._:-]>`:

```json
{"topic": "Solar panels in 2026", "description": "Efficiency and module types.", "start": true}
```

`201` (a repeat with the same key: `200` and the SAME job):

```json
{"id": "…", "topic": "Solar panels in 2026", "status": "planning",
 "created_at": "…", "updated_at": "…", "started_at": "…", "completed_at": null,
 "error": null, "report_id": null, "report_version": null,
 "description": "Efficiency and module types.", "plan_attempts": 0, "has_plan": false,
 "running": true}
```

`topic` is normalised (whitespace collapsed; 3–500 characters); unknown fields → 422.
`running` is true while a run of the job is active in this API process.

**Status** — `GET /jobs/{id}/status`:

```json
{"job_id": "…", "status": "awaiting_approval", "running": false, "error": null,
 "plan_attempts": 1,
 "approval": {"id": "…", "status": "pending", "plan_attempt": 1, "created_at": "…",
              "decided_at": null},
 "tasks": {"pending": 0, "running": 0, "completed": 0, "failed": 0, "skipped": 0},
 "report_id": null, "report_version": null, "report_approval": null,
 "last_event_id": 17}
```

**Tasks** — `GET /jobs/{id}/tasks`: `[{"id", "question_key": "RQ-001", "question",
"iteration", "status", "sources": [{"url", "status", "reason", "search_rank",
"evidence_count"}]}]`.

**Resume** returns `202` with the job. `409` reasons: `job_running`, `approval_pending`,
`plan_rejected`, `job_completed` (there is no revision loop), `job_cancelled`.

**Cancel** returns the job (`status: "cancelled"`), idempotently. `409 job_running` while a
run is active (the agents cannot be interrupted safely mid-step), `409 job_completed` for a
completed job. Cancelling supersedes a pending plan approval, so it can no longer be approved.

## Plan approval

1. After creation the job plans and stops: `status = awaiting_approval`, events
   `agent.finished` (agent `planner`) and `approval.requested`.
2. `GET /jobs/{id}/plan`:

   ```json
   {"job_id": "…", "attempt": 1, "prompt_version": "planner.v1",
    "questions": [{"key": "RQ-001", "question": "…", "queries": ["…"]}]}
   ```

3. `POST /jobs/{id}/plan/approve` or `/plan/reject` with `{"feedback": "optional, ≤ 2000"}`:

   ```json
   {"approval": {"id": "…", "status": "approved", "plan_attempt": 1, "created_at": "…",
                 "decided_at": "…"},
    "job": { …JobDetail…, "status": "running", "running": true }}
   ```

The decision goes through the backend's existing approval store: it locks the job, approves
only the plan that is CURRENT (a changed plan → `409 stale_approval`), and a repeated
identical decision is idempotent (`200`); the opposite decision afterwards is
`409 approval_already_decided`. Approving starts the remaining workflow once (concurrent
approvals start one run). Before a plan exists: `409 plan_missing`. The frontend never sends
plans, questions or any agent output.

## Reports

| Method | Path | Purpose |
|---|---|---|
| GET | `/reports` | the user's reports (paginated, most recently updated first) |
| GET | `/reports/{report_id}` | report + current revision + approval |
| GET | `/reports/{report_id}/approval` | authoritative approval state |
| GET | `/reports/{report_id}/revisions` | revision history |
| GET | `/reports/{report_id}/revisions/{version}` | one revision |
| GET | `/reports/{report_id}/citations` | citations of the current revision |
| GET | `/reports/{report_id}/revisions/{version}/citations` | citations of one revision |
| GET | `/reports/{report_id}/review` | Critic review of the current revision |
| GET | `/reports/{report_id}/revisions/{version}/review` | Critic review of one revision |

All report routes are read-only. No route changes report content or approval: approval is
granted only by the Critic.

### Approval state (authoritative)

```json
{"approved": false, "reason": "synthesis_changed", "current_version": 1,
 "approved_version": 1}
```

`approved` is the ONLY field that may be shown as "approved". It comes from `approval_state`:
one consistent read-only snapshot that checks that the approved revision is still bound to the
exact plan, scope, every planned task, the cited syntheses and the cited evidence. The stored
report status is never used. `approved_version` is informational: a non-null value does NOT
mean approved. `reason` (when not approved): `not_approved`, `report_missing`,
`binding_missing`, `scope_changed`, `plan_changed`, `planned_changed`, `synthesis_changed`,
`binding_unavailable`, `revision_binding_mismatch`, `stale_review`, `evidence_changed`.
Re-fetch it after relevant events (`report.approval_withdrawn`, `agent.finished` of the
critic, `job.completed`).

### Report and revision

`GET /reports/{id}`:

```json
{"id": "…", "job_id": "…", "title": "Solar 2026", "topic": "Solar panels in 2026",
 "current_version": 1, "created_at": "…", "updated_at": "…",
 "approval": {"approved": true, "reason": null, "current_version": 1, "approved_version": 1},
 "revisions": 1,
 "current_revision": {
   "report_id": "…", "version": 1, "created_at": "…", "title": "Solar 2026",
   "summary": [[{"text": "Efficiency and tandems improved.", "refs": ["T1-E1", "T2-E1"]}]],
   "sections": [{"heading": "<planned question 1>",
                 "paragraphs": [[{"text": "Efficiency rose to 21 percent.", "refs": ["T1-E1"]}]]}],
   "limitations": ["Conflicting evidence: …"],
   "open_questions": ["…"],
   "markdown": "# Solar 2026\n…",
   "claims": [{"id": "…", "section": "section:1", "text": "Efficiency rose to 21 percent.",
               "verification_status": "supported", "confidence": 1.0,
               "evidence_ids": ["…"]}],
   "critic_score": 100}}
```

Revision structure: `summary` and each section are lists of paragraphs, each a list of
sentences with inline citation `refs`. Section headings are the planned questions in plan
order. `claims` are the persisted, verified sentences (`verification_status`: `supported`,
`partially_supported`, `conflicting`, `unsupported`, `unverified`). Revisions are immutable;
`GET /reports/{id}/revisions` returns `[{"version", "created_at", "critic_score",
"decision", "final", "issue_counts": {"major": 1, "minor": 2}}]`.

### Citations and sources

`GET /reports/{id}/citations`:

```json
[{"ref": "T1-E1", "evidence_id": "…", "task_id": "…", "source_id": "…",
  "url": "https://…", "title": "…", "domain": "example.org",
  "publication_date": null, "retrieved_at": "2026-…", "provenance": "same_text",
  "passage": "Commercial solar panel modules reached 21 percent efficiency in 2026…",
  "passage_hash": "…", "integrity": "ok"}]
```

Each `ref` matches the `refs` of sentences. Source metadata comes from the revision's
immutable citation snapshot (taken when the revision was written). `passage` is the cited
evidence, loaded only from the report's own job, and returned only if its stored hash still
matches the snapshot (`integrity`: `ok`, `mismatch` or `missing`; otherwise `passage` is
null). `provenance`: `same_text`, `source_changed`, `unknown`.

### Critic review

`GET /reports/{id}/review`:

```json
{"version": 1, "reviewed": true, "decision": "revise", "reason": "major_issue",
 "final": true, "critic_attempt": 1, "score": 90,
 "metrics": {"claims": 4, "answered": 2, "planned": 2, "support": 1.0, "coverage": 1.0,
             "criticals": 0, "majors": 1, "minors": 0, "base": 100.0, "penalty": 10,
             "score": 90},
 "issues": [{"id": "…", "code": "undisclosed_conflict", "severity": "major",
             "target": "conflict:…", "first_seen_version": 1, "infrastructure": false}],
 "conflict_coverage": {"pairs_compared": 1, "conflicts_detected": 1, "…": 0},
 "coverage_status": "complete",
 "feedback": [{"code": "undisclosed_conflict", "severity": "major", "target": "conflict:…",
               "action": "disclose_in_limitations",
               "sides": [{"ref": "T1-E1", "domain": "…", "value": "1,240", "unit": null,
                          "period": ["y2026"], "state": "stated", "…": "…"}]}],
 "verdicts": {"<claim id>": "supported"}}
```

`reviewed: false` (and nothing else) before the Critic ran. `decision`: `approve`, `revise`,
`unresolved`, `retry_verification`. Conflict issues: `one_sided_conflict`,
`undisclosed_conflict` (major), `acknowledged_conflict` (minor); `coverage_status`
`partial` means some figures could not be compared — a clean review is not proof that the
sources agree.

## Live events (SSE)

```
GET /api/v1/jobs/{job_id}/events
Authorization: Bearer <token>
Last-Event-ID: 41            (optional; or ?last_event_id=41)
```

Browsers' native `EventSource` cannot send an `Authorization` header: use a fetch-based SSE
client (e.g. `@microsoft/fetch-event-source`) that sends the header and `Last-Event-ID`.

Message format (one per persisted event, in id order):

```
id: 42
event: agent.started
data: {"id":42,"job_id":"…","type":"agent.started","agent":"writer","created_at":"…","payload":{"agent":"writer","attempt":1}}

```

Control lines: `: connected` (sent immediately), `: keepalive` (heartbeat about every 15 s when
idle), and `event: stream.end` with `data: {"status":"completed|failed|cancelled|deleted"}`
when the job is terminal and no event arrived for a short window. `stream.end` is a transport
signal, not a research event.

**Reconnection.** On reconnect send the last received `id` as `Last-Event-ID`: the server
replays every event with a larger id, then continues live. Missing → replay from the start;
not a non-negative integer → `400 invalid_last_event_id`. Within one connection each event is
delivered once; an event whose transaction committed a few seconds after a later one can
arrive out of id order (still exactly once). Across reconnects delivery is at-least-once:
**de-duplicate by `id`** and order by `id` for display. The stream holds no database
transaction between polls (about 1 s) and never blocks agent work. Another user's job → 404.

### Event types (as emitted today)

| Type | `agent` | Payload | Meaning |
|---|---|---|---|
| `job.created` | `api` | `{status}` | the job was created |
| `job.started` | `api` | `{run, mode}` | a run started (`create`, `resume`, `approved`) |
| `job.completed` | `api` | `{run, stage, version, score}` | the Critic decided (`stage`: `approved`, `revision_requested`, `unresolved`) |
| `job.failed` | `api` | `{run, stage, code?}` | an agent refused or failed, or the plan was rejected |
| `job.interrupted` | `api` | `{run, stage, code?}` | verification pending a retry, or a shutdown |
| `job.cancelled` | `api` | `{previous_status, approvals_superseded}` | cancelled |
| `agent.started` | planner / synthesizer / writer / critic | `{agent, attempt}` | an agent execution began |
| `agent.finished` | same | `{attempt, …summary counts/codes}` | an agent execution succeeded; for `writer` this is "report revision created" (`version`), for `critic` "review completed" (`decision`, `score`) |
| `agent.failed` | same | `{attempt, error: {code, …}}` | an agent execution failed |
| `agent.lease_taken` | same | `{attempt}` | an expired execution was taken over |
| `approval.requested` | `driver` | `{approval_id, plan_attempt}` | the plan is ready and needs approval |
| `approval.decided` | `driver` | `{approval_id, plan_attempt, status, auto}` | approved or rejected |
| `approval.superseded` | `driver` | `{approval_id, plan_attempt}` | a pending approval no longer applies |
| `task.started` | `acquisition` | `{task_id, iteration, execution}` | research of one question began |
| `search.completed` | `acquisition` | `{execution, provider, hits, rejected, queries, failed_queries, query_sha}` | search results received |
| `source.fetched` / `source.cached` / `source.duplicate` / `source.rejected` / `source.failed` | `acquisition` | `{execution, rank, host, reason}` | one source's outcome |
| `evidence.selected` | `acquisition` | `{execution, selected, inserted, shared_passages}` | evidence stored |
| `task.completed` / `task.failed` | `acquisition` | `{execution, status, reason, partial, counts, evidence_inserted}` | research of one question ended |
| `report.approval_withdrawn` | `critic` | `{report_id, version, critic_attempt, reason}` | a stored approval stopped being valid |

There are no separate `plan.ready`, `report.created` or `critic.completed` events: use
`approval.requested`, `agent.finished` (agent `writer`) and `agent.finished` (agent
`critic`). Payloads carry ids, counts, codes and versions only — never passage text, prompts
or model output.

## Frontend constraints

- Always scope UI state by job id; never infer ownership — the server answers 404.
- Show "approved" only when `approval.approved` is true; re-fetch it after critic and
  `report.approval_withdrawn` events. Never use `approved_version` or a job's `completed`
  status as approval.
- Send an `Idempotency-Key` with job creation so a retried request cannot create a duplicate.
- Disable approve/reject unless the latest approval is `pending`; handle `409` by re-fetching
  the status (another tab may have decided).
- A report change requires a new revision; there is **no revision loop and no endpoint to
  create a revision** in this phase. A revised report appears only when a new Writer run is
  triggered by a future workflow.
- Runs execute inside the API process: a server restart interrupts an active run; the job then
  shows `interrupted` (or still `running`/`planning` if the process was killed) and can be
  resumed with `POST /resume`.
