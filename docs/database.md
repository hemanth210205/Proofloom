# Database design

PostgreSQL 17 is the source of truth for all application data. LangGraph checkpoints live in the
same database, in tables the checkpointer owns, outside Alembic's control.

## Conventions
- UUID primary keys (`gen_random_uuid()` server default). `created_at` everywhere, and
  `updated_at` on mutable tables (timezone-aware).
- Status and type columns are `VARCHAR` with `CHECK` constraints generated from Python `StrEnum`s
  (`database/models/enums.py`), not native PG enums. They're easier to extend, and downgrades leave
  nothing behind.
- A deterministic constraint naming convention (`database/base.py`) makes migrations reproducible.
- Deletes: removing a job cascades to everything it owns (tasks, evidence, reports, events, runs,
  approvals). Users, projects and sources are `RESTRICT`, so history can't be wiped by accident.
- Ownership: `research_jobs.owner_id` is denormalized from the project, so every per-job request can
  run a cheap, indexed ownership check.

## Tables
| Table | Purpose | Key constraints / indexes |
|---|---|---|
| `users` | Accounts (Argon2id hashes) | unique `email` (stored lower-cased) |
| `research_projects` | Groups jobs per user | `owner_id` idx |
| `research_jobs` | One research run, one LangGraph thread | unique `thread_id`; `(owner_id, created_at DESC)`; `status` idx |
| `research_tasks` | One research question per iteration | unique `(job_id, question_key, iteration)`, which blocks duplicate task execution |
| `sources` | Fetched documents, deduplicated globally | unique `url_hash` (sha256 of normalized URL); `domain`, `content_hash` idx |
| `evidence` | Verbatim passages with provenance | unique `(job_id, source_id, passage_hash)`; `relevance_score ∈ [0,1]` |
| `reports` | One per job | unique `job_id` |
| `report_revisions` | Immutable versions plus critic review | unique `(report_id, version)`; `critic_score ∈ [0,100]` |
| `research_claims` | Claims extracted per revision | `report_id`, `revision_id` idx |
| `claim_evidence` | Claim ↔ evidence links | PK `(claim_id, evidence_id)`; relationship `supports / partially_supports / contradicts` |
| `agent_runs` | Execution traces (timing, model, retries, errors) | `(job_id, started_at)` |
| `approvals` | Human-in-the-loop decisions | **partial unique index: one `pending` approval per job** |
| `audit_logs` | Security-relevant actions (append-only) | `actor_user_id`, `(target_type, target_id)`, `created_at` |
| `research_events` | Durable workflow event log for SSE | identity `seq` (unique); `(job_id, seq)`; unique `(job_id, idempotency_key)` |

### Why `research_events` exists
The spec requires browsers to be able to reconnect and replay missed events (§12). That needs a
durable, strictly ordered log:
- `agent_runs` has one row per agent execution. Workflow events are finer-grained, and some (approval required,
  job failed) belong to no agent run.
- The LangGraph checkpoint holds the latest state, not the history of what happened.
- `audit_logs` is for security auditing and shouldn't fill up with telemetry.

`seq` is the SSE `id`, so a client sends `Last-Event-ID` and gets everything after it. The
`idempotency_key` stops a node that re-executes (on resume after `interrupt()`, or on retry) from
writing duplicate events.

Known limitation: identity values are assigned at insert time, not commit time. With concurrent
writers on the same job, a reader could briefly see `seq` gaps. The workflow writes one job's events
sequentially, so this doesn't occur today. Revisit if per-job parallelism is enabled.

## LangGraph checkpoint tables
`checkpoints`, `checkpoint_blobs`, `checkpoint_writes` and `checkpoint_migrations` are created by
`AsyncPostgresSaver.setup()` (Phase 6). `migrations/env.py` excludes them, and any other table not in
our models, from autogenerate. Tests prove `alembic check` and a full downgrade leave them alone.
