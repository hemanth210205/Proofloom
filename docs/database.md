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
| `research_tasks` | One research question per iteration | unique `(job_id, question_key, iteration)`, which blocks duplicate task execution; unique `(id, job_id)` (target of ownership FKs) |
| `sources` | Fetched documents, deduplicated globally; extracted text cache | unique `url_hash` (sha256 of normalized URL); `domain`, `content_hash` idx; `content_text` ≤ 500 000 chars (CHECK) |
| `task_sources` | Every candidate URL a task considered, and its outcome (`candidate / fetched / cached / duplicate / rejected / failed` + reason) | unique `(task_id, url_hash)`; unique `(task_id, job_id, source_id)`; FK `(task_id, job_id) → research_tasks`; `fetched`/`cached` require a source |
| `evidence` | Verbatim passages with provenance; **immutable** (trigger) | unique `(job_id, source_id, passage_hash)`; unique `(id, job_id)`; FK `(task_id, job_id, source_id) → task_sources`; `relevance_score ∈ [0,1]`; raw `ranking_score` |
| `reports` | One per job | unique `job_id`; unique `(id, job_id)`; `approved_version` FK `(id, approved_version) → report_revisions (report_id, version)` + CHECK `≤ current_version` |
| `report_revisions` | Immutable versions plus critic review | unique `(report_id, version)`; unique `(id, report_id)`; `critic_score ∈ [0,100]`; content trigger |
| `research_claims` | Claims extracted per revision | `job_id` (NOT NULL); unique `(id, job_id)`; FK `(report_id, job_id) → reports`; FK `(revision_id, report_id) → report_revisions` |
| `claim_evidence` | Claim ↔ evidence links | PK `(claim_id, evidence_id)`; `job_id`; FK `(claim_id, job_id) → research_claims` CASCADE; FK `(evidence_id, job_id) → evidence` **NO ACTION, DEFERRABLE INITIALLY DEFERRED**; relationship `supports / partially_supports / contradicts` |
| `agent_runs` | Execution traces (timing, model, retries, errors) and execution leases | `(job_id, started_at)`; unique `(job_id, execution_key)`; CHECK lease token/expiry both set or both NULL |
| `approvals` | Human-in-the-loop decisions | **partial unique index: one `pending` approval per job** |
| `audit_logs` | Security-relevant actions (append-only) | `actor_user_id`, `(target_type, target_id)`, `created_at` |
| `research_events` | Durable workflow event log for SSE | identity `seq` (unique); `(job_id, seq)`; unique `(job_id, idempotency_key)` |

## Source ownership (migration 0002)
`sources` is **global**: the same URL fetched by two users or two jobs is stored once (`url_hash`).
A source is attached to a job **only** through `task_sources`, and the database enforces the chain:
```
research_tasks (UNIQUE id, job_id)
    ▲ FK (task_id, job_id)                    CASCADE
task_sources (UNIQUE task_id, job_id, source_id) ── source_id ──► sources (RESTRICT)
    ▲ FK (task_id, job_id, source_id)         CASCADE
evidence (source_id NOT NULL) ── source_id ──► sources (RESTRICT)
```
- A `task_sources` row's task must belong to its `job_id`.
- An `evidence` row must match a `task_sources` row on **task, job and source**. So it can only quote a source linked to *its own task* of *its own job*. Quoting a source linked to a sibling task, to another job, or to nothing is rejected by the database.
- Deleting a job or task cascades to its links and evidence. Sources are never cascaded: deleting a source that's still linked or quoted is refused.
- The API (Phase 3, Stage 6) never lists `sources` directly, only through a job's `task_sources`/`evidence`.
- **Residual rule, enforced in code:** a foreign key can't check that the referenced `task_sources.status` is `fetched`/`cached`. The pipeline writes evidence only after its link is `fetched`/`cached`, and a test covers this.
- `duplicate` rows may have no `source_id`. A second URL that resolves to an already-linked source can't take a second `(task, job, source)` row.

## Report integrity and agent leases (migration 0003)
Ownership extends from evidence to reports. Every claim and citation carries `job_id`, and composite FKs enforce it:

| Child | Columns | Parent | ON DELETE |
|---|---|---|---|
| `research_claims` | `(report_id, job_id)` | `reports (id, job_id)` | CASCADE |
| `research_claims` | `(revision_id, report_id)` | `report_revisions (id, report_id)` | CASCADE |
| `claim_evidence` | `(claim_id, job_id)` | `research_claims (id, job_id)` | CASCADE |
| `claim_evidence` | `(evidence_id, job_id)` | `evidence (id, job_id)` | NO ACTION, deferred to commit |
| `reports` | `(id, approved_version)` | `report_revisions (report_id, version)`, the existing 0001 unique | NO ACTION |

What these constraints guarantee:
- **Ownership:** a claim can only cite evidence of its own job, its report is of its job, and its revision is of its report.
- **Cited evidence can't be deleted.** The old CASCADE FK `claim_evidence → evidence` is replaced. A Stage 5 in-place re-execution of a task whose evidence is cited is refused in code (`TaskNotRunnableError("evidence_cited")`); re-research is a new task iteration. Deleting a whole job still cascades: this FK is checked at **commit** (`DEFERRABLE INITIALLY DEFERRED`). PostgreSQL runs each nested cascade as its own statement, so an immediate check would fire after the job → evidence cascade but before job → reports → claims → claim_evidence, and no job with a report could ever be deleted. A direct delete of cited evidence still fails, at commit.
- **Immutability:** these are triggers, so `alembic check` can't see them.
  - `evidence_immutable` rejects any UPDATE of an evidence row's content, linkage or score columns.
  - `report_revisions_content_immutable` rejects any UPDATE of `id`, `report_id`, `version`, `content` or `markdown`. The critic fields stay writable.
  - Both raise SQLSTATE `23001` (`restrict_violation`).
- **Agent leases:** `agent_runs` gets `execution_key = "{scope}:a{attempt}"` (unique per job), `lease_token` and `lease_expires_at`. Expiry is always compared with `clock_timestamp()`. `execution_key` is nullable only for rows written before 0003.

**Backfill:** the upgrade locks the five tables, backfills both `job_id` columns from their parents, and validates the result. Any inconsistency (a claim without a report or revision, a revision belonging to another report, a citation without a claim or evidence, a cross-job citation) aborts the whole migration with a count. Nothing is guessed or deleted.

### Source lock order (rule for all code)
Any transaction that locks or writes several `sources` rows must do it in ascending `url_hash` order. For lower-case hex, `COLLATE "C"` gives the same order as Python `str` comparison.
- **Stage 5** (`finish_execution`) upserts one row per statement, sequentially, sorted by `url_hash`. Multi-row `INSERT … ON CONFLICT` for sources is prohibited, because PostgreSQL documents no row-lock order for it; a static test enforces this.
- **The Writer** locks in this order: `research_jobs FOR NO KEY UPDATE`, then the guarded lease UPDATE, then cited evidence `ORDER BY id FOR KEY SHARE`, then their sources `ORDER BY url_hash COLLATE "C" FOR SHARE`. It does this at **REPEATABLE READ**, retrying the whole transaction on `40001`/`40P01` (3 attempts).
- **Parent-row locks use `FOR NO KEY UPDATE`**, which doesn't conflict with the `FOR KEY SHARE` locks that FK checks take on the same rows.

## Ranking scores
- `evidence.ranking_score` holds the **raw** ranking score (BM25 in Phase 3; `ranking_method` names the version, e.g. `bm25-v1`). Raw BM25 depends on the corpus it was computed over, so it's **comparable only within one task's ranking**, never across tasks or jobs.
- `evidence.relevance_score ∈ [0,1]` is `ranking_score ÷ best ranking_score in the task`, a within-task rank. **It is not a probability** and doesn't mean "x % relevant".
- `task_sources.relevance_raw` is the best raw chunk score of that source within the task.
- Selection is top-k by raw score, keeping only chunks that match at least one query term (raw > 0). The optional `PL_EVIDENCE__MIN_RELATIVE_SCORE` cut-off is **disabled and unvalidated** until it has been evaluated against a small labelled dataset.

## Stage 3 outputs → columns (written in Stage 5)
Stage 3 is pure code, and every output already has a column, so there's no migration. Chunks themselves aren't stored. They're recomputed deterministically from `content_text`, the block layout in `fetch_metadata.block_layout` (Stage 5; the text alone lacks heading kinds and levels, which chunking needs) and the `chunker` string.

| Stage 3 output | Column |
|---|---|
| `ExtractedDocument.text` / `content_hash` / `title` / `published` | `sources.content_text` / `content_hash` / `title` / `publication_date` |
| `ExtractedDocument.diagnostics` (extractor version, decoding, sizes, truncation) | `sources.fetch_metadata.extraction` |
| `QualityAssessment.as_metadata()` (`version`, `source_type`, `signals`; no score) | `sources.source_quality_metadata`; `source_type` also to `sources.source_type` |
| `TaskSourceOutcome.status` / `reason` / `relevance_raw` / `evidence_count` | `task_sources.status` / `reason` / `relevance_raw` / `evidence_count` |
| `EvidenceCandidate.passage` / `passage_hash` | `evidence.passage` / `passage_hash` |
| `ranking_score` (raw BM25) / `relevance_score` (raw ÷ best) / `ranking_method` (`bm25-v1`) | `evidence.ranking_score` / `relevance_score` / `ranking_method` |
| `extraction_metadata` (`chunk_index`, `chunk_id`, `char_start`, `char_end`, `heading_path`, `chunker`, `matched_terms`, `extractor`, and `repeat_count` + `repeat_spans` when present) | `evidence.extraction_metadata` |

**Requirements for Stage 5** (recorded here so they're not lost):
1. **Linking evidence to its task source.** A candidate names its source by `source_position`, the index in the task's source list. Stage 5 must map that to the `task_sources` row it has just written as `fetched`/`cached`. The composite FKs then reject any cross-task or cross-job mix-up.
2. **Duplicate sources.** A duplicate source is written as `task_sources.status = duplicate`, `reason = "duplicate_content"`. `duplicate_of` is in-process and log-only.
3. **The same passage chosen by two tasks of one job.** `UNIQUE(job_id, source_id, passage_hash)` is a real integration constraint. Stage 3 removes duplicate passages *within one task* only, so two tasks of the same job can select the same passage from the same source. Stage 5 must handle that **explicitly**, through reuse/upsert, skipping an already-persisted equivalent, or another deliberate, tested policy. The constraint must **not** be weakened or dropped.
4. **Repeat metadata is kept unchanged.** `repeat_count` and `repeat_spans` are copied into `extraction_metadata` as they are. They're plain ints and lists, so they're JSON-serialisable, and a test asserts `json.dumps` on the metadata. Their offsets, like `char_start`/`char_end`, refer to the **original stored `sources.content_text`**: `content_text[s:e] == passage` for every span.

### How Stage 5 meets them (`proofloom/research/`, `database/repositories/`)
- **Requirement 1:** `source_position` maps to the candidate at that position, whose `task_sources` row is set to `fetched`/`cached` in the *same* transaction that inserts the evidence. Before inserting, the store checks that every evidence row's link is `fetched`/`cached` with a source (the residual rule, `EvidenceLinkError`), and the whole finish rolls back otherwise.
- **Requirement 2:** content duplicates become `status = duplicate`, `reason = "duplicate_content"`, still linked to their own source, with `evidence_count = 0`.
- **Requirement 3 (policy):** evidence is inserted with `ON CONFLICT (job_id, source_id, passage_hash) DO NOTHING`. A passage already stored for another task of the same job is **skipped for the later task**. That task's `evidence_count` counts only rows it actually inserted, and the skipped passage hashes go into `research_tasks.result_summary.shared_passage_hashes` (capped at 50). The constraint is unchanged.
- **Requirement 4:** `extraction_metadata` is copied as is, plus `source_content_hash`.
- **Block layout:** `sources.fetch_metadata.block_layout = {"v": 1, "blocks": [[kind, level, start, end], ...]}` with kind codes `h`/`p`/`l`/`t`. A stored source is reused (`cached`) only if it's fresher than `PL_FETCH__CACHE_TTL_HOURS`, has text, and its layout matches the text exactly (contiguous blocks joined by a blank line, and `content_hash` equal to sha256 of the text). Otherwise it's refetched.
- **Offsets after a refetch:** the global source row holds the *latest* fetch. Every evidence row records `extraction_metadata.source_content_hash`; its offsets are verifiable against `sources.content_text` only while that equals `sources.content_hash`. Passages are copies, so nothing is lost.
- **Source identity:** `sources.url_hash` is the hash of the *requested* URL (the search hit). The final URL after redirects is in `fetch_metadata.final_url`, and `domain` is the final host.
- **Search-rejected hits:** stored as `status = rejected` with the search layer's reason and `url_hash = sha256("raw:" + url)`, a namespace no real hash can collide with. Unprintable URLs and `duplicate` rejections aren't stored. `search_rank` is NULL for them.
- **Executions:** `research_tasks.result_summary` carries `execution` (n), `state` and `searched`. Event idempotency keys are `{task_id}:x{n}:{slot}`; see `docs/development.md`, "Acquisition pipeline".

## Stored page text: limits, retention, copyright
- **What:** `sources.content_text` holds the *extracted plain text* of the latest fetch. No HTML, scripts, images or other media are stored. `fetch_metadata` records the final URL, HTTP status, content type, size and extractor version.
- **Limits:** at most `PL_FETCH__MAX_TEXT_CHARS` characters (default 100 000). The database rejects anything over 500 000 characters. PostgreSQL compresses large text automatically.
- **Why it's kept:** a provenance cache, so evidence offsets can be checked against the exact text the passage came from, and resumed or re-run tasks don't depend on the live page. A stored source fresher than `PL_FETCH__CACHE_TTL_HOURS` (default 7 days) is reused rather than refetched.
- **Retention:** text is kept until purged. Purging sets `content_text` to NULL and **doesn't** lose evidence, because each passage is stored as its own verbatim copy (only offset re-verification is lost). The development CLI purges with `python -m proofloom.cli purge-source-text --older-than-days N --dry-run` (count only) or `--yes` (really purge). It sets `content_text` to NULL and removes `fetch_metadata.block_layout` for sources retrieved more than N days ago; purged sources are no longer cache-eligible and get refetched when needed. Deleting a job deletes its evidence and links, but not the shared source text.
- **Copyright:** this is a local, personal research tool. Page text is stored to quote and cite it in the user's own report, not to republish it. It's never served through a global or public endpoint, only as the short evidence passages of the user's own jobs, each with its source URL. robots.txt is honoured by default (`PL_FETCH__RESPECT_ROBOTS`). Users are responsible for respecting the terms of the sites they research, and shouldn't share stored text beyond fair quotation.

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
