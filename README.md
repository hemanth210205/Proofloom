# Proof-Loom

An evidence-grounded, multi-agent research platform that runs on local models. You give it a
research topic; it proposes research questions for you to approve, gathers and cites real web
sources, writes a structured report, and has a critic agent check every claim against its
cited evidence — including conflicts between sources that a single-claim check would miss.

Everything runs locally through [Ollama](https://ollama.com): no paid API is required.

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Running Proof-Loom](#running-proof-loom)
- [Using the app](#using-the-app)
- [Command-line tools](#command-line-tools)
- [Testing](#testing)
- [Configuration](#configuration)
- [API](#api)
- [Further documentation](#further-documentation)
- [Project status and limitations](#project-status-and-limitations)
- [License](#license)
- [Author](#author)

---

## What it does

1. **Plan** — the Planner turns your topic into 2–5 focused research questions with search
   queries. Nothing is searched until **you approve the plan** (or reject it).
2. **Research** — for each question, sources are discovered by search, fetched by an
   SSRF-safe fetcher, cleaned, chunked and ranked (BM25); the best passages become evidence.
3. **Synthesize** — the Synthesizer summarises each question's evidence into findings,
   conflicts and gaps; every figure it states must appear in the passages it cites.
4. **Write** — the Writer produces a report whose every sentence cites evidence through
   system-issued references (the model never invents citation ids or URLs). Sources are
   frozen into an immutable citation snapshot.
5. **Critique** — the Critic verifies each claim against its cited passages, detects numeric
   conflicts between sources (e.g. one source says 1,240, another 980), checks whether the
   report discloses them, scores the report and decides: approve, revise or unresolved.
6. **Bind the approval** — an approval is tied to the exact plan, scope, planned tasks, cited
   syntheses and evidence it was given for. If any of them changes later, the approval is
   withdrawn automatically and the report must be rewritten.

The **Proof-Loom Studio** web app lets you run this workflow end to end: create research,
approve the plan, watch the agents live, explore sources, and read the report with interactive
citations, the critic's findings and the revision history.

## How it works

```
Topic ─► Planner ─► plan approval (you) ─► Researcher ─► Synthesizer ─► Writer ─► Critic
                                                  │                                  │
                                    search + SSRF-safe fetch                verdicts, conflicts,
                                    extraction, BM25 evidence               score, decision
```

- **Backend** (FastAPI, async SQLAlchemy, PostgreSQL) runs the agents through a sequential,
  resumable driver. Every agent execution is recorded with a lease, so a restarted run resumes
  where it stopped and never duplicates work.
- **Events** are persisted in PostgreSQL and streamed to the browser with Server-Sent Events
  (replayable with `Last-Event-ID`).
- **Approval state** is always computed from one consistent database snapshot, never from a
  stored status flag.
- **Frontend** (React + TypeScript) talks to the documented REST API and the event stream only.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.13, FastAPI, Pydantic v2, SQLAlchemy 2 (async, psycopg 3), Alembic |
| Database | PostgreSQL 17 (Docker) |
| LLM | Ollama with `qwen3:1.7b` (chat) — configurable |
| Search | DuckDuckGo (`ddgs`) or a self-hosted SearXNG instance |
| Frontend | React 19, TypeScript, Vite 6, Tailwind CSS 4, React Router 7, TanStack Query 5 |
| Tests | pytest (unit + PostgreSQL integration), Vitest + Testing Library |

## Repository layout

```
proof-loom/
├── backend/
│   ├── proofloom/            the application package
│   │   ├── agents/           Planner, Researcher, Synthesizer, Writer, Critic, driver,
│   │   │                     conflict detection, approval binding
│   │   ├── api/              REST routes (v1) and the SSE stream
│   │   ├── core/             settings, logging, errors, middleware, security
│   │   ├── database/         models and repositories
│   │   ├── llm/              provider-independent LLM service + Ollama provider
│   │   ├── research/         source acquisition pipeline (Stage 5)
│   │   ├── search/           search providers (ddgs, SearXNG)
│   │   ├── services/         auth, jobs (background runner), reports
│   │   ├── tools/            URL safety, SSRF-safe fetcher, extraction, chunking, ranking
│   │   ├── schemas/          API request/response models
│   │   ├── cli.py            developer command line
│   │   └── main.py           FastAPI application factory
│   ├── migrations/           Alembic migrations
│   ├── tests/                unit/, integration/ (PostgreSQL), live/ (real model, opt-in)
│   ├── Dockerfile
│   ├── pyproject.toml
│   └── requirements*.txt
├── frontend/                 Proof-Loom Studio (React + Vite)
│   └── src/                  app/, components/, features/, hooks/, lib/, stores/, types/
├── docker/postgres/          creates the test database on first start
├── docs/                     detailed design and operations documentation
├── docker-compose.yml
├── .env.example              every setting, documented
└── README.md
```

## Prerequisites

- **Python 3.12+** (3.13 recommended)
- **Node.js 20+** and npm (developed with Node 24)
- **Docker Desktop** (for PostgreSQL)
- **Ollama** running on the host, with the chat model pulled: `ollama pull qwen3:1.7b`
- About 8 GB of RAM is enough: one job and one model call run at a time.

## Setup

All commands are for Windows PowerShell; on macOS/Linux use `cp` for `copy`, `source
.venv/bin/activate`-style paths (`.venv/bin/...`) instead of `.\.venv\Scripts\...`.

### 1. Environment file

```powershell
copy .env.example .env
```

Edit `.env`:

1. Set `PL_AUTH__JWT_SECRET` to a random value:
   `python -c "import secrets; print(secrets.token_urlsafe(48))"`
2. Replace the placeholder password `change-me-local-only` in **all three** places:
   `POSTGRES_PASSWORD`, `PL_DB__URL` and `PL_TEST_DATABASE_URL`.

`.env` holds secrets and is ignored by Git — never commit it.

### 2. Database

```powershell
docker compose up -d postgres
```

PostgreSQL is published on `127.0.0.1:5433` (5433 avoids a natively installed PostgreSQL).
On first start it also creates the `proofloom_test` database used by the integration tests.

### 3. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\alembic upgrade head
```

### 4. Frontend

```powershell
cd frontend
npm install
```

## Running Proof-Loom

Start the three parts (each in its own terminal):

```powershell
# 1. Ollama (if it is not already running as a service)
ollama serve

# 2. Backend API — http://127.0.0.1:8000  (interactive docs: /api/docs)
cd backend
.\.venv\Scripts\python -m proofloom --reload

# 3. Frontend — http://localhost:5173
cd frontend
npm run dev
```

Always start the backend with `python -m proofloom`: it selects the event loop psycopg needs on
Windows. The Vite dev server proxies `/api` to the backend, so no CORS setup is needed in
development.

Check that everything is reachable:

- `http://127.0.0.1:8000/api/v1/health/ready` — database
- `http://127.0.0.1:8000/api/v1/health/llm` — Ollama and the model

## Using the app

1. Open `http://localhost:5173` and **create an account**.
2. Click **New research**, describe the topic (subject, place, period, what to measure).
3. The Planner drafts research questions. Review them and **Approve plan** (or reject).
4. Follow the **workflow timeline** and **live activity**: sources are fetched, evidence
   selected, syntheses, the report and the review are produced.
5. Open the **report**: click any citation number to see the source and the exact passage;
   open the **Critic** tab for the decision, score, issues and conflicting measurements; use
   **Revisions** to view earlier revisions.
6. The approval badge always reflects the backend's current approval state. If an input
   changes after approval, the badge shows **Approval invalid** with the reason.

Interrupted or failed runs can be resumed from the research page.

## Command-line tools

For development and scripting (`cd backend`):

```powershell
.\.venv\Scripts\python -m proofloom.cli --help
.\.venv\Scripts\python -m proofloom.cli run-job --user you@example.com --topic "..."            # stops at plan approval
.\.venv\Scripts\python -m proofloom.cli decide-plan --user you@example.com JOB_ID --approve
.\.venv\Scripts\python -m proofloom.cli resume-job --user you@example.com JOB_ID
.\.venv\Scripts\python -m proofloom.cli run-job --user you@example.com --topic "..." --auto-approve
```

Other commands: `run-task`, `rerun-task`, `show-task` (research acquisition only) and
`purge-source-text` (retention of stored page text). These are real runs: they use the
database, Ollama and the network.

## Testing

### Backend

```powershell
cd backend
# unit tests: no database, network or model
.\.venv\Scripts\python -m pytest tests/unit

# everything except live-model and web tests (needs the Docker PostgreSQL)
$env:PL_REQUIRE_DB = "1"
.\.venv\Scripts\python -m pytest tests -m "not live and not web"

# lint
.\.venv\Scripts\python -m ruff check .
```

Integration tests only ever use the database named in `PL_TEST_DATABASE_URL`, which **must**
end in `_test` (the suite refuses anything else, because it drops and recreates the schema).
Live tests that load the real model are opt-in (`pytest -m live`) and need about 2.5 GB of
free RAM. The TLS files under `backend/tests/fixtures/tls/` are throwaway, test-only material
(the CA's private key was deleted after signing); they are used only by the TLS hostname test.

### Frontend

```powershell
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
```

## Configuration

Every setting is an environment variable with the `PL_` prefix, documented in
[`.env.example`](.env.example) and validated by `backend/proofloom/core/config.py`. The most
important ones:

| Variable | Purpose |
|---|---|
| `PL_DB__URL` | PostgreSQL connection (use `127.0.0.1`, not `localhost`, on Windows) |
| `PL_AUTH__JWT_SECRET` | signing key for access tokens (required) |
| `PL_LLM__BASE_URL`, `PL_LLM__CHAT_MODEL` | Ollama address and model |
| `PL_SEARCH__PROVIDER` | `ddgs` (default) or `searxng` (set `PL_SEARCH__SEARXNG_URL`) |
| `PL_CORS_ORIGINS` | allowed browser origins when the frontend is served elsewhere |
| `VITE_API_BASE_URL` | frontend: API base path (default `/api/v1` through the dev proxy) |

## API

The REST API lives under `/api/v1`: authentication, research jobs (create, list, status,
tasks, resume, cancel), plan approval, reports (revisions, citations, critic review,
approval state) and a live event stream (`GET /api/v1/jobs/{id}/events`, Server-Sent Events).
Errors always use the envelope `{"error": {"code", "message", "details"}}`.

The full contract with request/response examples is in
[docs/frontend-api-contract.md](docs/frontend-api-contract.md); the interactive OpenAPI page is
served at `http://127.0.0.1:8000/api/docs`.

## Further documentation

| Document | Contents |
|---|---|
| [docs/development.md](docs/development.md) | development workflow, Ollama behaviour, SSRF protection, extraction, ranking, search providers, acquisition pipeline |
| [docs/database.md](docs/database.md) | schema, migrations, integrity triggers, ranking scores |
| [docs/agents.md](docs/agents.md) | the agents, conflict detection, approval binding, concurrency |
| [docs/frontend-api-contract.md](docs/frontend-api-contract.md) | the complete product API and event stream |
| [docs/frontend-backend-gaps.md](docs/frontend-backend-gaps.md) | known API gaps that limit the frontend |
| [docs/critic-reliability-review.md](docs/critic-reliability-review.md) | the Critic reliability review and its resolution |

## Project status and limitations

Implemented: backend foundation, local LLM layer, web research tools, all five agents with plan
approval, independent conflict detection and approval binding, the product REST API with SSE,
and the Proof-Loom Studio frontend.

Known limitations:

- Agent output quality on the small local model (`qwen3:1.7b`) has not been systematically
  evaluated; conflict detection is deterministic but lexical, and a clean review is not proof
  that the sources agree.
- Research runs execute inside the API process: a restart interrupts a run (it can be resumed).
- There is no automatic revision loop yet: a report that needs revision is not rewritten
  automatically.
- No logout revocation (stateless JWTs), no token refresh, no projects or search API.

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Gunti Hemanth Kumar**
