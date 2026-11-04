# PROOF-LOOM

An open-source, evidence-grounded multi-agent research platform. You give it a topic. It plans
research questions, waits for your approval, gathers and cites real web sources, writes a
structured report and has a critic agent check it. It runs entirely on local models through
Ollama and needs no paid APIs.

> **Status: Phase 1 (backend foundation) complete.** What works today: the FastAPI backend,
> the PostgreSQL schema with reversible migrations, JWT auth, health checks, structured logging
> and Docker Compose. The agents, LangGraph workflow, streaming and frontend come in later phases.
> See [Roadmap](#roadmap).

## Design principles
- **Every important claim is traceable** to a stored evidence passage and a real source URL.
  Citation IDs are resolved and validated by the system. The LLM never invents them.
- **Uncertainty is stated, not hidden.** If evidence is insufficient, the report says so.
- **Built for an 8 GB laptop.** One job at a time, one LLM call at a time, a 4k context and
  bounded loops. Model choice is configuration only.
- **Postgres is the source of truth** for application data and for LangGraph checkpoints.

## Stack
Python 3.13 · FastAPI · Pydantic v2 · SQLAlchemy 2.1 (async, psycopg 3) · Alembic · PostgreSQL 17 ·
LangGraph · Ollama (`qwen3:1.7b`, `nomic-embed-text`) · React + TypeScript + Vite (Phase 8).

## Quickstart (Windows, native backend + Dockerized Postgres)
Prerequisites: Python 3.12+, Docker Desktop, Ollama.

```powershell
copy .env.example .env
# Edit .env:
#  1. PL_AUTH__JWT_SECRET = output of: python -c "import secrets; print(secrets.token_urlsafe(48))"
#  2. Replace the placeholder password "change-me-local-only" in ALL THREE places:
#     POSTGRES_PASSWORD, PL_DB__URL and PL_TEST_DATABASE_URL
docker compose up -d postgres

cd backend
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\python -m proofloom --reload      # http://127.0.0.1:8000/api/docs
```

Run the tests (unit tests need nothing; integration tests use the `proofloom_test` DB):
```powershell
.\.venv\Scripts\python -m pytest
```

Full stack in Docker: `docker compose --profile full up -d --build`.

More detail, including memory tuning and troubleshooting, is in [docs/development.md](docs/development.md).

## API (Phase 1)
| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/health/live` | Process liveness |
| GET | `/api/v1/health/ready` | Dependency readiness (503 if the DB is unreachable) |
| POST | `/api/v1/auth/register` | Create account → 201 / 409 / 422 |
| POST | `/api/v1/auth/login` | Get a bearer token → 200 / 401 |
| GET | `/api/v1/auth/me` | Current user (requires `Authorization: Bearer …`) |

Every error uses one envelope: `{"error": {"code", "message", "details"}}`.

## Repository layout
```
backend/proofloom/   api/ core/ database/ schemas/ services/   (agents/ graph/ tools/ arrive in later phases)
backend/migrations/  Alembic (LangGraph checkpoint tables are deliberately excluded)
backend/tests/       unit/ (no external services) and integration/ (PostgreSQL)
docs/                development.md, database.md
```

## Roadmap
1. ✅ Backend foundation
2. Local LLM integration (Ollama, structured output, timeouts)
3. Web research tools (search adapters, SSRF-safe fetching, extraction, dedup)
4. Agents: planner, researcher, synthesizer, writer, critic
5. LangGraph orchestration (typed state, Send dispatch, bounded revision loop)
6. Postgres checkpointing, human approval with `interrupt()`, resume after restart
7. SSE streaming with persisted, replayable events
8. Frontend workspace
9. Evaluation, security hardening, documentation
10. MCP servers
