# Development guide

## Prerequisites
| Tool | Tested version |
|---|---|
| Python | 3.13.17 (3.12+ supported) |
| Docker Desktop | 29.1 / Compose v2.40 |
| Ollama | 0.40.x (needed from Phase 2) |
| Node | 24.x (needed from Phase 8) |

## Environment
All configuration lives in the repo-root `.env`, read by `backend/proofloom/core/config.py`.
Variables use the `PL_` prefix, and nested groups use a double underscore, e.g. `PL_LLM__CHAT_MODEL`.
Start from `.env.example`. Generate a JWT secret with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The app refuses to start outside `PL_ENV=test` without a JWT secret of at least 32 characters.

## Day-to-day workflow
For the lowest memory use on an 8 GB machine, run Postgres in Docker and the backend natively.

```powershell
docker compose up -d postgres                 # 127.0.0.1:5433
cd backend
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\python -m proofloom --reload  # http://127.0.0.1:8000/api/docs
```

### Always start the server with `python -m proofloom`
On Windows, uvicorn defaults to the `ProactorEventLoop`, and psycopg's async driver rejects it:
the first query fails with `Psycopg cannot use the 'ProactorEventLoop'`. The launcher pins a
`SelectorEventLoop`. If you call uvicorn directly, pass
`--loop proofloom.database.session:selector_loop_factory`.

## Tests
```powershell
cd backend
.\.venv\Scripts\python -m pytest                   # everything
.\.venv\Scripts\python -m pytest tests/unit        # no external services
.\.venv\Scripts\python -m pytest -m integration    # needs docker compose postgres
```
Integration tests use `PL_TEST_DATABASE_URL`, and refuse to run against any database whose name doesn't end in
`_test`, because they drop and recreate the schema. If Postgres is unreachable they're reported as
**skipped with the reason** in the summary. Set `PL_REQUIRE_DB=1` to make that a failure instead.

Lint: `.\.venv\Scripts\ruff check proofloom tests migrations`.

## Migrations
```powershell
.\.venv\Scripts\alembic revision --autogenerate -m "describe change"   # then review the file by hand
.\.venv\Scripts\alembic upgrade head
.\.venv\Scripts\alembic downgrade -1
.\.venv\Scripts\alembic check        # fails if models and migrations disagree
```
LangGraph's checkpointer owns its tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`,
`checkpoint_migrations`) and creates them itself. `migrations/env.py` excludes them from
autogenerate, along with any other table not declared in our models, so a migration can never drop
them. `tests/integration/test_migrations.py` verifies this.

## Full Docker stack
```powershell
docker compose --profile full up -d --build     # backend on 127.0.0.1:8000
```
The container reaches Ollama on the host at `http://host.docker.internal:11434`. If that connection is
refused, Ollama is probably listening only on 127.0.0.1. Setting the Windows environment variable
`OLLAMA_HOST=0.0.0.0` and restarting Ollama fixes it. This changes system configuration, so decide
deliberately. It's not needed for the native workflow.

## Memory tuning (8 GB machines)
Measured idle footprint: Postgres container ~42 MiB, backend container ~71 MiB.
Optional settings, all **system-level changes you apply yourself**:
- **Cap the Docker/WSL VM.** By default it may take up to ~4 GB. Create `%UserProfile%\.wslconfig`:
  ```ini
  [wsl2]
  memory=2GB
  ```
  Then run `wsl --shutdown` and restart Docker Desktop.
- **Ollama.** Set the user environment variables `OLLAMA_MAX_LOADED_MODELS=1` and
  `OLLAMA_NUM_PARALLEL=1` so only one model is resident and generations run one at a time.
- Close heavy browser sessions while research jobs run.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| Every DB connection takes ~8 s | `localhost` resolves to IPv6 `::1` first, but the container publishes on IPv4. Use `127.0.0.1` in DB URLs, as `.env.example` does. |
| `port is already allocated` on 5432 | A native PostgreSQL is installed. Compose uses host port 5433 (`POSTGRES_HOST_PORT`). |
| `Psycopg cannot use the 'ProactorEventLoop'` | Start the server with `python -m proofloom` (see above). |
| `PL_AUTH__JWT_SECRET must be set` | Add a secret to `.env`. |
| Integration tests skipped | Run `docker compose up -d postgres`. The skip reason is printed in the summary. |
