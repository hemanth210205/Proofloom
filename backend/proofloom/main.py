"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from proofloom import __version__
from proofloom.api.v1 import api_router
from proofloom.core.config import Settings, get_settings
from proofloom.core.errors import register_error_handlers
from proofloom.core.logging import configure_logging
from proofloom.core.middleware import RequestIdMiddleware
from proofloom.database.session import Database
from proofloom.llm.factory import create_llm_service
from proofloom.llm.service import LLMService
from proofloom.services.jobs import AgentsFactory

logger = logging.getLogger(__name__)


async def _log_llm_status(llm: LLMService) -> None:
    """Startup visibility only. An unavailable LLM never blocks startup: auth, reports and
    other non-LLM features keep working, and /health/llm reports the state. Never raises."""
    try:
        health = await llm.health()
    except Exception as exc:  # health() promises not to raise; startup must not depend on it
        logger.warning("llm status check failed", extra={"error": type(exc).__name__})
        return
    log = logger.info if health.status.usable else logger.warning
    log("llm status", extra={"provider": health.provider, "model": health.model,
                             "llm_status": health.status.value})


async def _close_quietly(resource: str, close: Callable[[], Awaitable[None]]) -> None:
    """Run one cleanup step; a failure is logged and does not stop the remaining steps."""
    try:
        await close()
    except Exception as exc:
        logger.error("cleanup failed", extra={"resource": resource,
                                              "error": type(exc).__name__})


async def _shutdown_runner(app: FastAPI) -> None:
    runner = getattr(app.state, "runner", None)
    if runner is not None:
        await _close_quietly("job runner", runner.shutdown)


def create_app(
    settings: Settings | None = None,
    database: Database | None = None,
    llm: LLMService | None = None,
    agents_factory: AgentsFactory | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Each resource the app owns registers its cleanup the moment it exists, so a failure
        # at ANY later point of startup (or a failing cleanup step) still releases everything
        # created so far. Cleanup runs in reverse order: LLM client first, then the database.
        # Injected resources belong to the caller and are never closed here.
        async with AsyncExitStack() as stack:
            stack.callback(logger.info, "shutdown")  # registered first, so it is logged last
            if database is None:
                app.state.db = Database(settings.db)
                stack.push_async_callback(_close_quietly, "database", app.state.db.dispose)
            if llm is None:
                app.state.llm = create_llm_service(settings)
                stack.push_async_callback(_close_quietly, "llm", app.state.llm.aclose)
            logger.info("startup", extra={"env": settings.env.value, "version": __version__})
            logger.info(
                "llm concurrency limit=%d (per-process)", app.state.llm.max_concurrency,
                extra={"scope": "per-process asyncio semaphore; not shared across workers"},
            )
            await _log_llm_status(app.state.llm)
            # background job runs (services.jobs.JobRunner) are cancelled first on shutdown;
            # agent leases expire and a later resume takes the work over
            stack.push_async_callback(_shutdown_runner, app)
            yield

    app = FastAPI(
        title="PROOF-LOOM API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.agents_factory = agents_factory      # None: the real agents (services.jobs)
    if database is not None:
        app.state.db = database
    if llm is not None:
        app.state.llm = llm

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "Last-Event-ID",
                       "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)
    app.include_router(api_router)
    return app


def __getattr__(name: str) -> FastAPI:
    # `uvicorn proofloom.main:app` builds the app lazily, so importing this module (e.g. in
    # tests) never requires production settings such as the JWT secret.
    if name == "app":
        return create_app()
    raise AttributeError(name)
