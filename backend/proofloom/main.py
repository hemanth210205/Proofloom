"""FastAPI application factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from proofloom import __version__
from proofloom.api.v1 import api_router
from proofloom.core.config import Settings, get_settings
from proofloom.core.errors import register_error_handlers
from proofloom.core.logging import configure_logging
from proofloom.core.middleware import RequestIdMiddleware
from proofloom.database.session import Database

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, database: Database | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_db = database is None
        if owns_db:
            app.state.db = Database(settings.db)
        logger.info("startup", extra={"env": settings.env.value, "version": __version__})
        try:
            yield
        finally:
            if owns_db:
                await app.state.db.dispose()
            logger.info("shutdown")

    app = FastAPI(
        title="PROOF-LOOM API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.state.settings = settings
    if database is not None:
        app.state.db = database

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Last-Event-ID", "X-Request-ID"],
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
