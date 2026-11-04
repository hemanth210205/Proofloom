"""Async engine / session management (psycopg 3 driver)."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from proofloom.core.config import DatabaseSettings


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """psycopg's async mode cannot run on Windows' default ProactorEventLoop."""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()


class Database:
    """Owns the engine and session factory for the application's lifetime."""

    def __init__(self, settings: DatabaseSettings, *, url: str | None = None) -> None:
        self.engine: AsyncEngine = create_async_engine(
            url or settings.url.get_secret_value(),
            pool_size=settings.pool_size,
            max_overflow=settings.max_overflow,
            pool_timeout=settings.pool_timeout_seconds,
            pool_pre_ping=True,
            echo=settings.echo,
        )
        self.session_factory = async_sessionmaker(self.engine, expire_on_commit=False)

    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self.session_factory() as session:
            yield session

    async def ping(self) -> None:
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def dispose(self) -> None:
        await self.engine.dispose()
