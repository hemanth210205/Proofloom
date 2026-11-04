"""Alembic environment (async, psycopg 3).

LangGraph's PostgreSQL checkpointer creates and migrates its own tables via
``AsyncPostgresSaver.setup()``. Those tables must never appear in our migrations, so
``include_object`` filters them out — and, more generally, ignores any database table that
is not declared in our SQLAlchemy metadata.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from proofloom.database import models  # noqa: F401  (registers all tables)
from proofloom.database.base import Base
from proofloom.database.session import selector_loop_factory

config = context.config
if config.config_file_name is not None and not config.attributes.get("skip_logging_config"):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Tables owned by langgraph-checkpoint-postgres (created by AsyncPostgresSaver.setup()).
LANGGRAPH_CHECKPOINT_TABLES = frozenset(
    {"checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}
)


def include_object(obj, name, type_, reflected, compare_to):  # noqa: ANN001
    if type_ == "table":
        if name in LANGGRAPH_CHECKPOINT_TABLES:
            return False
        # A table that exists in the DB but not in our metadata belongs to someone else:
        # never let autogenerate emit a drop for it.
        if reflected and compare_to is None:
            return False
    table = getattr(obj, "table", None)
    if table is not None and table.name in LANGGRAPH_CHECKPOINT_TABLES:
        return False
    return True


def _database_url() -> str:
    url = config.attributes.get("db_url")
    if url:
        return url
    from proofloom.core.config import get_settings

    return get_settings().db.url.get_secret_value()


def run_migrations_offline() -> None:
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        include_object=include_object,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        compare_type=True,
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def _run_async_migrations() -> None:
    engine = create_async_engine(_database_url())
    try:
        async with engine.connect() as connection:
            await connection.run_sync(_do_run_migrations)
            await connection.commit()
    finally:
        await engine.dispose()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:  # caller supplied a sync connection
        _do_run_migrations(connection)
        return
    with asyncio.Runner(loop_factory=selector_loop_factory) as runner:
        runner.run(_run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
