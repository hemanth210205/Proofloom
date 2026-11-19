"""Whole-transaction retry for 40001/40P01 and static checks of the lease SQL guards (executed
against PostgreSQL by tests/integration/test_agent_leases_db.py)."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.exc import DBAPIError, OperationalError

from proofloom.agents.errors import StoreContentionError
from proofloom.agents.sql_support import (
    LEASE_FINISH_SQL,
    LEASE_LIVE_SQL,
    LEASE_RENEW_SQL,
    LEASE_TAKEOVER_SQL,
    run_with_retry,
    sqlstate_of,
)


class PgError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("raw driver text with data")
        self.sqlstate = sqlstate


def wrapped(state: str) -> DBAPIError:
    return OperationalError("UPDATE agent_runs ...", {}, PgError(state))


def test_sqlstate_found_through_wrappers_and_chains() -> None:
    assert sqlstate_of(PgError("40001")) == "40001"
    assert sqlstate_of(wrapped("40P01")) == "40P01"
    try:
        try:
            raise PgError("40001")
        except PgError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as exc:
        assert sqlstate_of(exc) == "40001"
    assert sqlstate_of(ValueError("x")) is None


async def test_retries_serialization_failures_then_succeeds() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    async def txn() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise wrapped("40001" if calls["n"] == 1 else "40P01")
        return "committed"

    async def sleep(d: float) -> None:
        sleeps.append(d)

    assert await run_with_retry(txn, sleep=sleep) == "committed"
    assert calls["n"] == 3 and sleeps == [0.05, 0.2]


async def test_exhaustion_raises_store_contention_without_driver_text() -> None:
    calls = {"n": 0}

    async def txn() -> None:
        calls["n"] += 1
        raise wrapped("40001")

    async def sleep(d: float) -> None:
        return None

    with pytest.raises(StoreContentionError) as info:
        await run_with_retry(txn, sleep=sleep)
    assert calls["n"] == 3 and str(info.value) == "store_contention"
    assert info.value.__cause__ is None


@pytest.mark.parametrize("exc", [wrapped("23505"), ValueError("x"), RuntimeError("y")])
async def test_other_errors_are_not_retried(exc: Exception) -> None:
    calls = {"n": 0}

    async def txn() -> None:
        calls["n"] += 1
        raise exc

    with pytest.raises(type(exc)):
        await run_with_retry(txn)
    assert calls["n"] == 1


def _sql(stmt: Any) -> str:
    return " ".join(str(stmt).split())


@pytest.mark.parametrize("stmt", [LEASE_RENEW_SQL, LEASE_FINISH_SQL])
def test_renew_and_finish_require_all_three_guard_conditions(stmt: Any) -> None:
    sql = _sql(stmt)
    where = sql.split(" WHERE ", 1)[1]
    assert "status = 'running'" in where
    assert "lease_token = :lease_token" in where
    assert "lease_expires_at > clock_timestamp()" in where
    assert "RETURNING id" in sql
    assert "now()" not in sql.lower()                 # wall-clock per statement, not tx start


def test_takeover_counts_in_input_summary_and_binds_are_typed() -> None:
    takeover = _sql(LEASE_TAKEOVER_SQL)
    assert "jsonb_set(input_summary, '{takeovers}'" in takeover
    assert "RETURNING id, (input_summary ->> 'takeovers')::int AS takeovers" in takeover
    finish_binds = {k: type(v.type).__name__ for k, v in LEASE_FINISH_SQL._bindparams.items()}
    assert finish_binds["token_usage"] == finish_binds["output_summary"] == "JSONB"
    assert finish_binds["error"] == "JSONB" and finish_binds["lease_token"] == "Uuid"
    for stmt in (LEASE_RENEW_SQL, LEASE_FINISH_SQL, LEASE_TAKEOVER_SQL):
        assert "updated_at = now()" not in _sql(stmt)


def test_finish_clears_the_lease_and_takeover_requires_expiry() -> None:
    finish = _sql(LEASE_FINISH_SQL)
    assert "lease_token = NULL" in finish and "lease_expires_at = NULL" in finish
    takeover = _sql(LEASE_TAKEOVER_SQL)
    assert "status = 'running'" in takeover
    assert "lease_expires_at <= clock_timestamp()" in takeover
    assert "clock_timestamp()" in _sql(LEASE_LIVE_SQL)
