"""SQL foundations for ``SqlAgentStore`` (agents/sql_store.py, migration 0003's columns).

* ``run_with_retry``: bounded whole-transaction retry for SQLSTATE ``40001``
  (serialization_failure) and ``40P01`` (deadlock), used by the REPEATABLE READ Writer finish
  (plan v6 §3.2). ``fn`` must run the COMPLETE transaction, including the lease check, on every
  attempt. When the retries are exhausted it raises ``StoreContentionError``.
* The lease statements: every guard requires ``status = 'running'``, the runner's token and an
  unexpired lease measured with ``clock_timestamp()`` (plan v6 §4). They are statically checked
  by tests/unit/test_agent_sql_support.py and executed against PostgreSQL by
  tests/integration/test_agent_leases_db.py.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence

from sqlalchemy import Float, Integer, String, Uuid, bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from proofloom.agents.errors import StoreContentionError

RETRYABLE_SQLSTATES = frozenset({"40001", "40P01"})
DEFAULT_BACKOFF_SECONDS = (0.05, 0.2)


def sqlstate_of(exc: BaseException) -> str | None:
    """SQLSTATE of a psycopg error, possibly wrapped by SQLAlchemy (``.orig``) or chained."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        state = getattr(cur, "sqlstate", None)
        if isinstance(state, str):
            return state
        orig = getattr(cur, "orig", None)
        if isinstance(orig, BaseException):
            cur = orig
            continue
        cur = cur.__cause__ or cur.__context__
    return None


async def run_with_retry[T](fn: Callable[[], Awaitable[T]], *, attempts: int = 3,
                            backoff: Sequence[float] = DEFAULT_BACKOFF_SECONDS,
                            sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> T:
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if sqlstate_of(exc) not in RETRYABLE_SQLSTATES:
                raise
            if attempt == attempts:
                raise StoreContentionError() from None
            delay = backoff[min(attempt - 1, len(backoff) - 1)] if backoff else 0.0
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


# Guard (identical in both statements, checked by tests):
#   status = 'running' AND lease_token = :lease_token AND lease_expires_at > clock_timestamp()

# renew(): one statement; 0 rows → ExecutionSupersededError.
LEASE_RENEW_SQL = text(
    "UPDATE agent_runs SET lease_expires_at = clock_timestamp() + make_interval(secs => :secs) "
    "WHERE id = :run_id AND status = 'running' AND lease_token = :lease_token "
    "AND lease_expires_at > clock_timestamp() RETURNING id"
).bindparams(bindparam("secs", type_=Float), bindparam("run_id", type_=Uuid),
             bindparam("lease_token", type_=Uuid))

# finish(): the FIRST write of the finish transaction; 0 rows → superseded, nothing written.
LEASE_FINISH_SQL = text(
    "UPDATE agent_runs SET status = :status, ended_at = clock_timestamp(), "
    "updated_at = clock_timestamp(), "
    "duration_ms = :duration_ms, retry_count = :retry_count, token_usage = :token_usage, "
    "output_summary = :output_summary, error = :error, lease_token = NULL, "
    "lease_expires_at = NULL "
    "WHERE id = :run_id AND status = 'running' AND lease_token = :lease_token "
    "AND lease_expires_at > clock_timestamp() RETURNING id"
).bindparams(bindparam("status", type_=String), bindparam("duration_ms", type_=Integer),
             bindparam("retry_count", type_=Integer), bindparam("token_usage", type_=JSONB),
             bindparam("output_summary", type_=JSONB), bindparam("error", type_=JSONB),
             bindparam("run_id", type_=Uuid), bindparam("lease_token", type_=Uuid))

# start(): takeover of an EXPIRED running attempt (same attempt number). The takeover count
# lives in input_summary.takeovers and numbers the agent.lease_taken event key.
LEASE_TAKEOVER_SQL = text(
    "UPDATE agent_runs SET lease_token = :new_token, "
    "lease_expires_at = clock_timestamp() + make_interval(secs => :secs), "
    "updated_at = clock_timestamp(), "
    "input_summary = jsonb_set(input_summary, '{takeovers}', "
    "to_jsonb(COALESCE((input_summary ->> 'takeovers')::int, 0) + 1)) "
    "WHERE id = :run_id AND status = 'running' AND lease_expires_at <= clock_timestamp() "
    "RETURNING id, (input_summary ->> 'takeovers')::int AS takeovers"
).bindparams(bindparam("new_token", type_=Uuid), bindparam("secs", type_=Float),
             bindparam("run_id", type_=Uuid))

# start(): is the latest running attempt's lease still live?
LEASE_LIVE_SQL = text(
    "SELECT lease_expires_at > clock_timestamp() AS live, lease_expires_at "
    "FROM agent_runs WHERE id = :run_id AND status = 'running'"
).bindparams(bindparam("run_id", type_=Uuid))
