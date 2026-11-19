"""Server-Sent Events over the DURABLE ``research_events`` table (no second event mechanism).

    GET /api/v1/jobs/{job_id}/events      Authorization: Bearer …     Last-Event-ID: <id>

Each persisted event is one SSE message::

    id: <seq>
    event: <event type>          e.g. agent.started, approval.requested, job.completed
    data: {"id": <seq>, "job_id": "...", "type": "...", "agent": "...",
           "created_at": "...", "payload": {...}}

Ordering and replay. Events are read in ``seq`` order with ``seq > cursor`` in short, separate
READ COMMITTED transactions (polling; the stream never holds a transaction or a lock, so it
cannot block agent execution). ``Last-Event-ID`` (header, or ``?last_event_id=``) resumes
strictly after that id; missing → from the beginning. ``seq`` is allocated at INSERT, so a
transaction that commits late can make a LOWER id visible after a higher one: every poll
therefore re-scans a short window behind the cursor (``late_window_seconds``) and delivers
such late rows once (a bounded set of delivered ids prevents duplicates within one
connection). Across reconnects delivery is at-least-once for those late rows: clients must
de-duplicate by ``id``.

Heartbeats: a ``: keepalive`` comment after ``heartbeat_seconds`` without data. The stream
ends with a control message ``event: stream.end`` (``data: {"status": ...}``) once the job is
terminal (completed, failed, cancelled) and no event arrived for the late window; it is a
transport signal, not a research event. A client disconnect stops the generator at the next
poll. Memory is bounded: pages of ``page_size`` rows, at most ``MAX_TRACKED`` remembered ids.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.core.errors import AppError
from proofloom.database.models import ResearchEvent, ResearchJob
from proofloom.database.models.enums import JobStatus

TERMINAL = frozenset({JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED})
MAX_TRACKED = 2000
MAX_EVENT_ID = 2**63 - 1
NL = chr(10) * 2                                     # SSE message terminator


class InvalidLastEventId(AppError):
    status_code = 400
    code = "invalid_last_event_id"


@dataclass(frozen=True, slots=True)
class SseSettings:
    poll_seconds: float = 1.0
    heartbeat_seconds: float = 15.0
    late_window_seconds: float = 5.0
    page_size: int = 200


DEFAULT_SSE = SseSettings()


def parse_last_event_id(header: str | None, query: str | None) -> int:
    raw = header if header not in (None, "") else query
    if raw in (None, ""):
        return 0
    text = str(raw).strip()
    if not text.isdigit() or len(text) > 19 or int(text) > MAX_EVENT_ID:
        raise InvalidLastEventId("Last-Event-ID must be a non-negative integer event id")
    return int(text)


def format_event(row: ResearchEvent) -> str:
    data = {"id": row.seq, "job_id": str(row.job_id), "type": row.event_type,
            "agent": row.agent_name, "created_at": row.created_at.isoformat(),
            "payload": row.payload or {}}
    return (f"id: {row.seq}\nevent: {row.event_type}\n"
            f"data: {json.dumps(data, separators=(',', ':'), ensure_ascii=False)}\n\n")


def format_control(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def _poll(session_factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID,
                floor: int, cursor: int, limit: int,
                ) -> tuple[list[ResearchEvent], list[ResearchEvent], JobStatus | None]:
    """(late rows in (floor, cursor], new rows after cursor, job status), one short
    READ COMMITTED transaction; both reads are bounded by ``limit``."""
    async with session_factory() as session, session.begin():
        await session.connection(execution_options={"isolation_level": "READ COMMITTED"})
        late: list[ResearchEvent] = []
        if cursor > floor:
            late = list((await session.execute(
                sa.select(ResearchEvent).where(ResearchEvent.job_id == job_id,
                                               ResearchEvent.seq > floor,
                                               ResearchEvent.seq <= cursor)
                .order_by(ResearchEvent.seq).limit(limit))).scalars().all())
        new = list((await session.execute(
            sa.select(ResearchEvent).where(ResearchEvent.job_id == job_id,
                                           ResearchEvent.seq > cursor)
            .order_by(ResearchEvent.seq).limit(limit))).scalars().all())
        status = (await session.execute(sa.select(ResearchJob.status)
                                        .where(ResearchJob.id == job_id))).scalar_one_or_none()
    return late, new, status


async def stream_events(session_factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID,
                        *, after: int, disconnected: Callable[[], Awaitable[bool]],
                        settings: SseSettings = DEFAULT_SSE,
                        clock: Callable[[], float] = time.monotonic,
                        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                        ) -> AsyncIterator[str]:
    """The SSE body for one connection (the caller has already checked ownership)."""
    cursor = after                                   # highest id delivered (or resumed from)
    delivered: OrderedDict[int, None] = OrderedDict()   # ids delivered recently (bounded)
    history: deque[tuple[float, int]] = deque()       # (time, cursor) after each delivery
    floor = after                                     # never re-scanned at or below this id
    last_sent = last_data = clock()
    yield ": connected" + NL                          # flush headers immediately
    while True:
        if await disconnected():
            return
        now = clock()
        # the cursor as it stood one late window ago: ids above it may still commit late
        while history and now - history[0][0] > settings.late_window_seconds:
            floor = max(floor, history.popleft()[1])
        late, new, status = await _poll(session_factory, job_id, floor, cursor,
                                        settings.page_size)
        sent = False
        for row in (*late, *new):
            if row.seq in delivered or row.seq <= after:
                continue
            yield format_event(row)
            delivered[row.seq] = None
            while len(delivered) > MAX_TRACKED:
                delivered.popitem(last=False)
            cursor = max(cursor, row.seq)
            sent = True
        now = clock()
        if sent:
            history.append((now, cursor))
            last_sent = last_data = now
            if len(new) >= settings.page_size:
                continue                              # drain a backlog without sleeping
        if status is None:
            yield format_control("stream.end", {"status": "deleted"})
            return
        if status in TERMINAL and now - last_data >= settings.late_window_seconds:
            yield format_control("stream.end", {"status": status.value})
            return
        if now - last_sent >= settings.heartbeat_seconds:
            yield ": keepalive" + NL
            last_sent = now
        await sleep(settings.poll_seconds)
