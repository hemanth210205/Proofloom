"""Acquisition events (``research_events``): types, idempotency keys and payload builders.

Keys are ``{task_id}:x{execution}:{slot}``. A slot is a logical fact of ONE execution, not an
outcome type, so a retried execution can never add a second, possibly contradicting event:

* ``task.started``    — written with the execution start (``begin_execution``).
* ``search``          — ``search.completed``, written with the candidates (``record_candidates``).
* ``source:{rank}``   — one per ATTEMPTED candidate, whatever its outcome type.
* ``evidence``        — ``evidence.selected``.
* ``task.finished``   — ``task.completed`` OR ``task.failed`` (one slot: never both).

Outcome events are written in the same transaction as the outcomes (``finish_execution``), so an
interrupted execution leaves none behind and its retry writes them exactly once. A genuinely new
execution has a new number and therefore new keys.

Payloads are small summaries: counts, rank, ``scheme://host`` only, reason codes, a query hash.
Never page text, titles, snippets, full URLs or query text.
"""

from __future__ import annotations

from typing import Any

from proofloom.research.types import EventRow, TaskContext
from proofloom.search.service import query_fingerprint

TASK_STARTED = "task.started"
SEARCH_COMPLETED = "search.completed"
SOURCE_FETCHED = "source.fetched"
SOURCE_CACHED = "source.cached"
SOURCE_DUPLICATE = "source.duplicate"
SOURCE_REJECTED = "source.rejected"
SOURCE_FAILED = "source.failed"
EVIDENCE_SELECTED = "evidence.selected"
TASK_COMPLETED = "task.completed"
TASK_FAILED = "task.failed"


def key(ctx: TaskContext, slot: str) -> str:
    return f"{ctx.task_id}:x{ctx.execution}:{slot}"


def task_started(ctx: TaskContext) -> EventRow:
    return EventRow(TASK_STARTED, key(ctx, "task.started"), {
        "task_id": str(ctx.task_id), "iteration": ctx.iteration, "execution": ctx.execution})


def search_completed(ctx: TaskContext, *, queries: list[str], provider: str | None,
                     hits: int, rejected: int, failed_queries: int) -> EventRow:
    return EventRow(SEARCH_COMPLETED, key(ctx, "search"), {
        "execution": ctx.execution, "provider": provider, "hits": hits, "rejected": rejected,
        "queries": len(queries), "failed_queries": failed_queries,
        "query_sha": [query_fingerprint(q) for q in queries]})


def source_event(ctx: TaskContext, *, event_type: str, rank: int, host: str,
                 reason: str | None) -> EventRow:
    return EventRow(event_type, key(ctx, f"source:{rank}"), {
        "execution": ctx.execution, "rank": rank, "host": host, "reason": reason})


def evidence_selected(ctx: TaskContext, *, selected: int, inserted: int,
                      shared: int) -> EventRow:
    return EventRow(EVIDENCE_SELECTED, key(ctx, "evidence"), {
        "execution": ctx.execution, "selected": selected, "inserted": inserted,
        "shared_passages": shared})


def task_finished(ctx: TaskContext, *, failed: bool, summary: dict[str, Any]) -> EventRow:
    return EventRow(TASK_FAILED if failed else TASK_COMPLETED, key(ctx, "task.finished"), {
        "execution": ctx.execution, "status": summary.get("status"),
        "reason": summary.get("reason"), "partial": summary.get("partial"),
        "counts": summary.get("counts"), "evidence_inserted": summary.get("evidence_inserted")})
