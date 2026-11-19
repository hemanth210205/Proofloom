"""PostgreSQL ``AgentStore`` with execution leases (plan v6 §4) and the Writer finish
transaction (plan v6 §3.2). Semantics, events and payloads are exactly those of
``tests/unit/agents_fakes.FakeAgentStore``.

Transactions (each method = short transactions; none spans an LLM or network call)
    The isolation level is set on the session's connection BEFORE the first SQL statement of
    every transaction (``_transaction``). All agent transactions are READ COMMITTED, except the
    finish of a ``REPEATABLE READ`` domain (the Writer), which is retried as a WHOLE
    transaction on 40001/40P01 (``sql_support.run_with_retry``: 3 attempts, 50 ms / 200 ms),
    reusing the in-memory result; the lease check runs again on every attempt.

Order inside start / complete / fail
    1. parent row ``FOR NO KEY UPDATE`` (job, or task for task-scoped agents)
    2. start: the scope's runs ``FOR UPDATE``; complete/fail: the guarded finish UPDATE as the
       FIRST write (``status = running`` AND own token AND ``lease_expires_at >
       clock_timestamp()``; 0 rows → ``ExecutionSupersededError``, nothing written)
    3. complete: the domain writes (``Domain.apply``), then ``agent.finished``;
       fail: ``agent.failed``.

Failures that end a finish
    * contention after the retries (``StoreContentionError``) and integrity aborts raised by the
      domain (``RefError``, ``ForeignRefError``, ``EvidenceIntegrityError``, version
      conflicts): the finish transaction is rolled back, then a SEPARATE guarded transaction
      marks the run ``failed`` with ``{"code", "reason", "retryable"}`` and writes
      ``agent.failed``; the error is re-raised. The next start allocates attempt k + 1.
    * ``ExecutionSupersededError``: nothing is written.

Domains (one per agent name) own the agent-specific persistence. Stage 4.1 ships the Writer's
DB mechanics (``WriterDomain``); planner/synthesizer/critic domains come with their agents.
"""

from __future__ import annotations

import asyncio
import dataclasses
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.citations import CitationSnapshot
from proofloom.agents.errors import (
    AgentError,
    EvidenceIntegrityError,
    ExecutionBusyError,
    ExecutionSupersededError,
    ForeignRefError,
    RefError,
    StoreContentionError,
)
from proofloom.agents.render import (
    Draft,
    cited_refs,
    claim_sentences,
    draft_to_json,
    render_markdown,
)
from proofloom.agents.sql_support import DEFAULT_BACKOFF_SECONDS, run_with_retry
from proofloom.agents.store import (
    AGENT_FAILED,
    AGENT_FINISHED,
    AGENT_LEASE_TAKEN,
    AGENT_STARTED,
    Execution,
    Reopen,
    RunOutcome,
    StartGuard,
    StoredOutcome,
    event_key,
    execution_key,
)
from proofloom.database.models.enums import AgentRunStatus
from proofloom.database.repositories.agent_runs import AgentRunRepository, ScopeRun
from proofloom.database.repositories.binding import BindingRepository
from proofloom.database.repositories.events import EventRepository
from proofloom.database.repositories.reports import ReportRepository
from proofloom.research.types import EventRow
from proofloom.tools.evidence import passage_hash
from proofloom.tools.text import normalise_inline

READ_COMMITTED = "READ COMMITTED"
REPEATABLE_READ = "REPEATABLE READ"
ISOLATION_LEVELS = frozenset({READ_COMMITTED, REPEATABLE_READ})
PARENT_JOB = "job"
PARENT_TASK = "task"
MAX_SCOPE_CHARS = 64                                  # agent_runs.node_name
_KEY = re.compile(r"^(?P<scope>.+):a(?P<attempt>[1-9][0-9]{0,5})$")


class Domain(Protocol):
    """Agent-specific persistence, called inside the store's transactions."""

    parent: str          # PARENT_JOB | PARENT_TASK: the row locked FOR NO KEY UPDATE
    isolation: str       # isolation of the COMPLETE transaction

    async def on_start(self, session: AsyncSession, execution: Execution) -> None: ...

    async def load(self, session: AsyncSession, *, job_id: uuid.UUID, scope: str,
                   attempt: int, task_id: uuid.UUID | None) -> dict[str, Any]: ...

    async def apply(self, session: AsyncSession, execution: Execution,
                    result: Mapping[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class _Latest:
    run: ScopeRun
    attempt: int


def _latest(runs: Sequence[ScopeRun], scope: str) -> _Latest | None:
    best: _Latest | None = None
    for run in runs:
        m = _KEY.match(run.execution_key)
        if m is None or m["scope"] != scope:
            continue
        attempt = int(m["attempt"])
        if best is None or attempt > best.attempt:
            best = _Latest(run, attempt)
    return best


def _epoch(value: Any) -> float | None:
    return value.timestamp() if value is not None else None


class SqlAgentStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession],
                 domains: Mapping[str, Domain], *, retry_attempts: int = 3,
                 backoff: Sequence[float] = DEFAULT_BACKOFF_SECONDS,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 model_name: str | None = None) -> None:
        for name, domain in domains.items():
            if domain.isolation not in ISOLATION_LEVELS or domain.parent not in (
                    PARENT_JOB, PARENT_TASK):
                raise ValueError(f"invalid domain for {name}")
        self.session_factory = session_factory
        self.domains = dict(domains)
        self.retry_attempts = retry_attempts
        self.backoff = tuple(backoff)
        self._sleep = sleep
        self.model_name = model_name

    # ------------------------------------------------------------ internals

    def _domain(self, agent: str) -> Domain:
        try:
            return self.domains[agent]
        except KeyError:
            raise ValueError("unknown_agent") from None

    @asynccontextmanager
    async def _transaction(self, isolation: str) -> AsyncIterator[AsyncSession]:
        if isolation not in ISOLATION_LEVELS:
            raise ValueError("invalid isolation level")
        async with self.session_factory() as session, session.begin():
            # Must precede the first SQL statement of the transaction (it takes the snapshot).
            await session.connection(execution_options={"isolation_level": isolation})
            yield session

    @staticmethod
    async def _lock_parent(runs: AgentRunRepository, domain: Domain, job_id: uuid.UUID,
                           task_id: uuid.UUID | None) -> bool:
        if domain.parent == PARENT_TASK:
            if task_id is None:
                raise ValueError("task_id required")
            return await runs.lock_task(task_id, job_id)
        return await runs.lock_job(job_id)

    @staticmethod
    async def _event(session: AsyncSession, job_id: uuid.UUID, etype: str, key: str,
                     payload: dict[str, Any], agent: str) -> None:
        await EventRepository(session).append(job_id, [EventRow(etype, key, payload, agent)])

    @staticmethod
    async def _guarded_finish(runs: AgentRunRepository, execution: Execution,
                              status: AgentRunStatus, outcome: RunOutcome) -> None:
        ok = await runs.finish(
            execution.run_id, lease_token=execution.lease_token, status=status,
            duration_ms=outcome.duration_ms, retry_count=outcome.retry_count,
            token_usage=outcome.token_usage, output_summary=dict(outcome.output_summary),
            error=outcome.error)
        if not ok:
            raise ExecutionSupersededError()

    # ------------------------------------------------------------ protocol

    async def start(self, *, job_id: uuid.UUID, agent: str, scope: str,
                    lease_token: uuid.UUID, lease_seconds: float,
                    input_summary: dict[str, Any], task_id: uuid.UUID | None = None,
                    force: bool = False, reopen: Reopen | None = None,
                    guard: StartGuard | None = None,
                    ) -> Execution | StoredOutcome:
        domain = self._domain(agent)
        if not scope or len(scope) > MAX_SCOPE_CHARS:
            raise ValueError("invalid scope")
        async with self._transaction(READ_COMMITTED) as session:
            runs = AgentRunRepository(session)
            if not await self._lock_parent(runs, domain, job_id, task_id):
                raise AgentError("parent_not_found")
            if guard is not None:
                # BEFORE takeover, reuse or a new run row: a guard error rolls the whole start
                # back, so no run, attempt or event is written (the Critic's stale-view guard)
                await guard(session)
            latest = _latest(await runs.runs_for_scope(job_id, scope), scope)
            if latest is not None and latest.run.status is AgentRunStatus.RUNNING:
                live, expires = await runs.lease_live(latest.run.id)
                if live:
                    raise ExecutionBusyError(_epoch(expires))
                takeovers = await runs.takeover(latest.run.id, new_token=lease_token,
                                                lease_seconds=lease_seconds)
                if takeovers is None:                 # not expired after all (row is locked)
                    raise ExecutionBusyError(_epoch(expires))
                await self._event(session, job_id, AGENT_LEASE_TAKEN,
                                  event_key(job_id, latest.run.execution_key,
                                            f"takeover:{takeovers}"),
                                  {"attempt": latest.attempt}, agent)
                return Execution(latest.run.id, job_id, agent, scope, latest.attempt,
                                 latest.run.execution_key, lease_token, latest.run.task_id,
                                 resumed=True)
            if (latest is not None and latest.run.status is AgentRunStatus.SUCCEEDED
                    and not force):
                stored = await domain.load(session, job_id=job_id, scope=scope,
                                           attempt=latest.attempt, task_id=latest.run.task_id)
                if not (reopen is not None and reopen(stored)):
                    return StoredOutcome(job_id, agent, scope, latest.attempt, stored)
            attempt = (latest.attempt if latest else 0) + 1
            key = execution_key(scope, attempt)
            run_id = await runs.insert(job_id=job_id, task_id=task_id, agent=agent, scope=scope,
                                       key=key, lease_token=lease_token,
                                       lease_seconds=lease_seconds,
                                       input_summary=dict(input_summary),
                                       model_name=self.model_name)
            execution = Execution(run_id, job_id, agent, scope, attempt, key, lease_token,
                                  task_id)
            await domain.on_start(session, execution)
            await self._event(session, job_id, AGENT_STARTED,
                              event_key(job_id, key, "started"),
                              {"agent": agent, "attempt": attempt}, agent)
            return execution

    async def renew(self, execution: Execution, *, lease_seconds: float) -> None:
        async with self._transaction(READ_COMMITTED) as session:
            ok = await AgentRunRepository(session).renew(
                execution.run_id, lease_token=execution.lease_token,
                lease_seconds=lease_seconds)
            if not ok:
                raise ExecutionSupersededError()

    async def complete(self, execution: Execution, outcome: RunOutcome,
                       result: dict[str, Any]) -> None:
        domain = self._domain(execution.agent)

        async def whole_transaction() -> None:
            async with self._transaction(domain.isolation) as session:
                runs = AgentRunRepository(session)
                if not await self._lock_parent(runs, domain, execution.job_id,
                                               execution.task_id):
                    raise ExecutionSupersededError()
                await self._guarded_finish(runs, execution, AgentRunStatus.SUCCEEDED, outcome)
                await domain.apply(session, execution, result)
                await self._event(session, execution.job_id, AGENT_FINISHED,
                                  event_key(execution.job_id, execution.key, "finished"),
                                  {"attempt": execution.attempt, **outcome.output_summary},
                                  execution.agent)

        try:
            if domain.isolation == REPEATABLE_READ:
                await run_with_retry(whole_transaction, attempts=self.retry_attempts,
                                     backoff=self.backoff, sleep=self._sleep)
            else:
                await whole_transaction()
        except (ExecutionSupersededError, ExecutionBusyError):
            raise
        except StoreContentionError as exc:
            await self.fail(execution, dataclasses.replace(outcome, error={
                "code": exc.code, "reason": "serialization_failure", "retryable": True}))
            raise
        except AgentError as exc:
            await self.fail(execution, dataclasses.replace(outcome, error={
                "code": exc.code, "reason": None, "retryable": False}))
            raise

    async def fail(self, execution: Execution, outcome: RunOutcome) -> None:
        domain = self._domain(execution.agent)
        async with self._transaction(READ_COMMITTED) as session:
            runs = AgentRunRepository(session)
            if not await self._lock_parent(runs, domain, execution.job_id, execution.task_id):
                raise ExecutionSupersededError()
            await self._guarded_finish(runs, execution, AgentRunStatus.FAILED, outcome)
            await self._event(session, execution.job_id, AGENT_FAILED,
                              event_key(execution.job_id, execution.key, "finished"),
                              {"attempt": execution.attempt, "error": outcome.error},
                              execution.agent)


# ====================================================================== Writer (DB side)

WRITER_SCOPE = re.compile(r"^writer:v(?P<version>[1-9][0-9]{0,3})$")
CONTENT_FORMAT = "proofloom.report.v1"


def writer_version(scope: str) -> int:
    m = WRITER_SCOPE.match(scope)
    if m is None:
        raise ValueError("invalid writer scope")
    return int(m["version"])


@dataclass(frozen=True, slots=True)
class CitedEvidence:
    """What the Writer's in-memory synthesis expects a job-wide ref to resolve to."""

    evidence_id: uuid.UUID
    task_id: uuid.UUID
    passage_hash: str


@dataclass(frozen=True, slots=True)
class WriterCommit:
    """The Writer's result, persisted by ``WriterDomain`` as revision ``version``."""

    version: int
    draft: Draft
    cited: Mapping[str, CitedEvidence]          # job-wide ref (T{t}-E{n}) → expected evidence
    # The binding components (plan / scope / planned P, ``agents.binding.current``) captured
    # from the Writer's load snapshot. The finish recomputes them from LOCKING reads and
    # refuses (``stale_scope`` / ``stale_plan`` / ``stale_planned`` / ``stale_synthesis``) on
    # any difference. ``writer.run`` always sets it; only a commit constructed directly (tests)
    # leaves it None, and then the finish binds the revision to the locked state it reads.
    binding: Mapping[str, Any] | None = None
    provenance: Mapping[str, Any] | None = None   # audit-only Writer process provenance (Q7)
    # P1: evidence id → (domain, value) of every Critic-feedback disclosure rendered into the
    # Limitations; re-checked against the citation snapshot and the stored passage at finish.
    feedback: Mapping[uuid.UUID, tuple[tuple[str, str], ...]] | None = None


WRITER_RESULT_KEY = "commit"
BeforeSourceLock = Callable[[AsyncSession], Awaitable[None]]


async def _locked_binding(session: AsyncSession, job_id: uuid.UUID,
                          commit: WriterCommit) -> dict[str, Any]:
    """Writer in-flight protection: recompute the binding components from LOCKING reads (the
    job row is already locked; the job's tasks ``FOR SHARE`` by id, lock order step 2) and
    compare them with the ones captured at load. A change refuses the commit with a fixed
    code; nothing is written (the whole transaction rolls back)."""
    from proofloom.agents import binding as b  # (import cycle: planner)
    repo = BindingRepository(session)
    inputs = await repo.job_inputs(job_id)
    tasks = await repo.tasks(job_id, lock=True)
    now = b.current(inputs, tasks)
    old = commit.binding
    if old is not None:
        if old.get("scope") != now["scope"]:
            raise AgentError("stale_scope")
        if old.get("plan") != now["plan"]:
            raise AgentError("stale_plan")
        if old.get("planned") != now["planned"]:
            reason = b.compare({"scope": now["scope"], "plan": now["plan"],
                                "planned": old.get("planned") or {}}, now)
            raise AgentError("stale_synthesis" if reason == b.SYNTHESIS_CHANGED
                             else "stale_planned")
    if b.unavailable(now):
        raise AgentError("binding_unavailable")
    return now


def _check_feedback(commit: WriterCommit, snapshots: Mapping[str, CitationSnapshot],
                    rows: Mapping[uuid.UUID, Mapping[str, Any]]) -> None:
    """P1: every rendered feedback disclosure names a CITED evidence row of this revision with
    its snapshot domain, and a value its stored passage actually states."""
    if not commit.feedback:
        return
    from proofloom.agents import measures  # (import cycle: grounding)
    by_evidence = {snap.evidence_id: snap for snap in snapshots.values()}
    for eid, pairs in commit.feedback.items():
        snap, row = by_evidence.get(eid), rows.get(eid)
        if snap is None or row is None:
            raise AgentError("feedback_inconsistent")
        stated = measures.figures(str(row["passage"]), source=True)
        for domain, value in pairs:
            if snap.domain != domain or not (measures.figures(value, source=False) & stated):
                raise AgentError("feedback_inconsistent")


class WriterDomain:
    """v6 §3.2 steps 3-7, inside the store's REPEATABLE READ finish transaction (steps 1-2 are
    the store's parent lock and guarded lease UPDATE).

    ``before_source_lock(session)`` is a test hook (barrier) between steps 3 and 4, inside the
    transaction.
    """

    parent = PARENT_JOB
    isolation = REPEATABLE_READ

    def __init__(self, *, before_source_lock: BeforeSourceLock | None = None) -> None:
        self.before_source_lock = before_source_lock

    async def on_start(self, session: AsyncSession, execution: Execution) -> None:
        return None

    async def load(self, session: AsyncSession, *, job_id: uuid.UUID, scope: str,
                   attempt: int, task_id: uuid.UUID | None) -> dict[str, Any]:
        version = writer_version(scope)
        ref = await ReportRepository(session).revision_ref(job_id, version)
        if ref is None:
            raise AgentError("stored_result_missing")
        return {"report_id": str(ref[0]), "revision_id": str(ref[1]), "version": version}

    async def apply(self, session: AsyncSession, execution: Execution,
                    result: Mapping[str, Any]) -> None:
        commit = result.get(WRITER_RESULT_KEY)
        if not isinstance(commit, WriterCommit):
            raise AgentError("invalid_result")
        if writer_version(execution.scope) != commit.version:
            raise AgentError("version_conflict")
        repo = ReportRepository(session)
        components = await _locked_binding(session, execution.job_id, commit)
        used = list(dict.fromkeys(cited_refs(commit.draft)))
        if any(ref not in commit.cited for ref in used):
            raise RefError()
        ids = sorted({commit.cited[ref].evidence_id for ref in used})

        # 3. cited evidence FOR KEY SHARE (ordered by id); source ids ONLY from these rows
        locked = await repo.lock_cited_evidence(ids)
        if len(locked) != len(ids):
            raise RefError()                          # missing evidence: the synthesis is stale
        source_ids = sorted({source_id for _, source_id in locked})
        if self.before_source_lock is not None:
            await self.before_source_lock(session)

        # 4. their sources FOR SHARE, ordered by url_hash COLLATE "C"
        if len(await repo.lock_sources(source_ids)) != len(source_ids):
            raise RefError()

        # 5. the data read (stable: rows locked, snapshot fixed)
        by_id: dict[uuid.UUID, dict[str, Any]] = {}
        for row in await repo.citation_rows(ids):
            if row["evidence_id"] in by_id:
                raise RefError()
            by_id[row["evidence_id"]] = row
        if set(by_id) != set(ids):
            raise RefError()

        # 6. ownership and integrity
        snapshots: dict[str, CitationSnapshot] = {}
        for ref in used:
            expected = commit.cited[ref]
            row = by_id[expected.evidence_id]
            if row["job_id"] != execution.job_id or row["task_id"] != expected.task_id:
                raise ForeignRefError()
            if (row["passage_hash"] != expected.passage_hash
                    or passage_hash(row["passage"]) != row["passage_hash"]):
                raise EvidenceIntegrityError()
            snapshots[ref] = CitationSnapshot.from_row(row)

        _check_feedback(commit, snapshots, by_id)

        # 7. snapshot, render, persist
        from proofloom.agents import binding as binding_mod  # (import cycle: planner)
        markdown = render_markdown(commit.draft, snapshots)
        content = {"format": CONTENT_FORMAT, "draft": draft_to_json(commit.draft),
                   "citations": {ref: snap.to_json() for ref, snap in snapshots.items()},
                   "binding": binding_mod.revision_binding(components, commit.provenance)}
        report = await repo.report_for_job(execution.job_id)
        if report is None:
            if commit.version != 1:
                raise AgentError("version_conflict")
            report_id = await repo.insert_report(job_id=execution.job_id,
                                                 title=normalise_inline(commit.draft.title))
        else:
            if report.current_version + 1 != commit.version:
                raise AgentError("version_conflict")
            report_id = report.id
        revision_id = await repo.insert_revision(report_id=report_id, version=commit.version,
                                                 content=content, markdown=markdown)
        for section, sentence in claim_sentences(commit.draft):
            evidence = list(dict.fromkeys(commit.cited[r].evidence_id for r in sentence.refs))
            claim_id = await repo.insert_claim(job_id=execution.job_id, report_id=report_id,
                                               revision_id=revision_id, section=section,
                                               claim_text=normalise_inline(sentence.text))
            await repo.insert_claim_evidence(job_id=execution.job_id, claim_id=claim_id,
                                             evidence_ids=evidence)
        await repo.set_current_version(report_id, commit.version)
