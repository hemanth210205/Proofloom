"""Planner agent (plan v6 §8): research topic → 2–5 focused research questions, each with up to
``queries_per_question`` validated search queries.

    result = await run(PlannerInput(job_id=..., topic=...), deps=PlannerDeps(...))
    tasks  = await materialize_plan(session_factory, job_id)     # after plan approval (4.7)

Pipeline
    1. ``build_messages`` (prompt ``PROMPT_VERSION``) and the per-settings output schema
       (``draft_schema``: question/query text only; the LLM never emits keys).
    2. Pre-flight context budget over the exact final messages (``budget.require_fit``):
       no fit → ``input_too_large`` with zero provider calls.
    3. ONE ``LLMService.generate_structured`` call, under the execution lease
       (``AgentRunRecorder``: scope ``planner``, attempt k; stored result reused unless
       ``force``).
    4. Deterministic post-processing (``build_plan``): ``normalise_inline``; questions that are
       empty, too long or unusable as a search query are dropped; normalized-exact
       (case-folded) dedup; at most ``max_questions``; queries through the search layer's
       ``normalize_query`` (invalid → dropped), case-folded dedup, at most
       ``queries_per_question``; keys ``RQ-001`` … in order. Fewer than ``min_questions``
       left → ``PlanTooSmallError`` (run failed, ``plan_too_small``).
    5. Persisted by ``PlannerDomain`` in the finish transaction: ``research_jobs.plan`` (with
       ``plan.attempt = k``); ``research_jobs.plan_attempts = k`` is set at start.

Re-planning (``force``) and ``materialize_plan`` are allowed only while every task of the job
is ``pending`` with no ``task_sources`` links; otherwise ``PlanLockedError`` (checked under the
job lock + task row locks, at start — before any LLM call — and again at finish).

Summaries and events carry counts, the prompt version and budget numbers only: never the topic,
questions or queries (plan v6 §4, privacy).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.budget import require_fit
from proofloom.agents.errors import AgentError, PlanError, PlanLockedError, PlanTooSmallError
from proofloom.agents.prompts.planner import PROMPT_VERSION, PlannerPromptLimits, build_messages
from proofloom.agents.recorder import AgentRunRecorder, RunContext
from proofloom.agents.sql_store import PARENT_JOB, READ_COMMITTED
from proofloom.agents.store import Execution
from proofloom.core.config import Settings
from proofloom.database.repositories.plans import PlanRepository, PlanTask
from proofloom.llm.service import LLMService
from proofloom.search.errors import SearchQueryError
from proofloom.search.normalize import normalize_query
from proofloom.tools.text import normalise_inline

AGENT = "planner"
SCOPE = "planner"
PLAN_FORMAT = "proofloom.plan.v1"
RESULT_KEY = "plan"
QUESTION_KEY = re.compile(r"^RQ-(?P<n>[0-9]{3})$")


def question_key(position: int) -> str:
    """1-based position → ``RQ-001`` … ``RQ-999``."""
    if not 1 <= position <= 999:
        raise ValueError("question position out of range")
    return f"RQ-{position:03d}"


def dedup_key(text: str) -> str:
    """Normalized-exact identity of a question or query (no near-duplicate merging)."""
    return normalise_inline(text).casefold()


# ====================================================================== limits and schemas


@dataclass(frozen=True, slots=True)
class PlanLimits:
    min_questions: int
    max_questions: int
    max_question_chars: int
    queries_per_question: int
    max_query_chars: int

    @classmethod
    def from_settings(cls, settings: Settings) -> PlanLimits:
        a = settings.agents
        return cls(a.min_questions, a.max_questions, a.max_question_chars,
                   a.queries_per_question, settings.search.max_query_chars)

    def prompt(self) -> PlannerPromptLimits:
        return PlannerPromptLimits(self.min_questions, self.max_questions,
                                   self.max_question_chars, self.queries_per_question)


@lru_cache(maxsize=16)
def draft_schema(limits: PlanLimits) -> type[BaseModel]:
    """The LLM output schema for these limits: ``{"questions": [{"question", "queries"}]}``.
    The bounds are part of the JSON schema (and the grammar); post-processing re-enforces them
    after normalization."""
    strict = ConfigDict(extra="forbid")
    query = Annotated[str, Field(min_length=1, max_length=limits.max_query_chars)]
    draft_question = create_model(
        "PlannerDraftQuestion", __config__=strict,
        question=(str, Field(min_length=1, max_length=limits.max_question_chars)),
        queries=(list[query], Field(max_length=limits.queries_per_question)))
    return create_model(
        "PlannerDraft", __config__=strict,
        questions=(list[draft_question], Field(min_length=limits.min_questions,  # type: ignore[valid-type]
                                               max_length=limits.max_questions)))


class PlannerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: uuid.UUID
    topic: str = Field(min_length=1)
    description: str | None = None


class PlannedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(pattern=QUESTION_KEY.pattern)
    question: str = Field(min_length=1)
    queries: tuple[str, ...] = ()


class Plan(BaseModel):
    """``research_jobs.plan``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["proofloom.plan.v1"] = PLAN_FORMAT
    prompt_version: str = Field(min_length=1, max_length=64)
    attempt: int = Field(ge=1)
    questions: tuple[PlannedQuestion, ...]

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(frozen=True, slots=True)
class PlanStats:
    proposed_questions: int = 0
    dropped_empty: int = 0
    dropped_too_long: int = 0
    dropped_invalid: int = 0
    dropped_duplicate: int = 0
    dropped_over_limit: int = 0
    proposed_queries: int = 0
    queries_invalid: int = 0
    queries_duplicate: int = 0
    queries_over_limit: int = 0

    def as_summary(self) -> dict[str, int]:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


# ====================================================================== post-processing


def _valid_query(text: str, limits: PlanLimits) -> str | None:
    try:
        return normalize_query(text, max_chars=limits.max_query_chars)
    except SearchQueryError:
        return None


def build_plan(draft: BaseModel, *, attempt: int, limits: PlanLimits,
               prompt_version: str = PROMPT_VERSION) -> tuple[Plan, PlanStats]:
    """Deterministic: the same draft always yields the same plan (keys by order)."""
    questions: list[PlannedQuestion] = []
    seen: set[str] = set()
    c = dict.fromkeys(PlanStats.__dataclass_fields__, 0)
    for item in getattr(draft, "questions", ()):
        c["proposed_questions"] += 1
        text = normalise_inline(item.question)
        if not text:
            c["dropped_empty"] += 1
            continue
        if len(text) > limits.max_question_chars:
            c["dropped_too_long"] += 1
            continue
        if _valid_query(text, limits) != text:      # the researcher's fallback query
            c["dropped_invalid"] += 1
            continue
        ident = dedup_key(text)
        if ident in seen:
            c["dropped_duplicate"] += 1
            continue
        if len(questions) == limits.max_questions:
            c["dropped_over_limit"] += 1
            continue
        seen.add(ident)
        queries: list[str] = []
        seen_q: set[str] = set()
        for raw in item.queries:
            c["proposed_queries"] += 1
            query = _valid_query(raw, limits)
            if query is None:
                c["queries_invalid"] += 1
                continue
            if dedup_key(query) in seen_q:
                c["queries_duplicate"] += 1
                continue
            if len(queries) == limits.queries_per_question:
                c["queries_over_limit"] += 1
                continue
            seen_q.add(dedup_key(query))
            queries.append(query)
        questions.append(PlannedQuestion(key=question_key(len(questions) + 1), question=text,
                                         queries=tuple(queries)))
    if len(questions) < limits.min_questions:
        raise PlanTooSmallError()
    return (Plan(prompt_version=prompt_version, attempt=attempt, questions=tuple(questions)),
            PlanStats(**c))


def validate_plan(value: Mapping[str, Any] | Plan, *, limits: PlanLimits | None = None,
                  attempt: int | None = None) -> Plan:
    """Check a plan (new or stored). Structural rules always: format, keys ``RQ-001`` … in
    order, normalized non-empty questions, normalized-exact unique questions and queries,
    queries already in their sent form. With ``limits`` (when WRITING a plan), also the
    configured counts and lengths. With ``attempt``, ``plan.attempt`` must equal it."""
    try:
        plan = value if isinstance(value, Plan) else Plan.model_validate(dict(value))
    except ValidationError:
        raise PlanError() from None
    if attempt is not None and plan.attempt != attempt:
        raise PlanError()
    if not plan.questions:
        raise PlanError()
    seen: set[str] = set()
    for position, q in enumerate(plan.questions, start=1):
        if q.key != question_key(position) or normalise_inline(q.question) != q.question:
            raise PlanError()
        if dedup_key(q.question) in seen:
            raise PlanError()
        seen.add(dedup_key(q.question))
        if len({dedup_key(x) for x in q.queries}) != len(q.queries):
            raise PlanError()
        if limits is not None:
            if len(q.question) > limits.max_question_chars:
                raise PlanError()
            if _valid_query(q.question, limits) != q.question:
                raise PlanError()
            if len(q.queries) > limits.queries_per_question:
                raise PlanError()
            if any(_valid_query(x, limits) != x for x in q.queries):
                raise PlanError()
    if limits is not None and not (
            limits.min_questions <= len(plan.questions) <= limits.max_questions):
        raise PlanError()
    return plan


# ====================================================================== persistence


def _ensure_unlocked(tasks: Sequence[PlanTask]) -> None:
    if any(not t.untouched for t in tasks):
        raise PlanLockedError()


class PlannerDomain:
    """``SqlAgentStore`` domain for the planner (plan v6 §4): parent = the job row, READ
    COMMITTED. Stored result = ``research_jobs.plan`` (``plan.attempt = k``)."""

    parent = PARENT_JOB
    isolation = READ_COMMITTED

    def __init__(self, limits: PlanLimits) -> None:
        self.limits = limits

    async def on_start(self, session: AsyncSession, execution: Execution) -> None:
        repo = PlanRepository(session)
        _ensure_unlocked(await repo.tasks_for_job(execution.job_id))   # before any LLM call
        await repo.set_plan_attempts(execution.job_id, execution.attempt)

    async def load(self, session: AsyncSession, *, job_id: uuid.UUID, scope: str,
                   attempt: int, task_id: uuid.UUID | None) -> dict[str, Any]:
        stored = await PlanRepository(session).get_plan(job_id)
        if stored is None:
            raise AgentError("stored_result_missing")
        try:
            plan = validate_plan(stored, attempt=attempt)
        except PlanError:
            raise AgentError("stored_result_missing") from None
        return {RESULT_KEY: plan.to_json()}

    async def apply(self, session: AsyncSession, execution: Execution,
                    result: Mapping[str, Any]) -> None:
        raw = result.get(RESULT_KEY)
        if not isinstance(raw, Mapping):
            raise AgentError("invalid_result")
        plan = validate_plan(raw, limits=self.limits, attempt=execution.attempt)
        repo = PlanRepository(session)
        _ensure_unlocked(await repo.tasks_for_job(execution.job_id))
        previous = await repo.get_plan(execution.job_id)
        await repo.set_plan(execution.job_id, plan.to_json())
        if previous != plan.to_json():
            # a re-plan invalidates an approval bound to the old plan (P7): withdraw it in
            # THIS transaction (job and tasks already locked), atomically with the change
            from proofloom.agents.approval import withdraw_if_invalid
            await withdraw_if_invalid(session, execution.job_id)


@dataclass(frozen=True, slots=True)
class MaterializedTask:
    key: str
    task_id: uuid.UUID
    question: str


async def materialize_plan(session_factory: async_sessionmaker[AsyncSession],
                           job_id: uuid.UUID) -> tuple[MaterializedTask, ...]:
    """Create one pending ``research_tasks`` row (iteration 0) per planned question, in ONE
    short READ COMMITTED transaction. Idempotent: if the job's iteration-0 tasks already equal
    the plan (keys and questions), they are returned unchanged. A different plan replaces the
    tasks only while every task is pending with no links; otherwise ``PlanLockedError`` and
    nothing changes."""
    async with session_factory() as session, session.begin():
        await session.connection(execution_options={"isolation_level": READ_COMMITTED})
        repo = PlanRepository(session)
        found, stored = await repo.lock_job(job_id)
        if not found:
            raise AgentError("parent_not_found")
        if stored is None:
            raise AgentError("plan_missing")
        plan = validate_plan(stored)
        wanted = [(q.key, q.question) for q in plan.questions]
        tasks = await repo.tasks_for_job(job_id)
        current = sorted((t.question_key, t.question, t.id) for t in tasks if t.iteration == 0)
        if [(k, q) for k, q, _ in current] == sorted(wanted):
            ids = {k: i for k, _, i in current}
            return tuple(MaterializedTask(k, ids[k], q) for k, q in wanted)
        _ensure_unlocked(tasks)
        await repo.delete_tasks([t.id for t in tasks])
        ids = await repo.insert_tasks(job_id, wanted)
        if set(ids) != {k for k, _ in wanted}:
            raise AgentError("materialize_failed")
        return tuple(MaterializedTask(k, ids[k], q) for k, q in wanted)


# ====================================================================== agent


@dataclass(frozen=True, slots=True)
class PlannerDeps:
    llm: LLMService
    recorder: AgentRunRecorder
    settings: Settings


@dataclass(frozen=True, slots=True)
class PlannerResult:
    plan: Plan
    attempt: int
    reused: bool                       # the stored plan was returned, no LLM call
    resumed: bool = False


async def run(inp: PlannerInput, *, deps: PlannerDeps, force: bool = False) -> PlannerResult:
    topic = normalise_inline(inp.topic)
    if not topic:
        raise AgentError("empty_topic")                 # before any run is recorded
    description = normalise_inline(inp.description) if inp.description else None
    limits = PlanLimits.from_settings(deps.settings)
    agents, llm_settings = deps.settings.agents, deps.settings.llm
    schema = draft_schema(limits)
    messages = build_messages(topic, description or None, limits.prompt())
    cap = agents.planner_max_output_tokens

    async def body(ctx: RunContext) -> dict[str, Any]:
        budget = require_fit(messages, schema, cap=cap, llm=llm_settings)   # 0 calls if not
        ctx.summary["prompt_version"] = PROMPT_VERSION
        ctx.summary["budget"] = budget.as_summary()
        result = await deps.llm.generate_structured(
            messages, schema, max_output_tokens=cap, temperature=agents.planner_temperature)
        ctx.record_llm(result)
        plan, stats = build_plan(result.value, attempt=ctx.execution.attempt, limits=limits)
        ctx.summary["questions"] = len(plan.questions)
        ctx.summary["queries"] = sum(len(q.queries) for q in plan.questions)
        ctx.summary["stats"] = stats.as_summary()
        return {RESULT_KEY: plan.to_json()}

    recorded = await deps.recorder.run(
        job_id=inp.job_id, agent=AGENT, scope=SCOPE, body=body, force=force,
        input_summary={"prompt_version": PROMPT_VERSION, "topic_chars": len(topic),
                       "description_chars": len(description or "")})
    raw = recorded.result.get(RESULT_KEY)
    if not isinstance(raw, Mapping):
        raise AgentError("stored_result_missing")
    plan = validate_plan(raw, attempt=recorded.attempt)
    return PlannerResult(plan, recorded.attempt, recorded.reused, recorded.resumed)
