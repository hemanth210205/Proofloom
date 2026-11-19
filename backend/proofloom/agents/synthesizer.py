"""Synthesizer agent (plan v6 §3, §4, §8): one finished research task's evidence → findings with
task-local refs, conflicts and gaps.

    result = await run(SynthesizerInput(owner_id=..., job_id=..., task_id=...), deps=...)

Pipeline
    1. One short read transaction (``SynthesizerStore.load``): the task, scoped to its owner
       and checked against the stated job; its Stage 5 state (finished execution ``m``); its
       OWN evidence (job AND task), in the deterministic order of
       ``repositories.synthesis.evidence_for_task``.
    2. Under the execution lease (``AgentRunRecorder``), scope ``synth:{task}:x{m}``, parent =
       the task row. A stored synthesis for ``m`` is reused unless ``force`` or it is not
       ``execution_eligible`` (an older prompt version, e.g. ``synthesizer.v1``): then the
       store's ``reopen`` starts attempt k + 1 over the SAME evidence (no Stage 5 rerun, so
       ``evidence_cited`` does not apply), which replaces the stored synthesis. The old
       ``agent_runs`` row and earlier report revisions are untouched. A succeeded run whose
       stored synthesis is ABSENT is reopened the same way (recovery; the superseded archive,
       if any, is kept); one whose synthesis is present but corrupt or inconsistent is
       refused as ``stored_synthesis_invalid`` (``force`` regenerates it explicitly).
    3. Screening (``agents.screening.instruction_like``): passages that instruct the model
       (prompt injection) are QUARANTINED before anything else, so they never reach the
       prompt and do not consume ``synth_max_evidence`` slots; only their count is recorded
       (``evidence_quarantined``). No evidence left (none loaded, or all quarantined) → NO
       LLM call: an empty synthesis with ``no_evidence = true``.
       Otherwise the first ``synth_max_evidence`` remaining passages are packed
       (``budget.pack``: the longest fitting prefix of whole passages, the drops recorded;
       nothing fits → ``input_too_large`` with zero provider calls). Refs ``E1..En`` are
       issued contiguously in that packed order (``TaskRefMap``) and the per-call schema
       restricts every ref to exactly those values (``ref_literal``), so a fabricated ref
       fails schema validation inside ``LLMService`` (its correction path).
    4. ONE ``generate_structured`` call, then deterministic post-processing
       (``build_synthesis``): text normalized; refs de-duplicated in order; only refs that
       were issued survive; normalized-exact duplicates dropped. DROPPED and counted, never
       converted into a gap or conflict (Phase 4.8 correction): a finding with no ref, a
       conflict with fewer than two distinct refs, any item whose text is
       ``instruction_like``, and any item not grounded (``agents.grounding``) — a finding's
       figures and digit tokens must occur in its CITED passages with the same sentence
       polarity, a conflict's in its cited passages, a gap's in the packed passages or the
       question. The question never authorises a finding or conflict. A quarantined
       passage never receives a ref (checked before the call).
    5. ``SynthesizerDomain`` (finish transaction, task row locked): the task must still be
       finished at execution ``m`` (else ``stale_synthesis``), every ref must resolve to
       evidence of THIS job and task (else ``RefError`` / ``ForeignRefError``), then the
       synthesis is stored in ``research_tasks.result_summary["synthesis"]`` with
       ``for_execution = m`` and the ref map.

Summaries and events carry counts, refs and the prompt version only: never question, passage
or model text.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents.budget import pack
from proofloom.agents.errors import AgentError, RefError
from proofloom.agents.grounding import Source, source, supported
from proofloom.agents.planner import dedup_key
from proofloom.agents.prompts.synthesizer import PROMPT_VERSION, PromptEvidence, build_messages
from proofloom.agents.recorder import AgentRunRecorder, RunContext
from proofloom.agents.refs import LOCAL_REF, TaskRefMap, ref_literal
from proofloom.agents.screening import instruction_like
from proofloom.agents.sql_store import PARENT_TASK, READ_COMMITTED
from proofloom.agents.store import Execution
from proofloom.core.config import Settings
from proofloom.database.repositories.research import ResearchRepository
from proofloom.database.repositories.synthesis import (
    EvidenceItem,
    SynthesisRepository,
    TaskState,
)
from proofloom.llm.service import LLMService
from proofloom.llm.types import ChatMessage
from proofloom.tools.text import normalise_inline

AGENT = "synthesizer"
SYNTHESIS_FORMAT = "proofloom.synthesis.v1"
RESULT_KEY = "synthesis"
# Older-prompt syntheses replaced for execution eligibility are kept here, oldest first, for
# historical inspection only (never read by an execution). Bounded; same JSONB, no schema.
SUPERSEDED_KEY = "synthesis_superseded"
MAX_SUPERSEDED = 8
# Output bounds (part of the per-call schema, so also of the grammar). Not v6 settings: fixed
# structural caps that keep one call's output finite.
MAX_FINDINGS = 12
MAX_CONFLICTS = 6
MAX_GAPS = 8
MAX_STATEMENT_CHARS = 600
SYNTH_SCOPE = re.compile(r"^synth:(?P<task>[0-9a-f-]{36}):x(?P<m>[1-9][0-9]{0,5})$")


def synth_scope(task_id: uuid.UUID, execution: int) -> str:
    if execution < 1:
        raise ValueError("execution must be >= 1")
    return f"synth:{task_id}:x{execution}"


def scope_execution(scope: str, task_id: uuid.UUID | None) -> int:
    m = SYNTH_SCOPE.match(scope)
    if m is None or task_id is None or m["task"] != str(task_id):
        raise AgentError("invalid_scope")
    return int(m["m"])


# ====================================================================== schemas


class SynthesizerInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: uuid.UUID
    job_id: uuid.UUID
    task_id: uuid.UUID


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    statement: str = Field(min_length=1)
    refs: tuple[str, ...] = Field(min_length=1)


class Conflict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = Field(min_length=1)
    refs: tuple[str, ...] = Field(min_length=2)


class Synthesis(BaseModel):
    """``research_tasks.result_summary["synthesis"]``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["proofloom.synthesis.v1"] = SYNTHESIS_FORMAT
    prompt_version: str = Field(min_length=1, max_length=64)
    for_execution: int = Field(ge=1)
    attempt: int = Field(ge=1)
    refs: dict[str, str]                    # E{n} → evidence UUID (empty iff no_evidence)
    findings: tuple[Finding, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    gaps: tuple[str, ...] = ()
    no_evidence: bool = False
    evidence_available: int = Field(ge=0)
    evidence_packed: int = Field(ge=0)

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def ref_map(self) -> TaskRefMap | None:
        return TaskRefMap.from_json(self.refs) if self.refs else None


@lru_cache(maxsize=64)
def draft_schema(refs: tuple[str, ...]) -> type[BaseModel]:
    """The per-call LLM output schema: refs restricted to exactly ``refs``."""
    strict = ConfigDict(extra="forbid")
    ref = ref_literal(refs)
    text = Annotated[str, Field(min_length=1, max_length=MAX_STATEMENT_CHARS)]
    finding = create_model("SynthDraftFinding", __config__=strict,
                           statement=(text, ...), refs=(list[ref], Field(max_length=len(refs))))
    conflict = create_model("SynthDraftConflict", __config__=strict,
                            description=(text, ...),
                            refs=(list[ref], Field(min_length=2, max_length=len(refs))))
    return create_model(
        "SynthDraft", __config__=strict,
        findings=(list[finding], Field(max_length=MAX_FINDINGS)),  # type: ignore[valid-type]
        conflicts=(list[conflict], Field(max_length=MAX_CONFLICTS)),  # type: ignore[valid-type]
        gaps=(list[text], Field(max_length=MAX_GAPS)))


# ====================================================================== post-processing


@dataclass(frozen=True, slots=True)
class SynthStats:
    proposed_findings: int = 0
    unreferenced_findings: int = 0
    unsupported_findings: int = 0
    proposed_conflicts: int = 0
    underreferenced_conflicts: int = 0
    unsupported_conflicts: int = 0
    unsupported_gaps: int = 0
    instruction_like_output: int = 0
    duplicates: int = 0
    empty: int = 0

    def as_summary(self) -> dict[str, int]:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


@dataclass(frozen=True, slots=True)
class Grounding:
    """What a draft is checked against (``agents.grounding``): the packed passages by ref, and
    the question as CONTEXT for gaps only — it never authorises a finding or conflict."""

    passages: Mapping[str, Source]
    context: tuple[Source, ...] = ()

    @classmethod
    def build(cls, ref_map: TaskRefMap, items: Sequence[EvidenceItem],
              question: str) -> Grounding:
        text = {e.id: e.passage for e in items}
        return cls({ref: source(text[eid]) for ref, eid in ref_map.refs}, (source(question),))

    def finding(self, statement: str, refs: Sequence[str]) -> bool:
        return supported(statement, [self.passages[r] for r in refs], polarity=True)

    def conflict(self, description: str, refs: Sequence[str]) -> bool:
        # Presence only: a conflict contrasts its sides, so its polarity is mixed by nature.
        return supported(description, [self.passages[r] for r in refs], polarity=False)

    def gap(self, text: str) -> bool:
        return supported(text, [*self.passages.values(), *self.context], polarity=False)


def _refs(raw: Sequence[str], issued: frozenset[str]) -> tuple[str, ...]:
    out: list[str] = []
    for ref in raw:
        if ref not in issued:
            raise RefError()                 # defence in depth: the schema already rejects it
        if ref not in out:
            out.append(ref)
    return tuple(out)


def build_synthesis(draft: BaseModel, *, ref_map: TaskRefMap, for_execution: int,
                    attempt: int, evidence_available: int,
                    prompt_version: str = PROMPT_VERSION,
                    grounding: Grounding | None = None) -> tuple[Synthesis, SynthStats]:
    """Deterministic post-processing of one draft. Nothing is ever CONVERTED: a finding without
    refs, a conflict with fewer than two distinct refs, an item whose text instructs
    (``instruction_like``) and — when ``grounding`` is given (``run`` always gives it) — an
    item not grounded in its cited passages are DROPPED and counted, so an unsupported or
    injected value cannot resurface as a gap or conflict. Only the model's own gaps are gaps
    (and they too must be grounded in the packed evidence or the question)."""
    issued = frozenset(ref_map.names)
    c = dict.fromkeys(SynthStats.__dataclass_fields__, 0)
    findings: list[Finding] = []
    conflicts: list[Conflict] = []
    gaps: list[str] = []
    seen: set[str] = set()

    def fresh(text: str) -> bool:
        if dedup_key(text) in seen:
            c["duplicates"] += 1
            return False
        seen.add(dedup_key(text))
        return True

    for item in getattr(draft, "findings", ()):
        c["proposed_findings"] += 1
        text, refs = normalise_inline(item.statement), _refs(item.refs, issued)
        if not text:
            c["empty"] += 1
        elif not refs:
            c["unreferenced_findings"] += 1
        elif instruction_like(text):
            c["instruction_like_output"] += 1
        elif grounding is not None and not grounding.finding(text, refs):
            c["unsupported_findings"] += 1
        elif fresh(text):
            findings.append(Finding(statement=text, refs=refs))
    for item in getattr(draft, "conflicts", ()):
        c["proposed_conflicts"] += 1
        text, refs = normalise_inline(item.description), _refs(item.refs, issued)
        if not text:
            c["empty"] += 1
        elif len(refs) < 2:
            c["underreferenced_conflicts"] += 1
        elif instruction_like(text):
            c["instruction_like_output"] += 1
        elif grounding is not None and not grounding.conflict(text, refs):
            c["unsupported_conflicts"] += 1
        elif fresh(text):
            conflicts.append(Conflict(description=text, refs=refs))
    for raw in getattr(draft, "gaps", ()):
        text = normalise_inline(raw)
        if not text:
            c["empty"] += 1
        elif instruction_like(text):
            c["instruction_like_output"] += 1
        elif grounding is not None and not grounding.gap(text):
            c["unsupported_gaps"] += 1
        elif fresh(text):
            gaps.append(text)
    synthesis = Synthesis(prompt_version=prompt_version, for_execution=for_execution,
                          attempt=attempt, refs=ref_map.to_json(), findings=tuple(findings),
                          conflicts=tuple(conflicts), gaps=tuple(gaps),
                          evidence_available=evidence_available,
                          evidence_packed=len(ref_map.refs))
    return validate_synthesis(synthesis.to_json()), SynthStats(**c)


def execution_eligible(synthesis: Synthesis) -> bool:
    """Historical readability is not execution eligibility. ``validate_synthesis`` accepts
    every stored synthesis (any prompt version), so old results stay inspectable; only one
    produced by the CURRENT prompt (and its evidence screening) may feed a new execution.
    An older one was produced without ``agents.screening`` and may carry an injected
    finding (Phase 4.8)."""
    return synthesis.prompt_version == PROMPT_VERSION


def archive_superseded(summary: Mapping[str, Any], new: Synthesis) -> dict[str, Any]:
    """``result_summary`` to write with ``new``: a stored synthesis of a DIFFERENT prompt
    version is appended to ``SUPERSEDED_KEY`` instead of being overwritten (a same-version
    replacement, e.g. ``force``, keeps the existing overwrite semantics). Stage 5 replaces
    ``result_summary`` wholesale on a rerun, which also drops this archive, as it always did
    for the synthesis itself."""
    out = dict(summary)
    previous = summary.get(RESULT_KEY)
    if isinstance(previous, Mapping) and previous.get("prompt_version") != new.prompt_version:
        kept = summary.get(SUPERSEDED_KEY)
        history = [dict(x) for x in kept if isinstance(x, Mapping)] \
            if isinstance(kept, list) else []
        out[SUPERSEDED_KEY] = [*history, dict(previous)][-MAX_SUPERSEDED:]
    return out


def _outdated(stored: Mapping[str, Any]) -> bool:
    """``reopen`` predicate for the stored run result: regenerate unless it is current."""
    raw = stored.get(RESULT_KEY)
    return not isinstance(raw, Mapping) or raw.get("prompt_version") != PROMPT_VERSION


def empty_synthesis(*, for_execution: int, attempt: int,
                    evidence_available: int = 0) -> Synthesis:
    """No usable evidence: none was loaded, or every passage was quarantined
    (``evidence_available`` > 0, nothing packed)."""
    return Synthesis(prompt_version=PROMPT_VERSION, for_execution=for_execution,
                     attempt=attempt, refs={}, no_evidence=True,
                     evidence_available=evidence_available, evidence_packed=0)


def validate_synthesis(value: Mapping[str, Any], *, for_execution: int | None = None,
                       attempt: int | None = None) -> Synthesis:
    """Structural rules of a (new or stored) synthesis: strict ref map ``E1..En`` of distinct
    UUIDs, empty iff ``no_evidence``; every cited ref issued; findings ≥ 1 ref and conflicts
    ≥ 2 distinct refs; normalized text; ``evidence_packed`` = size of the map."""
    try:
        synthesis = Synthesis.model_validate(dict(value))
        ref_map = synthesis.ref_map()
    except (ValidationError, RefError):
        raise AgentError("invalid_synthesis") from None
    if for_execution is not None and synthesis.for_execution != for_execution:
        raise AgentError("stale_synthesis")
    if attempt is not None and synthesis.attempt != attempt:
        raise AgentError("invalid_synthesis")
    issued = frozenset(ref_map.names) if ref_map else frozenset()
    if synthesis.no_evidence != (ref_map is None) or synthesis.evidence_packed != len(issued):
        raise AgentError("invalid_synthesis")
    if synthesis.no_evidence and (synthesis.findings or synthesis.conflicts):
        raise AgentError("invalid_synthesis")
    if synthesis.evidence_available < synthesis.evidence_packed:
        raise AgentError("invalid_synthesis")
    texts = ([f.statement for f in synthesis.findings]
             + [x.description for x in synthesis.conflicts] + list(synthesis.gaps))
    if any(normalise_inline(t) != t or not t for t in texts):
        raise AgentError("invalid_synthesis")
    for item in (*synthesis.findings, *synthesis.conflicts):
        if len(set(item.refs)) != len(item.refs) or not set(item.refs) <= issued:
            raise AgentError("invalid_synthesis")
        if not all(LOCAL_REF.match(r) for r in item.refs):
            raise AgentError("invalid_synthesis")
    return synthesis


# ====================================================================== persistence


@dataclass(frozen=True, slots=True)
class TaskEvidenceView:
    job_id: uuid.UUID
    task_id: uuid.UUID
    question: str
    state: TaskState
    evidence: tuple[EvidenceItem, ...]


class SynthesizerStore(Protocol):
    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task_id: uuid.UUID) -> TaskEvidenceView: ...


class SqlSynthesizerStore:
    """ONE short READ COMMITTED read transaction (no LLM or network inside)."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task_id: uuid.UUID) -> TaskEvidenceView:
        async with self.session_factory() as session, session.begin():
            await session.connection(execution_options={"isolation_level": READ_COMMITTED})
            task = await ResearchRepository(session).get_task_for_owner(owner_id, task_id)
            if task is None:
                raise AgentError("task_not_found")       # missing or not this owner's
            if task.job_id != job_id:
                raise AgentError("foreign_task")
            repo = SynthesisRepository(session)
            state = await repo.task_state(job_id, task_id)
            if state is None:
                raise AgentError("task_not_found")
            evidence = await repo.evidence_for_task(job_id, task_id)
            return TaskEvidenceView(job_id, task_id, task.question, state, tuple(evidence))


class SynthesizerDomain:
    """``SqlAgentStore`` domain (plan v6 §4): parent = the task row, READ COMMITTED.
    Stored result = ``result_summary["synthesis"]`` for execution ``m`` of the scope."""

    parent = PARENT_TASK
    isolation = READ_COMMITTED

    @staticmethod
    async def _current(session: AsyncSession, execution: Execution | None, *,
                       job_id: uuid.UUID, task_id: uuid.UUID | None,
                       scope: str) -> tuple[SynthesisRepository, TaskState, int]:
        m = scope_execution(scope, task_id)
        repo = SynthesisRepository(session)
        assert task_id is not None
        state = await repo.task_state(job_id, task_id)
        if state is None:
            raise AgentError("task_not_found")
        if not state.finished or state.execution != m:
            raise AgentError("stale_synthesis")      # Stage 5 is (re)running or moved on
        return repo, state, m

    async def on_start(self, session: AsyncSession, execution: Execution) -> None:
        await self._current(session, execution, job_id=execution.job_id,
                            task_id=execution.task_id, scope=execution.scope)

    async def load(self, session: AsyncSession, *, job_id: uuid.UUID, scope: str,
                   attempt: int, task_id: uuid.UUID | None) -> dict[str, Any]:
        _, state, m = await self._current(session, None, job_id=job_id, task_id=task_id,
                                          scope=scope)
        stored = state.result_summary.get(RESULT_KEY)
        if stored is None:
            # The run succeeded but its result is ABSENT (deleted): not reusable. The run's
            # ``reopen`` (``_outdated``) then starts attempt k + 1 over the same persisted
            # evidence, inside this locked start transaction (concurrent starts serialize on
            # the task row and the second sees the new live lease → lease_held).
            return {RESULT_KEY: None}
        if not isinstance(stored, Mapping):
            raise AgentError("stored_synthesis_invalid")
        try:
            synthesis = validate_synthesis(stored, for_execution=m, attempt=attempt)
        except AgentError:
            # PRESENT but corrupt or inconsistent with this run: never overwritten silently
            # (it stays inspectable); ``force`` regenerates it explicitly.
            raise AgentError("stored_synthesis_invalid") from None
        return {RESULT_KEY: synthesis.to_json()}

    async def apply(self, session: AsyncSession, execution: Execution,
                    result: Mapping[str, Any]) -> None:
        raw = result.get(RESULT_KEY)
        if not isinstance(raw, Mapping):
            raise AgentError("invalid_result")
        repo, state, m = await self._current(session, execution, job_id=execution.job_id,
                                             task_id=execution.task_id, scope=execution.scope)
        synthesis = validate_synthesis(raw, for_execution=m, attempt=execution.attempt)
        ref_map = synthesis.ref_map()
        if ref_map is not None:
            ids = [eid for _, eid in ref_map.refs]
            assert execution.task_id is not None
            owned = await repo.owned_evidence(execution.job_id, execution.task_id, ids)
            if owned != set(ids):
                raise RefError()          # gone (Stage 5 rerun) or another job's/task's
        assert execution.task_id is not None
        await repo.set_synthesis(execution.task_id,
                                 archive_superseded(state.result_summary, synthesis),
                                 synthesis.to_json())


# ====================================================================== agent


@dataclass(frozen=True, slots=True)
class SynthesizerDeps:
    llm: LLMService
    recorder: AgentRunRecorder
    store: SynthesizerStore
    settings: Settings


@dataclass(frozen=True, slots=True)
class SynthesizerResult:
    synthesis: Synthesis
    attempt: int
    reused: bool
    resumed: bool = False


def _build(question: str, items: Sequence[EvidenceItem],
           ) -> tuple[list[ChatMessage], type[BaseModel]]:
    refs = TaskRefMap.issue([e.id for e in items])
    evidence = [PromptEvidence(ref, e.passage, e.domain) for (ref, _), e in zip(refs.refs, items,
                                                                                 strict=True)]
    return build_messages(question, evidence), draft_schema(refs.names)


async def run(inp: SynthesizerInput, *, deps: SynthesizerDeps,
              force: bool = False) -> SynthesizerResult:
    view = await deps.store.load(inp.owner_id, inp.job_id, inp.task_id)
    if not view.state.finished or view.state.execution < 1:
        raise AgentError("task_not_finished")                  # before any run is recorded
    m = view.state.execution
    agents, llm_settings = deps.settings.agents, deps.settings.llm
    # Quarantine BEFORE the slot limit, so an injected passage never displaces real evidence.
    flagged = [instruction_like(e.passage) for e in view.evidence]
    screened = [e for e, bad in zip(view.evidence, flagged, strict=True) if not bad]
    quarantined_ids = frozenset(e.id for e, bad in zip(view.evidence, flagged, strict=True)
                                if bad)
    quarantined = len(view.evidence) - len(screened)
    candidates = screened[:agents.synth_max_evidence]

    async def body(ctx: RunContext) -> dict[str, Any]:
        ctx.summary["prompt_version"] = PROMPT_VERSION
        ctx.summary["evidence_available"] = len(view.evidence)
        ctx.summary["evidence_quarantined"] = quarantined
        if not candidates:
            ctx.summary["evidence_packed"] = 0
            return {RESULT_KEY: empty_synthesis(
                for_execution=m, attempt=ctx.execution.attempt,
                evidence_available=len(view.evidence)).to_json()}
        packed = pack(candidates, lambda prefix: _build(view.question, prefix),
                      cap=agents.synthesizer_max_output_tokens, llm=llm_settings,
                      min_items=1, max_items=agents.synth_max_evidence)
        ref_map = TaskRefMap.issue([e.id for e in packed.items])
        if quarantined_ids & {eid for _, eid in ref_map.refs}:
            raise RefError()         # defence in depth: a quarantined passage never gets a ref
        grounding = Grounding.build(ref_map, packed.items, view.question)
        ctx.summary["evidence_packed"] = len(packed.items)
        ctx.summary["evidence_dropped"] = len(packed.dropped) + (
            len(screened) - len(candidates))        # quarantined passages are counted apart
        ctx.summary["budget"] = packed.budget.as_summary()
        result = await deps.llm.generate_structured(
            packed.messages, packed.schema, max_output_tokens=agents.synthesizer_max_output_tokens,
            temperature=agents.synthesizer_temperature)
        ctx.record_llm(result)
        synthesis, stats = build_synthesis(result.value, ref_map=ref_map, for_execution=m,
                                           attempt=ctx.execution.attempt,
                                           evidence_available=len(view.evidence),
                                           grounding=grounding)
        ctx.summary["findings"] = len(synthesis.findings)
        ctx.summary["conflicts"] = len(synthesis.conflicts)
        ctx.summary["gaps"] = len(synthesis.gaps)
        ctx.summary["cited_refs"] = sorted(
            {r for f in synthesis.findings for r in f.refs}
            | {r for x in synthesis.conflicts for r in x.refs}, key=lambda r: int(r[1:]))
        ctx.summary["stats"] = stats.as_summary()
        return {RESULT_KEY: synthesis.to_json()}

    recorded = await deps.recorder.run(
        job_id=inp.job_id, agent=AGENT, scope=synth_scope(inp.task_id, m), body=body,
        task_id=inp.task_id, force=force, reopen=_outdated,
        input_summary={"prompt_version": PROMPT_VERSION, "for_execution": m,
                       "evidence_available": len(view.evidence),
                       "evidence_quarantined": quarantined,
                       "candidates": len(candidates)})
    raw = recorded.result.get(RESULT_KEY)
    if not isinstance(raw, Mapping):
        raise AgentError("stored_result_missing")
    synthesis = validate_synthesis(raw, for_execution=m, attempt=recorded.attempt)
    return SynthesizerResult(synthesis, recorded.attempt, recorded.reused, recorded.resumed)
