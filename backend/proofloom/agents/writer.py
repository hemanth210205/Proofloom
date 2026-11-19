"""Writer agent: prompts and LLM generation (plan v6 §3, §4, §8).

    result = await run(WriterInput(owner_id=..., job_id=...), deps=...)

Persistence is Stage 4.1's, unchanged: the body returns a ``WriterCommit`` and
``SqlAgentStore`` + ``WriterDomain`` persist it in the REPEATABLE READ finish transaction
(evidence ``FOR KEY SHARE`` → sources ``FOR SHARE`` → provenance read → ownership and passage
hash checks → citation snapshot → ``render_markdown`` → report/revision/claims). The References
list and every source detail come ONLY from that persisted snapshot; the model writes neither.

Pipeline
    1. One short read transaction (``WriterStore.load``): the job (owner-scoped), its plan,
       the LATEST task of every planned question (finished, question unchanged), each task's
       synthesis validated against the task's CURRENT Stage 5 execution (stale → refused)
       and required to be ``execution_eligible`` (current Synthesizer prompt version; an older
       one, readable for history but unscreened, → ``synthesis_outdated``),
       the cited evidence's ``(task_id, passage_hash)`` within the job, and the report's
       ``current_version`` (the new revision is v = current_version + 1; scope
       ``writer:v{v}``).
    2. Job-wide refs ``T{t}-E{n}`` (``refs.JobRefMap``; t = the question's plan position),
       exposing only refs cited by synthesis findings.
    3. Call 1, sections: findings are packed in a deterministic round-robin order across
       questions (``budget.pack``: longest fitting prefix, drops recorded; nothing fits →
       ``input_too_large``, zero calls). The per-call schema has exactly one section per
       question and restricts refs to the packed refs; every sentence needs ≥ 1 ref.
    4. ``ctx.renew()`` between the calls (a lost lease stops before call 2).
    5. Call 2, summary: the drafted sentences → title + summary, refs restricted to the refs
       the sections used. Skipped when no sentence survived.
    6. Deterministic post-processing (``build_sections`` / ``build_summary``): text
       normalized; refs de-duplicated; a ref of ANOTHER question is removed from a section
       sentence; a sentence left without refs is dropped (no unsupported claims); duplicate
       sentences dropped. Headings are the planned questions. Limitations = synthesis
       conflicts (+ a notice when findings were omitted for length); open questions =
       unanswered planned questions + synthesis gaps. ``validate_draft`` then checks the
       whole structure before anything is handed to the store.
    No findings at all → no LLM call; a draft listing every question as open.

Summaries carry counts, refs and versions only.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, create_model
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents import binding
from proofloom.agents.approval import read_only_snapshot
from proofloom.agents.budget import pack
from proofloom.agents.errors import AgentError, ForeignRefError, PlanError, RefError
from proofloom.agents.planner import Plan, dedup_key, validate_plan
from proofloom.agents.prompts.writer import (
    PROMPT_VERSION,
    PromptFinding,
    PromptQuestion,
    build_section_messages,
    build_summary_messages,
)
from proofloom.agents.recorder import AgentRunRecorder, RunContext
from proofloom.agents.refs import JOB_REF, JobRefMap, ref_literal
from proofloom.agents.render import Draft, Section, Sentence, cited_refs
from proofloom.agents.sql_store import (
    WRITER_RESULT_KEY,
    CitedEvidence,
    WriterCommit,
)
from proofloom.agents.synthesizer import Synthesis, execution_eligible, validate_synthesis
from proofloom.core.config import Settings
from proofloom.database.repositories.binding import JobInputs, TaskInput
from proofloom.database.repositories.critic import CriticRepository
from proofloom.database.repositories.reports import ReportRepository
from proofloom.database.repositories.synthesis import TaskState
from proofloom.database.repositories.writer import WriterInputRepository
from proofloom.llm.service import LLMService
from proofloom.llm.types import ChatMessage
from proofloom.tools.text import normalise_inline

AGENT = "writer"
# Structural output caps (part of each per-call schema, so of the grammar too).
MAX_TITLE_CHARS = 200
MAX_SENTENCE_CHARS = 400
MAX_REFS_PER_SENTENCE = 6
MAX_SENTENCES_PER_PARAGRAPH = 6
MAX_PARAGRAPHS_PER_SECTION = 3
MAX_SUMMARY_PARAGRAPHS = 2
OMITTED_NOTICE = "Some findings were omitted to fit the model context."
CONFLICT_PREFIX = "Conflicting evidence: "
FEEDBACK_PREFIX = "Conflicting evidence (identified in review): "
MAX_FEEDBACK_NOTES = 6
_PREFIX_UNIT = {"eur": "€", "usd": "$", "gbp": "£"}


def writer_scope(version: int) -> str:
    if not 1 <= version <= 9999:
        raise ValueError("version out of range")
    return f"writer:v{version}"


def ref_position(ref: str) -> int:
    m = JOB_REF.match(ref)
    if m is None:
        raise RefError()
    return int(m.group(1))


# ====================================================================== inputs


class WriterInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: uuid.UUID
    job_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class QuestionContext:
    position: int                       # 1-based position in the approved plan (t)
    key: str
    question: str
    task_id: uuid.UUID
    synthesis: Synthesis


@dataclass(frozen=True, slots=True)
class WriterView:
    job_id: uuid.UUID
    topic: str
    plan: Plan
    current_version: int
    questions: tuple[QuestionContext, ...]
    evidence: Mapping[uuid.UUID, tuple[uuid.UUID, str]]     # evidence → (task, passage_hash)
    # the binding components captured from THIS load snapshot (re-checked at the finish)
    binding: Mapping[str, Any] | None = None
    # P1: structured Critic feedback of the current revision (eligible items only)
    feedback: tuple[Mapping[str, Any], ...] = ()


def job_refs(questions: Sequence[QuestionContext]) -> JobRefMap:
    """``T{t}-E{n}`` for the refs each question's synthesis FINDINGS cite."""
    entries = []
    for q in questions:
        ref_map = q.synthesis.ref_map()
        if ref_map is None:
            continue
        used = {r for f in q.synthesis.findings for r in f.refs}
        entries.append((q.position, q.task_id, ref_map, sorted(used)))
    return JobRefMap.build(entries)


class WriterStore(Protocol):
    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> WriterView: ...


class SqlWriterStore:
    """ONE read-only REPEATABLE READ transaction: every input (and the binding captured from
    it) comes from the same snapshot."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> WriterView:
        async with self.session_factory() as session, session.begin():
            await read_only_snapshot(session)
            repo = WriterInputRepository(session)
            job = await repo.job_for_owner(owner_id, job_id)
            if job is None:
                raise AgentError("job_not_found")          # missing or not this owner's
            if job.plan is None:
                raise AgentError("plan_missing")
            try:
                plan = validate_plan(job.plan)
            except PlanError:
                raise AgentError("invalid_plan") from None
            latest: dict[str, Any] = {}
            all_tasks = await repo.tasks_for_job(job_id)
            for task in all_tasks:                          # iteration DESC per key
                latest.setdefault(task.question_key, task)
            questions: list[QuestionContext] = []
            for position, planned in enumerate(plan.questions, start=1):
                task = latest.get(planned.key)
                if task is None:
                    raise AgentError("task_missing")
                if task.question != planned.question:
                    raise AgentError("task_not_in_plan")
                state = TaskState(task.status, task.result_summary)
                if not state.finished:
                    raise AgentError("task_not_finished")
                stored = task.result_summary.get("synthesis")
                if not isinstance(stored, Mapping):
                    raise AgentError("synthesis_missing")
                synthesis = validate_synthesis(stored, for_execution=state.execution)
                if not execution_eligible(synthesis):
                    # readable but produced by an older prompt without evidence screening:
                    # never feed it to a new revision (the Synthesizer regenerates it).
                    raise AgentError("synthesis_outdated")
                questions.append(QuestionContext(position, planned.key, planned.question,
                                                 task.id, synthesis))
            refs = job_refs(questions)
            evidence = await repo.evidence_hashes(job_id, [e.evidence_id for e in refs.entries])
            for entry in refs.entries:
                found = evidence.get(entry.evidence_id)
                if found is None:
                    raise RefError()
                if found[0] != entry.task_id:
                    raise ForeignRefError()
            report = await ReportRepository(session).report_for_job(job_id)
            components = binding.current(
                JobInputs(job.id, owner_id, job.topic, job.description, job.plan),
                [TaskInput(t.id, t.question_key, t.question, t.iteration,
                           str(getattr(t.status, "value", t.status)), t.result_summary)
                 for t in all_tasks])
            feedback = await _load_feedback(session, repo, job_id, report, components)
            return WriterView(job_id, job.topic, plan,
                              report.current_version if report else 0, tuple(questions),
                              evidence, components, feedback)


async def _load_feedback(session: AsyncSession, repo: WriterInputRepository,
                         job_id: uuid.UUID, report: Any,
                         components: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """P1: the structured feedback of the CURRENT revision's review, only when it is
    trustworthy for this write — a final ``revise``/``unresolved`` review of this job's
    current revision that evaluated exactly the current inputs — and only items whose every
    side resolves to evidence of THIS job and the stated task (no leak between jobs)."""
    if report is None or report.current_version < 1:
        return ()
    revision = await CriticRepository(session).revision(job_id, report.current_version)
    review = revision.critic_review if revision is not None else None
    if not isinstance(review, Mapping) or review.get("final") is not True \
            or review.get("decision") not in ("revise", "unresolved") \
            or review.get("version") != report.current_version:
        return ()
    if review.get("evaluated") != binding.evaluated(components, revision.content):
        return ()                                     # inputs changed since the review
    items = [i for i in review.get("feedback") or () if isinstance(i, Mapping)]
    ids: set[uuid.UUID] = set()
    for item in items:
        for side in item.get("sides") or ():
            try:
                ids.add(uuid.UUID(str(side["evidence_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    owned = await repo.evidence_hashes(job_id, sorted(ids, key=str))
    out = []
    for item in items:
        sides = item.get("sides") or ()
        try:
            ok = len(sides) == 2 and all(
                owned.get(uuid.UUID(str(s["evidence_id"])), (None,))[0]
                == uuid.UUID(str(s["task_id"])) for s in sides)
        except (KeyError, TypeError, ValueError):
            ok = False
        if ok:
            out.append(item)
    return tuple(out)


def _figure(value: str, unit: Any) -> str:
    if unit in _PREFIX_UNIT:
        return f"{_PREFIX_UNIT[unit]}{value}"
    if unit == "%":
        return f"{value}%"
    return f"{value} {unit}" if isinstance(unit, str) and unit else value


def feedback_notes(feedback: Sequence[Mapping[str, Any]], cited: Mapping[str, CitedEvidence],
                   ) -> tuple[list[str], dict[uuid.UUID, tuple[tuple[str, str], ...]], int]:
    """P1 deterministic disclosures: for an ``undisclosed_conflict`` whose BOTH sides are
    cited by this revision, a specific Limitations entry naming both values (with units), the
    period when both sides share it, and the sources' domains — never a winner. A one-sided or
    unknown conflict, or one whose side is not cited here, is NOT rendered (nothing is invented
    and nothing is claimed resolved). Returns (notes, evidence id → (domain, value) pairs for
    the finish check, number skipped)."""
    cited_ids = {c.evidence_id for c in cited.values()}
    notes_out: list[str] = []
    checks: dict[uuid.UUID, list[tuple[str, str]]] = {}
    skipped = 0
    for item in sorted(feedback, key=lambda i: str(i.get("target"))):
        if item.get("code") != "undisclosed_conflict" \
                or item.get("action") != "disclose_in_limitations":
            skipped += 1
            continue
        sides = list(item.get("sides") or ())
        try:
            ids = [uuid.UUID(str(s["evidence_id"])) for s in sides]
            parts = [(_figure(str(s["value"]), s.get("unit")), str(s["domain"]),
                      str(s["value"])) for s in sides]
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if len(ids) != 2 or not all(i in cited_ids for i in ids) \
                or len(notes_out) >= MAX_FEEDBACK_NOTES:
            skipped += 1
            continue
        periods = [s.get("period") for s in sides]
        years = sorted(t[1:] for t in (periods[0] or ()) if isinstance(t, str)
                       and t.startswith("y")) if periods[0] == periods[1] else []
        when = f" in {', '.join(years)}" if years else ""
        text = normalise_inline(
            f"{FEEDBACK_PREFIX}cited sources report different figures for the same "
            f"measure{when}: {parts[0][0]} ({parts[0][1]}) and {parts[1][0]} ({parts[1][1]}). "
            "The evidence does not establish which figure is correct.")
        if text in notes_out:
            continue
        notes_out.append(text)
        for i, (_, domain, value) in zip(ids, parts, strict=True):
            checks.setdefault(i, []).append((domain, value))
    return notes_out, {k: tuple(v) for k, v in checks.items()}, skipped


# ====================================================================== schemas


@lru_cache(maxsize=64)
def _sentence_model(refs: tuple[str, ...]) -> type[BaseModel]:
    ref = ref_literal(refs)
    return create_model(
        "WriterDraftSentence", __config__=ConfigDict(extra="forbid"),
        text=(Annotated[str, Field(min_length=1, max_length=MAX_SENTENCE_CHARS)], ...),
        refs=(list[ref], Field(min_length=1, max_length=MAX_REFS_PER_SENTENCE)))


def _paragraphs(refs: tuple[str, ...], max_paragraphs: int) -> Any:
    sentence = _sentence_model(refs)
    paragraph = Annotated[list[sentence],  # type: ignore[valid-type]
                          Field(min_length=1, max_length=MAX_SENTENCES_PER_PARAGRAPH)]
    return (list[paragraph], Field(max_length=max_paragraphs))  # type: ignore[valid-type]


@lru_cache(maxsize=64)
def sections_schema(n_questions: int, refs: tuple[str, ...]) -> type[BaseModel]:
    """Exactly ``n_questions`` sections, in plan order; refs restricted to ``refs``."""
    section = create_model("WriterDraftSection", __config__=ConfigDict(extra="forbid"),
                           paragraphs=_paragraphs(refs, MAX_PARAGRAPHS_PER_SECTION))
    return create_model(
        "WriterSectionsDraft", __config__=ConfigDict(extra="forbid"),
        sections=(list[section], Field(min_length=n_questions,  # type: ignore[valid-type]
                                       max_length=n_questions)))


@lru_cache(maxsize=64)
def summary_schema(refs: tuple[str, ...]) -> type[BaseModel]:
    return create_model(
        "WriterSummaryDraft", __config__=ConfigDict(extra="forbid"),
        title=(Annotated[str, Field(min_length=1, max_length=MAX_TITLE_CHARS)], ...),
        summary=_paragraphs(refs, MAX_SUMMARY_PARAGRAPHS))


# ====================================================================== post-processing


@dataclass
class WriterStats:
    sentences_proposed: int = 0
    refs_misattributed: int = 0
    sentences_unsupported: int = 0
    sentences_duplicate: int = 0
    sentences_empty: int = 0

    def as_summary(self) -> dict[str, int]:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}


def _clean_paragraphs(paragraphs: Sequence[Sequence[Any]], *, allowed: frozenset[str],
                      position: int | None, seen: set[str],
                      stats: WriterStats) -> tuple[tuple[Sentence, ...], ...]:
    out: list[tuple[Sentence, ...]] = []
    for paragraph in paragraphs:
        kept: list[Sentence] = []
        for raw in paragraph:
            stats.sentences_proposed += 1
            text = normalise_inline(raw.text)
            refs: list[str] = []
            for ref in raw.refs:
                if ref not in allowed:
                    raise RefError()             # defence in depth: the schema rejects it
                if position is not None and ref_position(ref) != position:
                    stats.refs_misattributed += 1
                    continue
                if ref not in refs:
                    refs.append(ref)
            if not text:
                stats.sentences_empty += 1
            elif not refs:
                stats.sentences_unsupported += 1
            elif dedup_key(text) in seen:
                stats.sentences_duplicate += 1
            else:
                seen.add(dedup_key(text))
                kept.append(Sentence(text[:MAX_SENTENCE_CHARS], tuple(refs)))
        if kept:
            out.append(tuple(kept))
    return tuple(out)


def build_sections(draft: BaseModel, questions: Sequence[QuestionContext], *,
                   allowed: frozenset[str], seen: set[str],
                   stats: WriterStats) -> tuple[Section, ...]:
    raw_sections = list(getattr(draft, "sections", ()))
    if len(raw_sections) != len(questions):
        raise AgentError("invalid_draft")
    return tuple(Section(q.question, _clean_paragraphs(s.paragraphs, allowed=allowed,
                                                       position=q.position, seen=seen,
                                                       stats=stats))
                 for q, s in zip(questions, raw_sections, strict=True))


def build_summary(draft: BaseModel, *, allowed: frozenset[str], seen: set[str],
                  stats: WriterStats) -> tuple[str, tuple[tuple[Sentence, ...], ...]]:
    title = normalise_inline(getattr(draft, "title", ""))[:MAX_TITLE_CHARS]
    return title, _clean_paragraphs(getattr(draft, "summary", ()), allowed=allowed,
                                    position=None, seen=seen, stats=stats)


def _unique(items: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = normalise_inline(item)
        if text and dedup_key(text) not in seen:
            seen.add(dedup_key(text))
            out.append(text)
    return tuple(out)


def notes(questions: Sequence[QuestionContext], sections: Sequence[Section], *,
          omitted: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(limitations, open_questions), deterministic, from the syntheses and the sections."""
    limitations = [CONFLICT_PREFIX + c.description for q in questions
                   for c in q.synthesis.conflicts]
    if omitted:
        limitations.append(OMITTED_NOTICE)
    unanswered = [q.question for q, s in zip(questions, sections, strict=True)
                  if not s.paragraphs]
    gaps = [g for q in questions for g in q.synthesis.gaps]
    return _unique(limitations), _unique(unanswered + gaps)


def validate_draft(draft: Draft, *, questions: Sequence[QuestionContext],
                   cited: Mapping[str, CitedEvidence]) -> Draft:
    """The structure handed to ``WriterDomain``: title; one section per planned question,
    headed by it, in order; every sentence normalized, non-empty and citing ≥ 1 known ref; a
    section sentence cites only its own question's refs."""
    def bad() -> AgentError:
        return AgentError("invalid_draft")

    if not draft.title or normalise_inline(draft.title) != draft.title \
            or len(draft.title) > MAX_TITLE_CHARS:
        raise bad()
    if [s.heading for s in draft.sections] != [q.question for q in questions]:
        raise bad()
    groups = [(None, draft.summary)] + [(q.position, s.paragraphs)
                                        for q, s in zip(questions, draft.sections, strict=True)]
    for position, paragraphs in groups:
        for paragraph in paragraphs:
            if not paragraph:
                raise bad()
            for sentence in paragraph:
                if (not sentence.text or normalise_inline(sentence.text) != sentence.text
                        or not sentence.refs or len(set(sentence.refs)) != len(sentence.refs)):
                    raise bad()
                if any(r not in cited for r in sentence.refs):
                    raise RefError()
                if position is not None and any(ref_position(r) != position
                                                for r in sentence.refs):
                    raise bad()
    for text in (*draft.limitations, *draft.open_questions):
        if not text or normalise_inline(text) != text:
            raise bad()
    if set(cited) != set(cited_refs(draft)):
        raise bad()
    return draft


# ====================================================================== agent


@dataclass(frozen=True, slots=True)
class WriterDeps:
    llm: LLMService
    recorder: AgentRunRecorder
    store: WriterStore
    settings: Settings


@dataclass(frozen=True, slots=True)
class WriterResult:
    version: int
    attempt: int
    reused: bool
    draft: Draft | None = None           # the new draft (None when a stored revision returned)
    report_id: uuid.UUID | None = None   # set when the stored revision was returned
    revision_id: uuid.UUID | None = None
    resumed: bool = False


@dataclass(frozen=True, slots=True)
class _Candidate:
    position: int
    refs: tuple[str, ...]
    statement: str


def candidates(questions: Sequence[QuestionContext], refs: JobRefMap) -> list[_Candidate]:
    """Findings as job-ref candidates, round-robin across questions (finding 1 of every
    question, then finding 2, …), so a prefix keeps every question's best findings."""
    local_to_job = {(e.task_id, e.local_ref): e.ref for e in refs.entries}
    per_question = [[_Candidate(q.position, tuple(local_to_job[(q.task_id, r)] for r in f.refs),
                                f.statement) for f in q.synthesis.findings] for q in questions]
    out: list[_Candidate] = []
    for i in range(max((len(p) for p in per_question), default=0)):
        out += [p[i] for p in per_question if i < len(p)]
    return out


def _section_request(topic: str, questions: Sequence[QuestionContext],
                     prefix: Sequence[_Candidate]) -> tuple[list[ChatMessage], type[BaseModel]]:
    prompt = [PromptQuestion(q.position, q.question,
                             tuple(PromptFinding(c.refs, c.statement) for c in prefix
                                   if c.position == q.position)) for q in questions]
    refs = tuple(sorted({r for c in prefix for r in c.refs},
                        key=lambda r: (ref_position(r), int(r.rsplit("E", 1)[1]))))
    return build_section_messages(topic, prompt), sections_schema(len(questions), refs)


def _summary_request(topic: str, prefix: Sequence[tuple[tuple[str, ...], str]],
                     ) -> tuple[list[ChatMessage], type[BaseModel]]:
    refs = tuple(sorted({r for refs, _ in prefix for r in refs},
                        key=lambda r: (ref_position(r), int(r.rsplit("E", 1)[1]))))
    return build_summary_messages(topic, prefix), summary_schema(refs)


async def run(inp: WriterInput, *, deps: WriterDeps, force: bool = False) -> WriterResult:
    view = await deps.store.load(inp.owner_id, inp.job_id)
    version = view.current_version + 1
    refs = job_refs(view.questions)
    cands = candidates(view.questions, refs)
    topic = normalise_inline(view.topic)
    agents, llm_settings = deps.settings.agents, deps.settings.llm
    cap = agents.writer_max_output_tokens
    by_ref = {e.ref: e for e in refs.entries}

    async def body(ctx: RunContext) -> dict[str, Any]:
        stats = WriterStats()
        seen: set[str] = set()
        ctx.summary.update(prompt_version=PROMPT_VERSION, version=version,
                           questions=len(view.questions), findings_available=len(cands))
        sections = tuple(Section(q.question, ()) for q in view.questions)
        dropped = 0
        if cands:
            packed = pack(cands, lambda p: _section_request(topic, view.questions, p),
                          cap=cap, llm=llm_settings, min_items=1)
            dropped = len(packed.dropped)
            allowed = frozenset(r for c in packed.items for r in c.refs)
            ctx.summary["sections_budget"] = packed.budget.as_summary()
            result = await deps.llm.generate_structured(
                packed.messages, packed.schema, max_output_tokens=cap,
                temperature=agents.writer_temperature)
            ctx.record_llm(result)
            sections = build_sections(result.value, view.questions, allowed=allowed,
                                      seen=seen, stats=stats)
        ctx.summary["findings_packed"] = len(cands) - dropped
        ctx.summary["findings_dropped"] = dropped
        drafted = [(s.refs, s.text) for sec in sections for p in sec.paragraphs for s in p]
        title, summary = "", ()
        if drafted:
            await ctx.renew()                       # between LLM calls (plan v6 §4)
            packed2 = pack(drafted, lambda p: _summary_request(topic, p), cap=cap,
                           llm=llm_settings, min_items=1)
            ctx.summary["summary_budget"] = packed2.budget.as_summary()
            result2 = await deps.llm.generate_structured(
                packed2.messages, packed2.schema, max_output_tokens=cap,
                temperature=agents.writer_temperature)
            ctx.record_llm(result2)
            title, summary = build_summary(
                result2.value, allowed=frozenset(r for refs_, _ in packed2.items
                                                 for r in refs_), seen=seen, stats=stats)
        limitations, open_questions = notes(view.questions, sections, omitted=dropped > 0)
        draft = Draft(title=title or topic[:MAX_TITLE_CHARS] or "Research report",
                      summary=summary, sections=sections, limitations=limitations,
                      open_questions=open_questions)
        used = list(dict.fromkeys(cited_refs(draft)))
        cited = {ref: CitedEvidence(by_ref[ref].evidence_id, by_ref[ref].task_id,
                                    view.evidence[by_ref[ref].evidence_id][1])
                 for ref in used}
        extra, checks, skipped = feedback_notes(view.feedback, cited)
        if extra:
            draft = Draft(draft.title, draft.summary, draft.sections,
                          tuple(dict.fromkeys((*draft.limitations, *extra))),
                          draft.open_questions)
        ctx.summary.update(feedback_items=len(view.feedback), feedback_disclosures=len(extra),
                           feedback_skipped=skipped)
        validate_draft(draft, questions=view.questions, cited=cited)
        ctx.summary.update(sentences=sum(len(p) for p in summary)
                           + sum(len(p) for s in sections for p in s.paragraphs),
                           cited_refs=len(used), open_questions=len(open_questions),
                           limitations=len(limitations), stats=stats.as_summary())
        return {WRITER_RESULT_KEY: WriterCommit(
            version=version, draft=draft, cited=cited, binding=view.binding,
            provenance=binding.writer_provenance(prompt_version=PROMPT_VERSION,
                                                 settings=deps.settings),
            feedback=checks or None)}

    recorded = await deps.recorder.run(
        job_id=inp.job_id, agent=AGENT, scope=writer_scope(version), body=body, force=force,
        input_summary={"prompt_version": PROMPT_VERSION, "version": version,
                       "questions": len(view.questions), "findings": len(cands)})
    commit = recorded.result.get(WRITER_RESULT_KEY)
    if isinstance(commit, WriterCommit):
        return WriterResult(commit.version, recorded.attempt, recorded.reused,
                            draft=commit.draft, resumed=recorded.resumed)
    try:
        return WriterResult(int(recorded.result["version"]), recorded.attempt, recorded.reused,
                            report_id=uuid.UUID(str(recorded.result["report_id"])),
                            revision_id=uuid.UUID(str(recorded.result["revision_id"])),
                            resumed=recorded.resumed)
    except (KeyError, TypeError, ValueError):
        raise AgentError("stored_result_missing") from None
