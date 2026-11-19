"""Critic agent (plan v6 §5, §6): deterministic checks + LLM verdicts → issues, score, decision.

    result = await run(CriticInput(owner_id=..., job_id=...), deps=...)

The Critic reviews the report's CURRENT revision v (scope ``critic:v{v}``, parent = the job row,
READ COMMITTED). ``force`` is not allowed: a new review needs a new revision.

Separation of concerns
    * Deterministic checks (``structural_issues``) run on the immutable revision content, its
      citation snapshot, the persisted claims and the cited evidence rows. They never ask the
      model. Numerical evidence conflicts come from two paths (``agents.conflicts``): the
      Synthesizer's flagged conflicts, and an independent detector over claim-aligned
      measurements of the cited evidence (``agents.measures``) that runs even when the
      synthesis lists none. No conflict issue never means the sources agree.
    * The model gives ONE verdict per claim (supported / partially_supported / conflicting /
      unsupported) in batches of ``critic_batch_claims``; claim ids ``C1..Cn`` and verdict
      values are enum-constrained per call. Nothing else comes from the model: issues, the
      score (``decide.metrics``) and the decision (``decide.decide``) are computed.
    * Claims are verified only when no critical structural issue exists (the decision would be
      revise/unresolved regardless); otherwise they stay ``unverified`` (``skipped_critical``).

Failures never approve
    LLM errors, a malformed verdict set (a claim missing or answered twice) or an input that
    cannot fit leave the affected claims ``unverified`` with their ``error`` summary;
    ``unverified_claim`` is a major issue. An LLM error never raises out of the run.

Retry lifecycle (v6 §5)
    Attempt k = 1, 2, … ≤ ``critic_max_attempts``. A stored review with ``final = false`` is
    reopened by the next start (attempt k + 1): verdicts other than ``unverified`` from the
    previous attempt are CARRIED (bound to ``claim_hash = sha256(claim_text)``; a mismatch is
    ``verdict_set_incomplete``), only unverified claims are asked again, and the attempts
    history is appended. ``final`` iff no claim is unverified from a retryable error, or
    k = max.

Persistence (``CriticDomain`` in the finish transaction, job row locked)
    The revision must still be the report's current version (else ``stale_review``); the
    verdict map must cover exactly the revision's claims with matching hashes (else
    ``verdict_set_incomplete``), re-checked against the database. Then: revision
    ``critic_review`` / ``critic_score`` / ``unresolved_issues``; each claim's
    ``verification_status`` / ``confidence_score``; the report state (approve → ``approved``
    + ``approved_version = v``, only if the approval binding still holds from locking reads;
    unresolved → ``unresolved``; revise / retry → ``draft``; a non-approval of v withdraws v's
    approval). The inputs the review evaluated (``Review.evaluated``) must still be current,
    else ``stale_review``.

Approval binding and stale views (``agents.binding``, ``agents.approval``; see ``run``)
    A revision whose binding is missing or no longer matches the current plan, scope, planned
    tasks or cited syntheses is CRITICAL (a new revision is required). Invalid stored
    approvals are withdrawn by a committed reconcile before any gate error; a stale view never
    creates a run or an LLM call (start guard).

Summaries and events carry counts, codes and the decision only.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from proofloom.agents import binding
from proofloom.agents.approval import (
    ApprovalState,
    SqlApprovalStore,
    read_only_snapshot,
    withdraw,
    withdraw_if_invalid,
)
from proofloom.agents.budget import pack
from proofloom.agents.citations import CitationSnapshot, Provenance
from proofloom.agents.conflicts import (
    conflict_evidence_ids,
    conflict_issues,
    coverage,
    feedback_items,
    independent_conflicts,
    scan_known,
    side_state,
)
from proofloom.agents.decide import (
    SEVERITY,
    WEIGHT,
    Decision,
    Issue,
    Severity,
    Verdict,
    decide,
    metrics,
)
from proofloom.agents.errors import AgentError, PlanError
from proofloom.agents.planner import Plan, dedup_key, validate_plan
from proofloom.agents.prompts.critic import (
    PROMPT_VERSION,
    PromptClaim,
    PromptPassage,
    build_messages,
)
from proofloom.agents.recorder import AgentRunRecorder, RunContext
from proofloom.agents.render import Draft, Section, Sentence, claim_sentences
from proofloom.agents.sql_store import CONTENT_FORMAT, PARENT_JOB, READ_COMMITTED
from proofloom.agents.store import Execution, StartGuard
from proofloom.agents.synthesizer import RESULT_KEY as SYNTHESIS_KEY
from proofloom.agents.synthesizer import execution_eligible, validate_synthesis
from proofloom.core.config import Settings
from proofloom.database.models.enums import ReportStatus, VerificationStatus
from proofloom.database.repositories.binding import BindingRepository, JobInputs, TaskInput
from proofloom.database.repositories.critic import ClaimRow, CriticRepository, EvidenceRow
from proofloom.database.repositories.reports import ReportRepository
from proofloom.llm.errors import LLMContextOverflowError, LLMError, error_summary
from proofloom.llm.service import LLMService
from proofloom.llm.types import ChatMessage
from proofloom.tools.evidence import passage_hash
from proofloom.tools.text import normalise_inline

AGENT = "critic"
REVIEW_FORMAT = "proofloom.review.v1"
RESULT_KEY = "review"
MAX_SECTION_SENTENCES = 12        # section_too_long above this (structural cap, minor)
CRITIC_SCOPE = re.compile(r"^critic:v(?P<v>[1-9][0-9]{0,3})$")
SKIPPED = {"code": "skipped_critical", "reason": None, "retryable": False}
VERDICT_INVALID = {"code": "verdict_invalid", "reason": None, "retryable": True}
INFRA_PREFIX = "llm_"     # error_summary codes of LLM/infrastructure failures
ANSWERING = frozenset({Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED, Verdict.UNVERIFIED})
_DIGIT = re.compile(r"\d")
STALE_VIEW = "stale_view"
MAX_VIEW_PASSES = 3               # bounded stale-view retries (no run, attempt or LLM call)
MAX_SUPERSEDED = 8                # earlier final reviews kept in ``Review.superseded``


def critic_scope(version: int) -> str:
    if not 1 <= version <= 9999:
        raise ValueError("version out of range")
    return f"critic:v{version}"


def scope_version(scope: str) -> int:
    m = CRITIC_SCOPE.match(scope)
    if m is None:
        raise AgentError("invalid_scope")
    return int(m["v"])


def claim_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ====================================================================== inputs


class CriticInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    owner_id: uuid.UUID
    job_id: uuid.UUID


@dataclass(frozen=True, slots=True)
class CriticView:
    job_id: uuid.UUID
    plan: Plan
    report_id: uuid.UUID
    revision_id: uuid.UUID
    version: int
    content: Mapping[str, Any]
    claims: tuple[ClaimRow, ...]
    evidence: Mapping[uuid.UUID, EvidenceRow]
    current_review: Mapping[str, Any] | None       # revision v's stored review (attempt k-1)
    previous_issues: tuple[Mapping[str, Any], ...]  # revision v-1's unresolved issues
    # task id → research_tasks.result_summary of every task the revision cites (its stored
    # synthesis carries the conflict metadata, agents.conflicts); ``evidence`` also holds the
    # rows those conflicts refer to, cited or not.
    syntheses: Mapping[uuid.UUID, Mapping[str, Any]] = field(default_factory=dict)
    # binding inputs (D2/P7), from the SAME read-only snapshot: the job's topic, description
    # and plan, and EVERY task of the job; the report's approved version at load time
    inputs: JobInputs | None = None
    tasks: tuple[TaskInput, ...] = ()
    approved_version: int | None = None


def view_components(view: CriticView) -> dict[str, Any]:
    """The binding components of the view's CURRENT inputs (plan, scope, planned P)."""
    return binding.current(view.inputs, view.tasks)


def view_evaluated(view: CriticView) -> dict[str, Any]:
    """What a review of this view evaluates: current plan, scope, P and E."""
    return binding.evaluated(view_components(view), view.content)


def _snapshot_task_ids(content: Mapping[str, Any]) -> set[uuid.UUID]:
    out: set[uuid.UUID] = set()
    citations = content.get("citations")
    if isinstance(citations, Mapping):
        for snap in citations.values():
            try:
                out.add(uuid.UUID(str(snap["task_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def require_current_syntheses(view: CriticView) -> None:
    """Fail closed when the conflict checks cannot see valid, current Synthesizer metadata
    (Phase 4.8). Every task the revision's citation snapshot cites must have, in THIS job:

        a Stage 5 state that is finished                → else ``task_not_finished``
        a stored synthesis                              → else ``synthesis_missing``
        a structurally valid one                        → else ``invalid_synthesis``
        for the task's CURRENT Stage 5 execution        → else ``stale_synthesis``
        from the current prompt (``execution_eligible``) → else ``synthesis_outdated``

    Raised before the run is recorded (no attempt consumed, no review written): unavailable
    conflict metadata is never read as "no conflicts". The codes match the Writer's. The
    driver's Synthesizer stage regenerates an outdated synthesis before the Critic runs.
    Which synthesis the revision was written from is checked separately, by the approval
    binding (``agents.binding``)."""
    for task_id in sorted(_snapshot_task_ids(view.content), key=str):
        summary = view.syntheses.get(task_id)
        if not isinstance(summary, Mapping):
            raise AgentError("synthesis_missing")     # no such task in this job, or no row
        if summary.get("state") != "finished":
            raise AgentError("task_not_finished")
        stored = summary.get(SYNTHESIS_KEY)
        if not isinstance(stored, Mapping):
            raise AgentError("synthesis_missing")
        execution = summary.get("execution")
        try:
            synthesis = validate_synthesis(stored)
        except AgentError:
            raise AgentError("invalid_synthesis") from None
        if (not isinstance(execution, int) or isinstance(execution, bool)
                or synthesis.for_execution != execution):
            raise AgentError("stale_synthesis")
        if not execution_eligible(synthesis):
            raise AgentError("synthesis_outdated")


def _snapshot_evidence_ids(content: Mapping[str, Any]) -> set[uuid.UUID]:
    out: set[uuid.UUID] = set()
    citations = content.get("citations")
    if isinstance(citations, Mapping):
        for snap in citations.values():
            try:
                out.add(uuid.UUID(str(snap["evidence_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    return out


class CriticStore(Protocol):
    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> CriticView: ...

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalState: ...

    def start_guard(self, view: CriticView) -> StartGuard: ...


class SqlCriticStore:
    """``load``: ONE read-only REPEATABLE READ transaction (a consistent snapshot of the job,
    report, revision, claims, evidence and EVERY job task). ``reconcile``: the committed
    approval withdrawal (``agents.approval``). ``start_guard``: the stale-view check run inside
    ``SqlAgentStore.start`` under the job lock."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def reconcile(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> ApprovalState:
        return await SqlApprovalStore(self.session_factory).reconcile(owner_id, job_id)

    def start_guard(self, view: CriticView) -> StartGuard:
        expected = view_evaluated(view)

        async def guard(session: AsyncSession) -> None:
            """Inside ``start``'s transaction, after the job lock and BEFORE takeover, reuse
            or a new run row: the view must still be current, from LOCKING reads (tasks
            ``FOR SHARE`` by id). Otherwise ``stale_view`` rolls the start back."""
            repo = BindingRepository(session)
            inputs = await repo.job_inputs(view.job_id)
            tasks = await repo.tasks(view.job_id, lock=True)
            report = await ReportRepository(session).report_for_job(view.job_id)
            if (report is None or report.current_version != view.version
                    or report.approved_version != view.approved_version):
                raise AgentError(STALE_VIEW)
            if binding.evaluated(binding.current(inputs, tasks), view.content) != expected:
                raise AgentError(STALE_VIEW)

        return guard

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> CriticView:
        async with self.session_factory() as session, session.begin():
            await read_only_snapshot(session)
            brepo = BindingRepository(session)
            job = await brepo.job_inputs(job_id, owner_id)
            if job is None:
                raise AgentError("job_not_found")
            if job.plan is None:
                raise AgentError("plan_missing")
            try:
                plan = validate_plan(job.plan)
            except PlanError:
                raise AgentError("invalid_plan") from None
            report = await ReportRepository(session).report_for_job(job_id)
            if report is None or report.current_version < 1:
                raise AgentError("report_missing")
            repo = CriticRepository(session)
            v = report.current_version
            revision = await repo.revision(job_id, v)
            if revision is None:
                raise AgentError("report_missing")
            claims = await repo.claims(job_id, revision.id)
            ids = sorted({e for c in claims for e in c.evidence_ids}
                         | _snapshot_evidence_ids(revision.content))
            evidence = await repo.evidence(ids)
            all_tasks = await brepo.tasks(job_id, lock=False)
            tasks = sorted(_snapshot_task_ids(revision.content))
            cited = set(tasks)
            syntheses = {t.id: dict(t.result_summary) for t in all_tasks if t.id in cited}
            extra = sorted(conflict_evidence_ids(syntheses) - set(evidence))
            if extra:                          # uncited conflict sides: job/task-scoped only
                evidence = {**evidence, **await repo.owned_evidence(job_id, tasks, extra)}
            previous = await repo.revision(job_id, v - 1) if v > 1 else None
            return CriticView(job_id, plan, report.id, revision.id, v, revision.content,
                              tuple(claims), evidence, revision.critic_review,
                              tuple(previous.unresolved_issues) if previous else (),
                              syntheses, job, tuple(all_tasks), report.approved_version)


# ====================================================================== content parsing


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    refs: list[str]


class _Sec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heading: str
    paragraphs: list[list[_S]]


class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    summary: list[list[_S]]
    sections: list[_Sec]
    limitations: list[str]
    open_questions: list[str]


def _paras(raw: Sequence[Sequence[_S]]) -> tuple[tuple[Sentence, ...], ...]:
    return tuple(tuple(Sentence(s.text, tuple(s.refs)) for s in p) for p in raw)


def parse_content(content: Mapping[str, Any]) -> tuple[Draft, dict[str, CitationSnapshot]]:
    """The revision's draft and citation snapshot; ``AgentError("content_invalid")`` if the
    stored content does not have the Writer's format."""
    try:
        if content.get("format") != CONTENT_FORMAT:
            raise ValueError("format")
        d = _Draft.model_validate(content["draft"])
        raw = content["citations"]
        if not isinstance(raw, Mapping):
            raise ValueError("citations")
        citations = {str(ref): CitationSnapshot.from_json(snap) for ref, snap in raw.items()}
    except (KeyError, TypeError, ValueError, ValidationError):
        raise AgentError("content_invalid") from None
    draft = Draft(d.title, _paras(d.summary),
                  tuple(Section(s.heading, _paras(s.paragraphs)) for s in d.sections),
                  tuple(d.limitations), tuple(d.open_questions))
    return draft, citations


# ====================================================================== deterministic checks


@dataclass
class Structure:
    draft: Draft | None
    citations: dict[str, CitationSnapshot]
    found: list[tuple[str, str]] = field(default_factory=list)     # (code, target)
    ref_of_evidence: dict[uuid.UUID, str] = field(default_factory=dict)
    coverage: dict[str, int] = field(default_factory=dict)          # P8 counters
    coverage_status: str | None = None
    feedback: list[dict[str, Any]] = field(default_factory=list)    # P1 structured feedback

    @property
    def critical(self) -> bool:
        return any(SEVERITY[c] is Severity.CRITICAL for c, _ in self.found)


def structural_issues(view: CriticView) -> Structure:
    try:
        draft, citations = parse_content(view.content)
    except AgentError:
        return Structure(None, {}, [("content_invalid", "report")])
    s = Structure(draft, citations)
    add = s.found.append
    if len(draft.sections) != len(view.plan.questions):
        add(("content_invalid", "report"))
        return s
    # refs, snapshot integrity, provenance
    for ref, snap in sorted(citations.items()):
        s.ref_of_evidence.setdefault(snap.evidence_id, ref)
        row = view.evidence.get(snap.evidence_id)
        if row is None:
            add(("unresolvable_ref", ref))
            continue
        if row.job_id != view.job_id or row.task_id != snap.task_id or (
                row.source_id is not None and row.source_id != snap.source_id):
            add(("foreign_ref", ref))
            continue
        if row.passage_hash != snap.passage_hash or passage_hash(row.passage) != snap.passage_hash:
            add(("evidence_hash_mismatch", ref))
        if snap.provenance is Provenance.SOURCE_CHANGED:
            add(("source_changed_since_evidence", ref))
        elif snap.provenance is Provenance.UNKNOWN:
            add(("provenance_unknown", ref))
    # sentences
    groups = [("summary", draft.summary)] + [(f"section:{i}", sec.paragraphs)
                                             for i, sec in enumerate(draft.sections, start=1)]
    seen: set[str] = set()
    for key, paragraphs in groups:
        n = 0
        for p, paragraph in enumerate(paragraphs, start=1):
            for i, sentence in enumerate(paragraph, start=1):
                n += 1
                target = f"{key}:{p}:{i}"
                if not sentence.refs:
                    add(("uncited_numeric" if _DIGIT.search(sentence.text)
                         else "uncited_statement", target))
                for ref in sentence.refs:
                    if ref not in citations:
                        add(("unresolvable_ref", ref))
                ident = dedup_key(sentence.text)
                if ident in seen:
                    add(("duplicate_sentence", target))
                seen.add(ident)
        if key != "summary" and n > MAX_SECTION_SENTENCES:
            add(("section_too_long", key))
    # persisted claims must be exactly the draft's cited sentences with their evidence
    expected: Counter[tuple[str, str, frozenset[uuid.UUID]]] = Counter()
    for key, sentence in claim_sentences(draft):
        ids = frozenset(citations[r].evidence_id for r in sentence.refs if r in citations)
        expected[(key, normalise_inline(sentence.text), ids)] += 1
    actual = Counter((c.section or "", c.claim_text, c.evidence_ids) for c in view.claims)
    if expected != actual:
        add(("reference_mismatch", "report"))
    if not view.claims:
        add(("empty_report", "report"))
    # approval binding (D2/P7): a revision without a binding, or whose plan, scope, planned
    # tasks (cited or not) or cited tasks no longer match the CURRENT inputs, is critical —
    # it can never be approved; a new Writer revision is required
    s.found += binding.binding_issues(view.content, view_components(view))
    # known evidence conflicts (agents.conflicts): deterministic, never overridden by a verdict;
    # a hash-inconsistent side (cited or not) is critical (D6)
    known, tampered = scan_known(view.syntheses, view.evidence, job_id=view.job_id)
    s.found += tampered
    known_codes = conflict_issues(view.syntheses, view.evidence, view.claims,
                                  draft.limitations, job_id=view.job_id, known=known)
    s.found += known_codes
    # independent numerical conflicts between claim-aligned figures of the CITED evidence,
    # also when the Synthesizer reported none; only a measurement pair the synthesis path
    # classifies itself is left to it (D1)
    detection = independent_conflicts(view.evidence, view.claims, citations,
                                      draft.limitations, job_id=view.job_id, known=known)
    s.found += detection.issues
    states = [side_state(side, view.claims, view.evidence) for k in known for side in k.sides]
    s.coverage, s.coverage_status = coverage(
        detection, known=known, known_states=states, tampered=len(tampered),
        codes=[c for c, _ in (*known_codes, *detection.issues)])
    s.feedback = feedback_items(detection, citations, view.claims)
    s.found = list(dict.fromkeys(s.found))
    return s


# ====================================================================== verdicts


@dataclass(frozen=True, slots=True)
class VerdictRecord:
    claim_hash: str
    verdict: Verdict
    attempt: int
    error: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return {"claim_hash": self.claim_hash, "verdict": self.verdict.value,
                "attempt": self.attempt, "error": self.error}


_LLM_VERDICTS = ("supported", "partially_supported", "conflicting", "unsupported")


@lru_cache(maxsize=32)
def verdict_schema(n: int) -> type[BaseModel]:
    """Exactly ``n`` verdicts; claim ids restricted to ``C1..Cn``; no 'unverified'."""
    ids = Literal[tuple(f"C{i}" for i in range(1, n + 1))]  # type: ignore[valid-type]
    item = create_model("CriticVerdict", __config__=ConfigDict(extra="forbid"),
                        claim=(ids, ...), verdict=(Literal[_LLM_VERDICTS], ...))
    return create_model("CriticVerdicts", __config__=ConfigDict(extra="forbid"),
                        verdicts=(list[item], Field(min_length=n,  # type: ignore[valid-type]
                                                    max_length=n)))


@dataclass(frozen=True, slots=True)
class _Item:
    claim: ClaimRow
    prompt: PromptClaim


def _request(items: Sequence[_Item]) -> tuple[list[ChatMessage], type[BaseModel]]:
    claims = [PromptClaim(f"C{i}", it.prompt.text, it.prompt.passages)
              for i, it in enumerate(items, start=1)]
    return build_messages(claims), verdict_schema(len(items))


def parse_verdicts(value: BaseModel, items: Sequence[_Item]) -> dict[uuid.UUID, Verdict] | None:
    """Exactly one verdict per claim id, else ``None`` (the batch is malformed)."""
    raw = [(v.claim, v.verdict) for v in getattr(value, "verdicts", ())]
    ids = [c for c, _ in raw]
    if sorted(ids) != sorted(f"C{i}" for i in range(1, len(items) + 1)):
        return None
    by_ref = {f"C{i}": it.claim.id for i, it in enumerate(items, start=1)}
    return {by_ref[c]: Verdict(v) for c, v in raw}


# ====================================================================== review assembly


class _VerdictJ(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    verdict: Verdict
    attempt: int = Field(ge=1)
    error: dict[str, Any] | None = None


class Review(BaseModel):
    """``report_revisions.critic_review`` (validated on write and on reuse)."""

    model_config = ConfigDict(extra="forbid")
    format: Literal["proofloom.review.v1"]
    prompt_version: str
    version: int = Field(ge=1)
    critic_attempt: int = Field(ge=1)
    final: bool
    verdicts: dict[str, _VerdictJ]
    attempts: list[dict[str, Any]]
    issues: list[dict[str, Any]]
    history: dict[str, list[str]]
    metrics: dict[str, Any]
    decision: Decision
    reason: str | None
    # reliability remediation (all optional: older stored reviews still validate)
    evaluated: dict[str, Any] | None = None          # plan / scope / P / E this review saw
    epoch_start: int = Field(default=1, ge=1)        # first attempt of the current epoch
    conflict_coverage: dict[str, int] = Field(default_factory=dict)        # P8 (counts only)
    coverage_status: str | None = None
    feedback: list[dict[str, Any]] = Field(default_factory=list)          # P1 (bounded)
    superseded: list[dict[str, Any]] = Field(default_factory=list)        # earlier finals


def _previous_review(view: CriticView, attempt: int) -> Review | None:
    if not view.current_review:
        return None
    try:
        review = Review.model_validate(dict(view.current_review))
    except ValidationError:
        return None
    if review.version != view.version or review.critic_attempt >= attempt:
        return None
    return review


def assemble(view: CriticView, structure: Structure, *, attempt: int,
             carried: Mapping[uuid.UUID, VerdictRecord],
             new: Mapping[uuid.UUID, VerdictRecord], previous: Review | None,
             incomplete: Sequence[str], asked: int, settings: Settings) -> Review:
    agents = settings.agents
    verdicts = {**carried, **new}
    claim_ids = {c.id for c in view.claims}
    hashes_ok = all(verdicts[c.id].claim_hash == claim_hash(c.claim_text)
                    for c in view.claims if c.id in verdicts)
    complete = set(verdicts) == claim_ids and hashes_ok and not incomplete
    found = list(structure.found)
    if not complete:
        found.append(("verdict_set_incomplete", "report"))
    infra: set[tuple[str, str]] = set()
    for c in sorted(view.claims, key=lambda c: str(c.id)):
        rec = verdicts.get(c.id)
        verdict = rec.verdict if rec else Verdict.UNVERIFIED
        code = {Verdict.UNSUPPORTED: "unsupported_claim",
                Verdict.CONFLICTING: "conflicting_claim",
                Verdict.UNVERIFIED: "unverified_claim",
                Verdict.PARTIALLY_SUPPORTED: "partial_claim"}.get(verdict)
        if code:
            found.append((code, str(c.id)))
            if (verdict is Verdict.UNVERIFIED and rec and rec.error
                    and str(rec.error.get("code", "")).startswith(INFRA_PREFIX)):
                infra.add((code, str(c.id)))
    answered = 0
    draft = structure.draft
    listed = ({dedup_key(x) for x in (*draft.open_questions, *draft.limitations)}
              if draft else set())
    for i, q in enumerate(view.plan.questions, start=1):
        # answered = the section has a claim the evidence does not refute. An UNVERIFIED claim
        # counts (it is already a major ``unverified_claim``; counting it as unanswered too
        # would turn an infrastructure outage into a content failure, v6 §5.7).
        ok = any(c.section == f"section:{i}" and verdicts.get(c.id) is not None
                 and verdicts[c.id].verdict in ANSWERING for c in view.claims)
        if ok:
            answered += 1
        else:
            found.append(("acknowledged_gap" if dedup_key(q.question) in listed
                          else "unanswered_question", q.key))
    found = list(dict.fromkeys(found))
    first_seen = {str(i.get("id")): int(i.get("first_seen_version", view.version))
                  for i in view.previous_issues if isinstance(i, Mapping)}
    issues = [Issue(code, target, 0, (code, target) in infra) for code, target in found]
    issues = [Issue(i.code, i.target, first_seen.get(i.id, view.version), i.infrastructure)
              for i in issues]
    retryable = any(r.verdict is Verdict.UNVERIFIED and r.error and r.error.get("retryable")
                    for r in verdicts.values())
    evaluated = view_evaluated(view)
    # attempt EPOCH (P7): a review of changed inputs, or a re-review after its approval was
    # withdrawn, starts a new epoch with the full retry budget; the budget is relative to it
    withdrawn = (previous is not None and previous.decision is Decision.APPROVE
                 and view.approved_version != view.version)
    epoch_start = (previous.epoch_start if previous is not None
                   and previous.evaluated == evaluated and not withdrawn else attempt)
    final = (not retryable) or attempt - epoch_start + 1 >= agents.critic_max_attempts
    ordered = [verdicts[c.id].verdict if c.id in verdicts else Verdict.UNVERIFIED
               for c in view.claims]
    m = metrics(ordered, issues, answered=answered, planned=len(view.plan.questions))
    outcome = decide(issues, m, final=final, iteration=view.version - 1,
                     max_iterations=settings.limits.max_revision_iterations,
                     approve_score=agents.critic_approve_score,
                     min_coverage=agents.critic_min_coverage)
    prev_ids = {str(i.get("id")) for i in view.previous_issues if isinstance(i, Mapping)}
    now_ids = {i.id for i in issues}
    attempts = list(previous.attempts) if previous else []
    attempts.append({"k": attempt, "asked": asked,
                     "newly_verified": sum(1 for r in new.values()
                                           if r.verdict is not Verdict.UNVERIFIED),
                     "still_unverified": sum(1 for r in verdicts.values()
                                             if r.verdict is Verdict.UNVERIFIED),
                     "errors": sorted({str(r.error["code"]) for r in new.values() if r.error})})
    superseded = list(previous.superseded) if previous is not None else []
    if previous is not None and previous.final:
        superseded.append(previous.model_dump(mode="json", exclude={"superseded"}))
    return Review(format=REVIEW_FORMAT, prompt_version=PROMPT_VERSION, version=view.version,
                  critic_attempt=attempt, final=final, evaluated=evaluated,
                  epoch_start=epoch_start, conflict_coverage=dict(structure.coverage),
                  coverage_status=structure.coverage_status,
                  feedback=list(structure.feedback), superseded=superseded[-MAX_SUPERSEDED:],
                  verdicts={str(k): _VerdictJ(**v.to_json()) for k, v in sorted(
                      verdicts.items(), key=lambda p: str(p[0]))},
                  attempts=attempts,
                  issues=[i.to_json() for i in sorted(issues, key=lambda i: (i.code, i.target))],
                  history={"resolved": sorted(prev_ids - now_ids),
                           "persisting": sorted(prev_ids & now_ids)},
                  metrics=m.to_json(), decision=outcome.decision, reason=outcome.reason)


# ====================================================================== persistence


_STATUS = {Verdict.SUPPORTED: VerificationStatus.SUPPORTED,
           Verdict.PARTIALLY_SUPPORTED: VerificationStatus.PARTIALLY_SUPPORTED,
           Verdict.CONFLICTING: VerificationStatus.CONFLICTING,
           Verdict.UNSUPPORTED: VerificationStatus.UNSUPPORTED,
           Verdict.UNVERIFIED: VerificationStatus.UNVERIFIED}


class CriticDomain:
    """``SqlAgentStore`` domain: parent = the job row, READ COMMITTED."""

    parent = PARENT_JOB
    isolation = READ_COMMITTED

    async def on_start(self, session: AsyncSession, execution: Execution) -> None:
        """Backstop (P7): a NEW attempt of ``critic:v{v}`` while v is approved means its
        inputs changed or its approval is being re-reviewed: withdraw an approval that is no
        longer valid, atomically with the run row (same transaction, job locked)."""
        v = scope_version(execution.scope)
        report = await ReportRepository(session).report_for_job(execution.job_id)
        if report is not None and report.approved_version == v == report.current_version:
            await withdraw_if_invalid(session, execution.job_id)

    async def load(self, session: AsyncSession, *, job_id: uuid.UUID, scope: str,
                   attempt: int, task_id: uuid.UUID | None) -> dict[str, Any]:
        v = scope_version(scope)
        report = await ReportRepository(session).report_for_job(job_id)
        revision = await CriticRepository(session).revision(job_id, v)
        if revision is None or not revision.critic_review:
            raise AgentError("stored_result_missing")
        try:
            review = Review.model_validate(revision.critic_review)
        except ValidationError:
            raise AgentError("stored_result_missing") from None
        if review.version != v or review.critic_attempt != attempt:
            raise AgentError("stored_result_missing")
        return {RESULT_KEY: review.model_dump(mode="json"),
                "approved_version": report.approved_version if report is not None else None}

    async def apply(self, session: AsyncSession, execution: Execution,
                    result: Mapping[str, Any]) -> None:
        try:
            review = Review.model_validate(dict(result.get(RESULT_KEY) or {}))
        except (ValidationError, TypeError):
            raise AgentError("invalid_result") from None
        v = scope_version(execution.scope)
        if review.version != v or review.critic_attempt != execution.attempt:
            raise AgentError("invalid_result")
        report = await ReportRepository(session).report_for_job(execution.job_id)
        if report is None or report.current_version != v:
            raise AgentError("stale_review")          # a newer revision exists
        repo = CriticRepository(session)
        revision = await repo.revision(execution.job_id, v)
        if revision is None:
            raise AgentError("stale_review")
        claims = await repo.claims(execution.job_id, revision.id)
        # completeness re-checked against the DATABASE (v6 §5.8)
        if {str(c.id) for c in claims} != set(review.verdicts) or any(
                review.verdicts[str(c.id)].claim_hash != claim_hash(c.claim_text)
                for c in claims):
            raise AgentError("verdict_set_incomplete")
        if review.decision is Decision.APPROVE and (
                not review.final or any(x.verdict is Verdict.UNVERIFIED
                                        for x in review.verdicts.values())):
            raise AgentError("verdict_set_incomplete")
        # finish-time binding validation (D4): from LOCKING reads (lock order: job (held) →
        # tasks FOR SHARE by id → cited evidence FOR KEY SHARE by id), the inputs must still be
        # exactly the ones the review evaluated; an approval must also still be bound
        brepo = BindingRepository(session)
        inputs = await brepo.job_inputs(execution.job_id)
        tasks = await brepo.tasks(execution.job_id, lock=True)
        components = binding.current(inputs, tasks)
        if review.evaluated != binding.evaluated(components, revision.content):
            raise AgentError("stale_review")
        if review.decision is Decision.APPROVE:
            ids = binding.snapshot_evidence_ids(revision.content)
            if ids:
                await ReportRepository(session).lock_cited_evidence(ids)
            rows = await brepo.evidence(ids)
            if binding.binding_issues(revision.content, components) or \
                    binding.evidence_reason(revision.content, rows, execution.job_id):
                raise AgentError("stale_review")
        unresolved = list(review.issues)
        await repo.set_review(revision.id, review=review.model_dump(mode="json"),
                              score=int(review.metrics["score"]), unresolved=unresolved)
        for c in claims:
            verdict = review.verdicts[str(c.id)].verdict
            await repo.set_claim_verdict(
                c.id, status=_STATUS[verdict],
                confidence=None if verdict is Verdict.UNVERIFIED else float(WEIGHT[verdict]))
        if review.decision is Decision.APPROVE:
            await repo.set_report_decision(report.id, status=ReportStatus.APPROVED,
                                           approved_version=v)
            return
        if report.approved_version == v:
            # a non-approval review of v supersedes v's approval (P7 status table)
            await withdraw(session, execution.job_id, report.id, v, revision.critic_review,
                           "review_superseded")
        if review.decision is Decision.UNRESOLVED:
            await repo.set_report_decision(report.id, status=ReportStatus.UNRESOLVED,
                                           approved_version=None)


# ====================================================================== agent


@dataclass(frozen=True, slots=True)
class CriticDeps:
    llm: LLMService
    recorder: AgentRunRecorder
    store: CriticStore
    settings: Settings


@dataclass(frozen=True, slots=True)
class CriticResult:
    review: Review
    attempt: int
    reused: bool
    resumed: bool = False

    @property
    def decision(self) -> Decision:
        return self.review.decision


def _items(view: CriticView, structure: Structure,
           claims: Sequence[ClaimRow]) -> list[_Item]:
    out: list[_Item] = []
    snaps = {s.evidence_id: s for s in structure.citations.values()}
    for c in sorted(claims, key=lambda c: str(c.id)):
        passages = []
        for e in sorted(c.evidence_ids, key=str):
            row, snap = view.evidence.get(e), snaps.get(e)
            if row is not None and snap is not None:
                passages.append(PromptPassage(structure.ref_of_evidence[e], row.passage,
                                              snap.domain))
        out.append(_Item(c, PromptClaim("", c.claim_text, tuple(passages))))
    return out


async def run(inp: CriticInput, *, deps: CriticDeps, force: bool = False) -> CriticResult:
    """Stale-view-safe sequence (P7/D4), at most ``MAX_VIEW_PASSES`` passes:

    1. ``reconcile`` — withdraw an invalid stored approval, COMMITTED in its own transaction;
    2. ``load`` — a fresh view from ONE read-only REPEATABLE READ snapshot;
    3. the synthesis gate; on refusal ``reconcile`` again (committed) BEFORE the gate error
       is raised, so the withdrawal can never be rolled back by it;
    4. the run starts with a database guard (``start_guard``): under the job lock and from
       locking reads, the view must still be current, else ``stale_view`` rolls the start
       back (no run row, attempt, event or LLM call) and the next pass reloads;
    5. evaluation uses ONLY that view; 6. the finish re-validates from locking reads.
    Three continuously stale passes fail with ``stale_view``."""
    if force:
        raise AgentError("force_not_allowed")        # v6 §5: a new review needs a new revision
    for _ in range(MAX_VIEW_PASSES):
        await deps.store.reconcile(inp.owner_id, inp.job_id)
        view = await deps.store.load(inp.owner_id, inp.job_id)
        try:
            require_current_syntheses(view)           # fail closed BEFORE any run or verdict
        except AgentError:
            await deps.store.reconcile(inp.owner_id, inp.job_id)
            raise
        try:
            return await _review(inp, view, deps)
        except AgentError as exc:
            if exc.code != STALE_VIEW:
                raise
    raise AgentError(STALE_VIEW)


async def _review(inp: CriticInput, view: CriticView, deps: CriticDeps) -> CriticResult:
    agents, llm_settings = deps.settings.agents, deps.settings.llm
    cap = agents.critic_max_output_tokens
    current = view_evaluated(view)

    def reopen(stored: dict[str, Any]) -> bool:
        """Re-review (a new attempt) instead of reusing the stored review when: it evaluated
        other inputs than the (guard-verified) current ones; it is an approval that has been
        withdrawn; or it is not final and the epoch's budget is not used up."""
        review = stored.get(RESULT_KEY) or {}
        if review.get("evaluated") != current:
            return True
        if review.get("decision") == Decision.APPROVE.value \
                and stored.get("approved_version") != view.version:
            return True
        if review.get("final") is False:
            k = int(review.get("critic_attempt", agents.critic_max_attempts))
            return k - int(review.get("epoch_start", 1)) + 1 < agents.critic_max_attempts
        return False

    async def body(ctx: RunContext) -> dict[str, Any]:
        attempt = ctx.execution.attempt
        structure = structural_issues(view)
        previous = _previous_review(view, attempt)
        carried: dict[uuid.UUID, VerdictRecord] = {}
        incomplete: list[str] = []
        by_id = {c.id: c for c in view.claims}
        if previous is not None:
            for key, rec in previous.verdicts.items():
                claim = by_id.get(uuid.UUID(key))
                if claim is None:
                    incomplete.append(key)                     # stale verdict
                elif rec.verdict is not Verdict.UNVERIFIED:
                    if rec.claim_hash != claim_hash(claim.claim_text):
                        incomplete.append(key)
                    else:
                        carried[claim.id] = VerdictRecord(rec.claim_hash, rec.verdict,
                                                          rec.attempt, rec.error)
        to_ask = [c for c in view.claims if c.id not in carried]
        new: dict[uuid.UUID, VerdictRecord] = {}

        def unverified(c: ClaimRow, error: dict[str, Any]) -> None:
            new[c.id] = VerdictRecord(claim_hash(c.claim_text), Verdict.UNVERIFIED, attempt,
                                      error)

        if structure.critical:
            for c in to_ask:
                unverified(c, dict(SKIPPED))
        else:
            remaining = _items(view, structure, to_ask)
            calls = 0
            while remaining:
                batch = remaining[:agents.critic_batch_claims]
                try:
                    packed = pack(batch, _request, cap=cap, llm=llm_settings, min_items=1)
                except LLMContextOverflowError as exc:
                    unverified(batch[0].claim, error_summary(exc))
                    remaining = remaining[1:]
                    continue
                remaining = remaining[len(packed.items):]
                if calls:
                    await ctx.renew()                        # between LLM calls (v6 §4)
                calls += 1
                try:
                    result = await deps.llm.generate_structured(
                        packed.messages, packed.schema, max_output_tokens=cap,
                        temperature=agents.critic_temperature)
                except LLMError as exc:
                    for it in packed.items:
                        unverified(it.claim, error_summary(exc))
                    continue
                ctx.record_llm(result)
                parsed = parse_verdicts(result.value, packed.items)
                for it in packed.items:
                    if parsed is None:
                        unverified(it.claim, dict(VERDICT_INVALID))
                    else:
                        new[it.claim.id] = VerdictRecord(claim_hash(it.claim.claim_text),
                                                         parsed[it.claim.id], attempt)
        review = assemble(view, structure, attempt=attempt, carried=carried, new=new,
                          previous=previous, incomplete=incomplete, asked=len(to_ask),
                          settings=deps.settings)
        counts = Counter(v.verdict.value for v in review.verdicts.values())
        ctx.summary.update(
            prompt_version=PROMPT_VERSION, version=view.version, critic_attempt=attempt,
            claims=len(view.claims), asked=len(to_ask), carried=len(carried),
            verdicts={k: counts.get(k, 0) for k in (*_LLM_VERDICTS, "unverified")},
            criticals=review.metrics["criticals"], majors=review.metrics["majors"],
            minors=review.metrics["minors"], score=review.metrics["score"],
            final=review.final, decision=review.decision.value, reason=review.reason)
        return {RESULT_KEY: review.model_dump(mode="json")}

    recorded = await deps.recorder.run(
        job_id=inp.job_id, agent=AGENT, scope=critic_scope(view.version), body=body,
        reopen=reopen, guard=deps.store.start_guard(view),
        input_summary={"prompt_version": PROMPT_VERSION, "version": view.version,
                       "claims": len(view.claims)})
    try:
        review = Review.model_validate(recorded.result.get(RESULT_KEY) or {})
    except ValidationError:
        raise AgentError("stored_result_missing") from None
    return CriticResult(review, recorded.attempt, recorded.reused, recorded.resumed)
