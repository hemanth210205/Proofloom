"""Approval binding (reliability remediation D2/P7/D4): which inputs a report revision was
written from, which inputs its review evaluated, and whether an approval is still valid.
Pure: no database, network or model. The SQL side is ``database.repositories.binding``.

Binding of a revision (``report_revisions.content["binding"]``, written ONCE at insert by the
Writer finish and frozen by the 0003 content trigger), format ``proofloom.binding.v2``:

    plan     {attempt, sha256}  sha256 of the canonical validated plan (question text, keys,
             order, queries, attempt, prompt version). Unavailable → {"unavailable": code}.
    scope    {sha256}           sha256 of {topic, description}. ``job.config`` is excluded:
             no agent reads it.
    planned  P = {question_key: task fingerprint} for EVERY planned question, of the LATEST
             task of that key (max ``iteration``, ties broken by the larger task id string).
             A missing task, an unfinished one, a question mismatch or an unusable synthesis
             gives a deterministic ``unavailable`` code — a planned question is never omitted.
    writer   process provenance (prompt version, provider, model, generation settings).
             Recorded for audit only; NOT an approval-validity component (Q7).

Task fingerprint: task id, question key, iteration, sha256 of the task question, task status,
``result_summary.state`` and ``.execution``, and the synthesis ``for_execution`` / ``attempt``
/ ``prompt_version`` / sha256 of the complete canonical synthesis. Other ``result_summary``
keys (Stage 5 metrics, ``synthesis_superseded``) are not consumed by the Writer and are NOT
bound.

    C  cited-task fingerprints: P restricted to the task ids of the revision's immutable
       citation snapshot (derived, not stored).
    E  the CURRENT fingerprints of those cited tasks (from the current P).

Approval validity (I1, ``approval_valid``): ``approved_version == current_version == v``; the
review of v is a final approval for v; the revision's binding exists with plan, scope and P
equal to the current values (so a change to ANY planned task, cited or not, invalidates);
C == the review's evaluated E == the current E; the review's evaluated plan, scope and P equal
the current values; every planned entry is available; and every citation snapshot entry still
resolves to an evidence row of the same job, task and source whose ``passage_hash`` equals the
snapshot's and the stored passage's hash. Missing provenance is never a match.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from proofloom.agents.errors import AgentError, PlanError
from proofloom.agents.planner import validate_plan
from proofloom.agents.synthesizer import RESULT_KEY as SYNTHESIS_KEY
from proofloom.agents.synthesizer import execution_eligible, validate_synthesis
from proofloom.database.repositories.binding import JobInputs, TaskInput
from proofloom.tools.evidence import passage_hash

BINDING_KEY = "binding"
BINDING_FORMAT = "proofloom.binding.v2"
UNAVAILABLE = "unavailable"
FINISHED_STATUSES = frozenset({"completed", "failed"})

# reason codes (fixed strings; safe for events and summaries)
SCOPE_CHANGED = "scope_changed"
PLAN_CHANGED = "plan_changed"
PLANNED_CHANGED = "planned_changed"
SYNTHESIS_CHANGED = "synthesis_changed"
EVIDENCE_CHANGED = "evidence_changed"
BINDING_MISMATCH = "revision_binding_mismatch"
BINDING_MISSING = "binding_missing"
BINDING_UNAVAILABLE = "binding_unavailable"
STALE_REVIEW = "stale_review"
NOT_APPROVED = "not_approved"
REPORT_MISSING = "report_missing"


def canonical_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ====================================================================== fingerprints


def plan_fp(plan: Mapping[str, Any] | None) -> dict[str, Any]:
    if plan is None:
        return {UNAVAILABLE: "plan_missing"}
    try:
        p = validate_plan(plan)
    except PlanError:
        return {UNAVAILABLE: "invalid_plan"}
    return {"attempt": p.attempt, "sha256": canonical_sha(p.to_json())}


def scope_fp(topic: str | None, description: str | None) -> dict[str, Any]:
    return {"sha256": canonical_sha({"topic": topic, "description": description})}


def latest_by_key(tasks: Iterable[TaskInput]) -> dict[str, TaskInput]:
    """The latest task per question key: max ``iteration``; ties (not allowed by the schema,
    but defined anyway) go to the larger task id string — deterministic."""
    out: dict[str, TaskInput] = {}
    for t in sorted(tasks, key=lambda t: (t.question_key, t.iteration, str(t.id))):
        out[t.question_key] = t
    return out


def _execution(summary: Mapping[str, Any]) -> int | None:
    value = summary.get("execution")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def synthesis_fp(summary: Mapping[str, Any]) -> dict[str, Any]:
    stored = summary.get(SYNTHESIS_KEY)
    if not isinstance(stored, Mapping):
        return {UNAVAILABLE: "synthesis_missing"}
    try:
        synthesis = validate_synthesis(stored)
    except AgentError:
        return {UNAVAILABLE: "invalid_synthesis"}
    return {"for_execution": synthesis.for_execution, "attempt": synthesis.attempt,
            "prompt_version": synthesis.prompt_version,
            "sha256": canonical_sha(synthesis.to_json())}


def task_fp(task: TaskInput | None, planned_question: str | None) -> dict[str, Any]:
    if task is None:
        return {UNAVAILABLE: "task_missing"}
    summary = task.result_summary if isinstance(task.result_summary, Mapping) else {}
    state = summary.get("state")
    out: dict[str, Any] = {
        "task_id": str(task.id), "question_key": task.question_key,
        "iteration": int(task.iteration),
        "question_sha256": hashlib.sha256(task.question.encode("utf-8")).hexdigest(),
        "status": str(task.status), "state": state if isinstance(state, str) else None,
        "execution": _execution(summary), "synthesis": synthesis_fp(summary)}
    code: str | None = None
    synth = out["synthesis"]
    if planned_question is not None and task.question != planned_question:
        code = "task_not_in_plan"
    elif out["status"] not in FINISHED_STATUSES or out["state"] != "finished":
        code = "task_not_finished"
    elif UNAVAILABLE in synth:
        code = synth[UNAVAILABLE]
    elif synth["for_execution"] != out["execution"]:
        code = "stale_synthesis"
    elif not _eligible(summary):
        code = "synthesis_outdated"
    if code is not None:
        out[UNAVAILABLE] = code
    return out


def _eligible(summary: Mapping[str, Any]) -> bool:
    try:
        return execution_eligible(validate_synthesis(summary[SYNTHESIS_KEY]))
    except (AgentError, KeyError, TypeError):
        return False


def planned_fp(plan: Mapping[str, Any] | None, tasks: Iterable[TaskInput]) -> dict[str, Any]:
    try:
        p = validate_plan(plan) if plan is not None else None
    except PlanError:
        p = None
    if p is None:
        return {}
    latest = latest_by_key(tasks)
    return {q.key: task_fp(latest.get(q.key), q.question) for q in p.questions}


def current(inputs: JobInputs | None, tasks: Iterable[TaskInput]) -> dict[str, Any]:
    """The binding components of the job's CURRENT inputs (no writer provenance)."""
    if inputs is None:
        return {"plan": {UNAVAILABLE: "job_missing"}, "scope": {UNAVAILABLE: "job_missing"},
                "planned": {}}
    return {"plan": plan_fp(inputs.plan), "scope": scope_fp(inputs.topic, inputs.description),
            "planned": planned_fp(inputs.plan, list(tasks))}


def unavailable(components: Mapping[str, Any]) -> bool:
    if UNAVAILABLE in (components.get("plan") or {UNAVAILABLE: "x"}):
        return True
    if UNAVAILABLE in (components.get("scope") or {UNAVAILABLE: "x"}):
        return True
    planned = components.get("planned")
    return not isinstance(planned, Mapping) or not planned or any(
        not isinstance(v, Mapping) or UNAVAILABLE in v for v in planned.values())


def revision_binding(components: Mapping[str, Any],
                     writer: Mapping[str, Any] | None) -> dict[str, Any]:
    return {"format": BINDING_FORMAT, "plan": dict(components["plan"]),
            "scope": dict(components["scope"]), "planned": dict(components["planned"]),
            "writer": dict(writer or {})}


# ====================================================================== C and E


def cited_task_ids(content: Mapping[str, Any]) -> list[str]:
    out: set[str] = set()
    citations = content.get("citations") if isinstance(content, Mapping) else None
    if isinstance(citations, Mapping):
        for snap in citations.values():
            try:
                out.add(str(uuid.UUID(str(snap["task_id"]))))
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(out)


def _by_task(planned: Mapping[str, Any]) -> dict[str, Any]:
    return {v["task_id"]: v for v in planned.values()
            if isinstance(v, Mapping) and isinstance(v.get("task_id"), str)}


def cited_fps(planned: Mapping[str, Any], content: Mapping[str, Any]) -> dict[str, Any]:
    """{cited task id: its entry in ``planned``}; a cited task that is not the latest task of
    a planned question maps to ``{"unavailable": "task_not_planned"}``."""
    index = _by_task(planned)
    return {t: index.get(t, {UNAVAILABLE: "task_not_planned"})
            for t in cited_task_ids(content)}


def evaluated(components: Mapping[str, Any], content: Mapping[str, Any]) -> dict[str, Any]:
    """What a review of ``content`` evaluates: the current plan, scope and P plus E."""
    return {"plan": dict(components["plan"]), "scope": dict(components["scope"]),
            "planned": dict(components["planned"]),
            "syntheses": cited_fps(components["planned"], content)}


# ====================================================================== comparisons


def stored(content: Mapping[str, Any]) -> Mapping[str, Any] | None:
    b = content.get(BINDING_KEY) if isinstance(content, Mapping) else None
    if not isinstance(b, Mapping) or b.get("format") != BINDING_FORMAT:
        return None
    if not all(isinstance(b.get(k), Mapping) for k in ("plan", "scope", "planned")):
        return None
    return b


def _planned_reason(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    if set(old) != set(new):
        return PLANNED_CHANGED
    for key in old:
        a, b = old[key], new[key]
        if not isinstance(a, Mapping) or not isinstance(b, Mapping):
            return PLANNED_CHANGED
        strip = ("synthesis", UNAVAILABLE)
        if {k: v for k, v in a.items() if k not in strip} != \
                {k: v for k, v in b.items() if k not in strip}:
            return PLANNED_CHANGED
    return SYNTHESIS_CHANGED


def compare(binding: Mapping[str, Any] | None, components: Mapping[str, Any]) -> str | None:
    """None if the revision binding matches the current components, else the reason."""
    if binding is None:
        return BINDING_MISSING
    if binding["scope"] != components["scope"]:
        return SCOPE_CHANGED
    if binding["plan"] != components["plan"]:
        return PLAN_CHANGED
    if binding["planned"] != components["planned"]:
        return _planned_reason(binding["planned"], components["planned"])
    return None


def component_of(reason: str) -> str:
    return {SCOPE_CHANGED: "scope", PLAN_CHANGED: "plan", PLANNED_CHANGED: "planned",
            SYNTHESIS_CHANGED: "planned"}.get(reason, "binding")


def evidence_reason(content: Mapping[str, Any], rows: Mapping[uuid.UUID, Any],
                    job_id: uuid.UUID) -> str | None:
    """None iff every citation snapshot entry resolves to a row of this job, the snapshot's
    task and source, with the snapshot's passage hash matching the stored passage."""
    citations = content.get("citations") if isinstance(content, Mapping) else None
    if not isinstance(citations, Mapping) or not citations:
        return EVIDENCE_CHANGED
    for snap in citations.values():
        try:
            eid = uuid.UUID(str(snap["evidence_id"]))
            task = uuid.UUID(str(snap["task_id"]))
            source = uuid.UUID(str(snap["source_id"]))
            expected = str(snap["passage_hash"])
        except (KeyError, TypeError, ValueError):
            return EVIDENCE_CHANGED
        row = rows.get(eid)
        if row is None or row.job_id != job_id or row.task_id != task:
            return EVIDENCE_CHANGED
        row_source = getattr(row, "source_id", None)
        if row_source is not None and row_source != source:
            return EVIDENCE_CHANGED
        if not isinstance(row.passage, str) or row.passage_hash != expected \
                or passage_hash(row.passage) != expected:
            return EVIDENCE_CHANGED
    return None


def snapshot_evidence_ids(content: Mapping[str, Any]) -> list[uuid.UUID]:
    out: set[uuid.UUID] = set()
    citations = content.get("citations") if isinstance(content, Mapping) else None
    if isinstance(citations, Mapping):
        for snap in citations.values():
            try:
                out.add(uuid.UUID(str(snap["evidence_id"])))
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(out, key=str)


@dataclass(frozen=True, slots=True)
class Validity:
    valid: bool
    reason: str | None
    version: int | None


def approval_valid(*, report: Any, content: Mapping[str, Any] | None,
                   review: Mapping[str, Any] | None, components: Mapping[str, Any],
                   evidence: Mapping[uuid.UUID, Any], job_id: uuid.UUID) -> Validity:
    """I1 (see the module docstring). ``report`` has ``current_version`` /
    ``approved_version``; ``review`` is the stored ``critic_review`` JSON of the current
    revision; ``components`` the CURRENT plan/scope/P; ``evidence`` the snapshot's rows."""
    if report is None:
        return Validity(False, REPORT_MISSING, None)
    v = report.current_version
    if report.approved_version is None or report.approved_version != v or v < 1:
        return Validity(False, NOT_APPROVED, v)
    if content is None:
        return Validity(False, BINDING_MISMATCH, v)
    if not isinstance(review, Mapping) or review.get("decision") != "approve" \
            or review.get("final") is not True or review.get("version") != v:
        return Validity(False, NOT_APPROVED, v)
    b = stored(content)
    reason = compare(b, components)
    if reason is not None:
        return Validity(False, reason, v)
    assert b is not None
    if unavailable(b):
        return Validity(False, BINDING_UNAVAILABLE, v)
    seen = review.get("evaluated")
    if not isinstance(seen, Mapping):
        return Validity(False, STALE_REVIEW, v)
    c = cited_fps(b["planned"], content)
    if any(UNAVAILABLE in x for x in c.values()) or not c:
        return Validity(False, BINDING_MISMATCH, v)
    if seen.get("syntheses") != c:
        return Validity(False, BINDING_MISMATCH, v)
    now = evaluated(components, content)
    if {k: seen.get(k) for k in ("plan", "scope", "planned")} != \
            {k: now[k] for k in ("plan", "scope", "planned")}:
        return Validity(False, STALE_REVIEW, v)
    if now["syntheses"] != c:
        return Validity(False, SYNTHESIS_CHANGED, v)
    ev = evidence_reason(content, evidence, job_id)
    if ev is not None:
        return Validity(False, ev, v)
    return Validity(True, None, v)


def binding_issues(content: Mapping[str, Any],
                   components: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Critic structural issues (critical) for a revision whose binding is missing, no longer
    matches the current inputs, is unavailable, or whose cited tasks are not planned tasks."""
    b = stored(content)
    if b is None:
        return [("revision_binding_unknown", "binding")]
    out: list[tuple[str, str]] = []
    reason = compare(b, components)
    if reason is not None:
        out.append((BINDING_MISMATCH, f"binding:{component_of(reason)}"))
    if unavailable(b) or unavailable(components):
        out.append((BINDING_MISMATCH, "binding:unavailable"))
    c = cited_fps(b["planned"], content)
    if not c or any(UNAVAILABLE in x for x in c.values()):
        out.append((BINDING_MISMATCH, "binding:cited"))
    return list(dict.fromkeys(out))


def writer_provenance(*, prompt_version: str, settings: Any) -> dict[str, Any]:
    """Audit-only provenance of the Writer process (Q7: not a validity component). Only
    metadata that is actually known is recorded; nothing is invented (no model digest is
    available from the provider configuration)."""
    llm, agents = settings.llm, settings.agents
    return {"prompt_version": prompt_version, "provider": llm.provider,
            "model": llm.chat_model,
            "settings": {"num_ctx": llm.num_ctx,
                         "max_output_tokens": agents.writer_max_output_tokens,
                         "temperature": agents.writer_temperature,
                         "context_safety_margin_tokens": llm.context_safety_margin_tokens,
                         "seed": llm.seed}}

