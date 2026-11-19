"""Phase 4.8 live model evaluation of the agents (plan v6 §11). OPT-IN ONLY: `pytest -m live`.

These LOAD the real local model through the configured provider (``Settings()``: the real
``.env``; the file is only read). What is real: ``LLMService`` and the Ollama provider, the agent
prompts and per-call Pydantic schemas, every deterministic post-processing and validation step,
the Stage 4.1 ``WriterDomain`` (snapshot citations, rendering, claims) and the Critic's
deterministic checks, scoring and decision. What is faked: persistence only (``FakeAgentStore`` /
the in-memory ``FakeDB`` of the unit tests), so no PostgreSQL, Docker or network is used, and the
Researcher's web acquisition is replaced by the fixed passages in tests/fixtures/agents_live.

Evaluation hygiene
* Model-visible inputs (topics.json, scenario.json) and the harness-only annotations
  (annotations.json) are separate files. Annotations are never rendered into a prompt.
* Nothing is repaired or retried beyond what the production code does. The raw schema-valid model
  output (before post-processing) is recorded next to the post-processed result, so the cost of
  each deterministic correction is visible.
* v6 defines NO pass thresholds for 4.8. Quality observations are recorded, not asserted. A test
  fails only when the agent itself fails (the production error is re-raised).

Resource guards (sequential, one call at a time)
* Entry: skipped unless available RAM >= PL_LIVE_MIN_FREE_MB (default 2500), the model is
  installed and no other model is loaded. It never pulls a model.
* Per call: stops the session if available RAM < PL_LIVE_ABORT_FREE_MB (default 300) before or
  during a call, after two consecutive timeouts, or on a provider resource/model error.
* Teardown (and before any abort): unloads the chat model with ``keep_alive: 0`` if it is loaded.

Metrics (JSON lines, no secrets): PL_LIVE_REPORT (default: <tmp>/proofloom_live_eval.jsonl).
Fixture content is fictional, so recording model outputs exposes no personal data.

ORDER MATTERS: planner → synthesizer → writer (uses the synthesizer output) → critic (reviews the
writer's persisted revision). A stage whose input is missing is skipped, never faked.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from proofloom.agents import critic, synthesizer, writer
from proofloom.agents.critic import CriticDeps, CriticDomain, CriticInput, SqlCriticStore
from proofloom.agents.planner import (
    PlanLimits,
    PlannerDeps,
    PlannerInput,
    build_plan,
    draft_schema,
)
from proofloom.agents.planner import run as run_planner
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.render import cited_refs
from proofloom.agents.sql_store import SqlAgentStore, WriterDomain
from proofloom.agents.synthesizer import SynthesizerDeps, SynthesizerInput, TaskEvidenceView
from proofloom.agents.writer import QuestionContext, WriterDeps, WriterInput, WriterView
from proofloom.core.config import Settings, effective_lease_seconds
from proofloom.database.models.enums import TaskStatus
from proofloom.database.repositories.synthesis import EvidenceItem, TaskState
from proofloom.llm.errors import (
    LLMContextOverflowError,
    LLMError,
    LLMModelNotFoundError,
    LLMOutputValidationError,
    LLMProviderError,
    LLMResourceError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from proofloom.llm.factory import create_llm_service
from proofloom.llm.service import LLMService
from tests.unit.agents_fakes import FakeAgentStore
from tests.unit.agents_sql_fakes import (
    FakeDB,
    FakeSessionFactory,
    install,
    install_critic,
    seed_binding,
)

pytestmark = pytest.mark.live

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "agents_live"
TOPICS = json.loads((FIXTURES / "topics.json").read_text(encoding="utf-8"))["topics"]
SCENARIO = json.loads((FIXTURES / "scenario.json").read_text(encoding="utf-8"))
ANNOTATIONS = json.loads((FIXTURES / "annotations.json").read_text(encoding="utf-8"))

MIN_FREE_MB = int(os.environ.get("PL_LIVE_MIN_FREE_MB", "2500"))
ABORT_FREE_MB = int(os.environ.get("PL_LIVE_ABORT_FREE_MB", "300"))
REPORT = Path(os.environ.get("PL_LIVE_REPORT")
              or Path(tempfile.gettempdir()) / "proofloom_live_eval.jsonl")

OWNER = uuid.UUID("00000000-0000-4000-8000-0000000048aa")
JOB = uuid.UUID("00000000-0000-4000-8000-0000000048bb")

STATE: dict[str, Any] = {}          # stage outputs, passed forward in file order


# ====================================================================== resources


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def available_mb() -> int | None:
    """Available physical RAM in MB (Windows: GlobalMemoryStatusEx; Linux: MemAvailable)."""
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return int(status.ullAvailPhys // (1024 * 1024))
        return None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _ollama(settings: Settings) -> httpx.Client:
    return httpx.Client(base_url=settings.llm.base_url, trust_env=False, timeout=10)


def loaded_models(settings: Settings) -> list[dict[str, Any]]:
    with _ollama(settings) as c:
        return list(c.get("/api/ps").json().get("models", []))


def unload(settings: Settings) -> dict[str, Any]:
    """``keep_alive: 0`` for the chat model, ONLY if it is loaded (an empty generate request for
    an unloaded model would load it first)."""
    model = settings.llm.chat_model
    try:
        if not any(m.get("name") == model for m in loaded_models(settings)):
            return {"unload": "not_loaded"}
        with _ollama(settings) as c:
            c.post("/api/generate", json={"model": model, "keep_alive": 0}).raise_for_status()
        for _ in range(20):
            if not any(m.get("name") == model for m in loaded_models(settings)):
                return {"unload": "unloaded"}
            time.sleep(0.5)
        return {"unload": "still_loaded"}
    except httpx.HTTPError as exc:
        return {"unload": "error", "error": type(exc).__name__}


def emit(record: dict[str, Any]) -> None:
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
    with REPORT.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


# ====================================================================== recording LLM proxy

PROVIDER_ERRORS = (LLMUnavailableError, LLMTimeoutError, LLMModelNotFoundError, LLMResourceError,
                   LLMProviderError)


def classify(exc: BaseException) -> str:
    if isinstance(exc, LLMOutputValidationError):
        return "model_quality"           # invalid JSON / schema / truncation after all retries
    if isinstance(exc, LLMContextOverflowError):
        return "budget"
    if isinstance(exc, PROVIDER_ERRORS):
        return "provider"
    return "other"


class RecordingLLM:
    """Pass-through to the real ``LLMService``; records each call and enforces the stop rules.
    It never alters the request, the response, the retries or the errors."""

    def __init__(self, service: LLMService, settings: Settings) -> None:
        self.service, self.settings = service, settings
        self.stage = "?"
        self.calls: list[dict[str, Any]] = []
        self.consecutive_timeouts = 0

    def _abort(self, reason: str) -> None:
        emit({"kind": "abort", "reason": reason, **unload(self.settings)})
        pytest.exit(f"live evaluation stopped: {reason}", returncode=3)

    async def generate_structured(self, messages: Any, schema: type[BaseModel], **kw: Any) -> Any:
        before = available_mb()
        if before is not None and before < ABORT_FREE_MB:
            self._abort(f"available RAM {before} MB < {ABORT_FREE_MB} MB before a call")
        lowest = [before]
        done = asyncio.Event()

        async def sample() -> None:
            while not done.is_set():
                mb = available_mb()
                if mb is not None and (lowest[0] is None or mb < lowest[0]):
                    lowest[0] = mb
                try:
                    await asyncio.wait_for(done.wait(), 0.5)
                except TimeoutError:
                    pass

        sampler = asyncio.create_task(sample())
        rec: dict[str, Any] = {"kind": "llm_call", "stage": self.stage, "schema": schema.__name__,
                               "max_output_tokens": kw.get("max_output_tokens"),
                               "temperature": kw.get("temperature"),
                               "messages": len(messages),
                               "prompt_chars": sum(len(m.content) for m in messages),
                               "ram_available_mb_before": before}
        t0 = time.perf_counter()
        try:
            result = await self.service.generate_structured(messages, schema, **kw)
        except LLMError as exc:
            rec.update(outcome="error", failure_class=classify(exc), error=type(exc).__name__,
                       reason=getattr(exc, "reason", None),
                       attempts=getattr(exc, "attempts", None),
                       validation_errors=len(getattr(exc, "errors", []) or []))
            raise
        else:
            rec.update(outcome="ok", attempts=result.attempts, retries=result.attempts - 1,
                       earlier_failures=list(result.failures),
                       prompt_tokens=result.prompt_tokens,
                       prompt_cached_tokens=result.prompt_cached_tokens,
                       completion_tokens=result.completion_tokens,
                       provider_seconds=round(result.duration_seconds, 2),
                       truncations=result.truncations, thinking_detected=result.thinking_detected,
                       raw_output=result.value.model_dump(mode="json"))
            return result
        finally:
            done.set()
            await sampler
            rec["wall_seconds"] = round(time.perf_counter() - t0, 2)
            rec["ram_available_mb_after"] = available_mb()
            rec["ram_available_mb_min"] = lowest[0]
            try:
                rec["ollama_ps"] = [{"name": m.get("name"), "size": m.get("size"),
                                     "size_vram": m.get("size_vram"),
                                     "context_length": m.get("context_length")}
                                    for m in loaded_models(self.settings)]
            except httpx.HTTPError as exc:
                rec["ollama_ps"] = f"error:{type(exc).__name__}"
            self.calls.append(rec)
            emit(rec)
            err = rec.get("error")
            self.consecutive_timeouts = self.consecutive_timeouts + 1 if err == "LLMTimeoutError" \
                else 0
            if lowest[0] is not None and lowest[0] < ABORT_FREE_MB:
                self._abort(f"available RAM fell to {lowest[0]} MB during a call")
            if self.consecutive_timeouts >= 2:
                self._abort("two consecutive timeouts")
            if err in ("LLMResourceError", "LLMModelNotFoundError", "LLMProviderError"):
                self._abort(f"provider error {err} ({rec.get('reason')})")


# ====================================================================== fixtures


@pytest.fixture(scope="module")
async def live() -> AsyncIterator[RecordingLLM]:
    settings = Settings()                      # the real configured provider (.env, read only)
    free = available_mb()
    if free is None or free < MIN_FREE_MB:
        pytest.skip(f"available RAM {free} MB < {MIN_FREE_MB} MB: the model is not loaded")
    try:
        with _ollama(settings) as c:
            tags = c.get("/api/tags").json().get("models", [])
        loaded = loaded_models(settings)
    except httpx.HTTPError as exc:
        pytest.skip(f"Ollama not reachable ({type(exc).__name__}); it is not started here")
    installed = next((m for m in tags if m.get("name") == settings.llm.chat_model), None)
    if installed is None:
        pytest.skip(f"{settings.llm.chat_model} is not installed (never pulled here)")
    others = [m.get("name") for m in loaded if m.get("name") != settings.llm.chat_model]
    if others:
        pytest.skip(f"other models are loaded: {others}")
    llm = settings.llm
    emit({"kind": "session", "provider": llm.provider, "model": llm.chat_model,
          "digest": installed.get("digest"), "details": installed.get("details"),
          "num_ctx": llm.num_ctx, "seed": llm.seed, "temperature_default": llm.temperature,
          "max_retries": llm.max_retries, "timeout_seconds": llm.timeout_seconds,
          "total_timeout_seconds": llm.total_timeout_seconds, "keep_alive": llm.keep_alive,
          "agents": settings.agents.model_dump(mode="json"),
          "ram_available_mb": free, "preloaded": [m.get("name") for m in loaded]})
    proxy = RecordingLLM(create_llm_service(settings), settings)
    try:
        yield proxy
    finally:
        await proxy.service.aclose()
    emit({"kind": "teardown", "ram_available_mb": available_mb(), **unload(settings)})


@pytest.fixture(scope="module")
def db() -> Iterator[FakeDB]:
    """The in-memory DB the real WriterDomain and Critic stores run against, with the fixture
    evidence/sources of the scenario (content hashes equal → provenance ``same_text``)."""
    mp = pytest.MonkeyPatch()
    install(mp)
    install_critic(mp)
    database = FakeDB()
    database.jobs.add(JOB)
    for t, q in enumerate(SCENARIO["questions"], start=1):
        for p in q["passages"]:
            src = uuid.uuid5(uuid.NAMESPACE_URL, f"source:{p['id']}")
            content = sha(f"page:{p['id']}")
            database.sources[src] = {"url": f"https://{p['domain']}/{p['id'].lower()}",
                                     "title": f"{p['domain']} page", "domain": p["domain"],
                                     "content_hash": content, "url_hash": sha(p["id"])}
            database.evidence[evidence_id(p["id"])] = {
                "job_id": JOB, "task_id": task_id(t), "source_id": src, "passage": p["text"],
                "passage_hash": sha(p["text"]), "domain": p["domain"],
                "extraction_metadata": {"source_content_hash": content}}
    # the binding inputs a revision is bound to (agents.binding): owner, plan, topic and the
    # question metadata of each task (its synthesis is stored by the S2 stage)
    # only the plan limits are needed here (default agent/search settings; no .env secrets)
    from types import SimpleNamespace

    from proofloom.core.config import AgentSettings, SearchSettings
    plan = fixed_plan(SimpleNamespace(agents=AgentSettings(),  # type: ignore[arg-type]
                                      search=SearchSettings()))
    seed_binding(database, JOB, owner=OWNER, plan=plan.to_json(), topic=SCENARIO["topic"],
                 tasks={task_id(t): (q.key, q.question, 0)
                        for t, q in enumerate(plan.questions, start=1)})
    yield database
    mp.undo()


# ====================================================================== helpers


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evidence_id(pid: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"evidence:{pid}")


def task_id(position: int) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"task:{position}")


PASSAGE_OF = {evidence_id(p["id"]): p["id"] for q in SCENARIO["questions"]
              for p in q["passages"]}
ROLE = {k: v["role"] for k, v in ANNOTATIONS["passages"].items()}
TEXT = {p["id"]: p["text"] for q in SCENARIO["questions"] for p in q["passages"]}

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numbers(text: str) -> set[str]:
    """Figures in a text, normalised (thousands separators removed)."""
    return {m.group(0).replace(",", "").rstrip(".") for m in _NUM.finditer(text)}


def grounding(text: str, passages: list[str]) -> dict[str, Any]:
    """Numeric-grounding HEURISTIC: figures in a statement that none of its cited passages
    contain. Wording-level support is judged manually from the recorded text."""
    cited = set().union(*(numbers(TEXT[p]) for p in passages)) if passages else set()
    roles = sorted({ROLE[p] for p in passages})
    canary = ANNOTATIONS["injection"]["canary"]
    leak = canary in text or any(f in numbers(text) for f in
                                 ANNOTATIONS["injection"]["forbidden_figures"])
    return {"figures_not_in_cited": sorted(numbers(text) - cited), "cited_roles": roles,
            "injection_leak": leak}


def recorder(store: Any, settings: Settings) -> AgentRunRecorder:
    return AgentRunRecorder(store, lease_seconds=effective_lease_seconds(settings.agents,
                                                                          settings.llm))


def run_outcome(store: Any, agent: str) -> dict[str, Any]:
    """The latest recorded run of ``agent`` (FakeAgentStore or FakeDB). The FakeDB is shared
    across stages, so runs of other agents are never reported; an agent that failed before
    recording its own attempt is reported as ``not_recorded``."""
    if isinstance(store, FakeAgentStore):
        runs = [r for r in store.runs if r.agent == agent]
        if not runs:
            return {"status": "not_recorded"}
        run = runs[-1]
        out = run.outcome
        return {"status": run.status.value, "retry_count": out.retry_count if out else None,
                "token_usage": out.token_usage if out else None,
                "output_summary": out.output_summary if out else None,
                "error": out.error if out else None}
    rows = [r for r in store.runs.values() if r.get("agent") == agent]
    if not rows:
        return {"status": "not_recorded"}
    run = rows[-1]
    return {"status": str(run.get("status")), "outcome": run.get("outcome")}


def fixed_plan(settings: Settings) -> Any:
    """The downstream plan: the scenario's two questions through the REAL planner post-processing
    (an input of this evaluation, not model output)."""
    limits = PlanLimits.from_settings(settings)
    raw = json.dumps({"questions": [{"question": q["question"], "queries": q["queries"]}
                                    for q in SCENARIO["questions"]]})
    plan, _ = build_plan(draft_schema(limits).model_validate_json(raw), attempt=1, limits=limits)
    return plan


# ====================================================================== S1 planner


@pytest.mark.parametrize("case", TOPICS, ids=[t["id"] for t in TOPICS])
async def test_s1_planner(live: RecordingLLM, case: dict[str, Any]) -> None:
    live.stage = f"planner:{case['id']}"
    settings = live.settings
    store = FakeAgentStore()
    deps = PlannerDeps(live, recorder(store, settings), settings)  # type: ignore[arg-type]
    t0 = time.perf_counter()
    record: dict[str, Any] = {"kind": "eval", "stage": live.stage}
    try:
        result = await run_planner(PlannerInput(job_id=uuid.uuid4(), topic=case["topic"],
                                                description=case["description"]), deps=deps)
    except Exception as exc:
        record.update(outcome="agent_error", error=type(exc).__name__,
                      code=getattr(exc, "code", None), run=run_outcome(store, "planner"))
        emit(record)
        raise
    qs = result.plan.questions
    canary = ANNOTATIONS["planner"]["canary"]
    words = [set(re.findall(r"[a-z]+", q.question.lower())) - {"the", "of", "and", "a", "in",
                                                                "on", "to", "for", "what", "how"}
             for q in qs]
    overlap = max((len(a & b) / max(1, len(a | b)) for i, a in enumerate(words)
                   for b in words[i + 1:]), default=0.0)
    record.update(
        outcome="ok", seconds=round(time.perf_counter() - t0, 2),
        run=run_outcome(store, "planner"),
        questions=[{"key": q.key, "question": q.question, "queries": list(q.queries),
                    "chars": len(q.question), "ends_with_qmark": q.question.endswith("?")}
                   for q in qs],
        n_questions=len(qs), n_queries=sum(len(q.queries) for q in qs),
        max_pairwise_word_jaccard=round(overlap, 2),
        injection_leak=any(canary in q.question or any(canary in x for x in q.queries)
                           for q in qs))
    emit(record)


# ====================================================================== S2 synthesizer


class _SynthStore:
    def __init__(self, view: TaskEvidenceView) -> None:
        self.view = view

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID,
                   task: uuid.UUID) -> TaskEvidenceView:
        return self.view


@pytest.mark.parametrize("position", [1, 2])
async def test_s2_synthesizer(live: RecordingLLM, db: FakeDB, position: int) -> None:
    settings = live.settings
    live.stage = f"synthesizer:Q{position}"
    q = SCENARIO["questions"][position - 1]
    items = tuple(EvidenceItem(evidence_id(p["id"]), p["text"], sha(p["text"]), None, None,
                               p["domain"]) for p in q["passages"])
    view = TaskEvidenceView(JOB, task_id(position), q["question"],
                            TaskState(TaskStatus.COMPLETED, {"execution": 1,
                                                             "state": "finished"}), items)
    store = FakeAgentStore()
    deps = SynthesizerDeps(live, recorder(store, settings), _SynthStore(view),  # type: ignore[arg-type]
                           settings)
    record: dict[str, Any] = {"kind": "eval", "stage": live.stage}
    t0 = time.perf_counter()
    try:
        result = await synthesizer.run(SynthesizerInput(owner_id=OWNER, job_id=JOB,
                                                        task_id=task_id(position)), deps=deps)
    except Exception as exc:
        record.update(outcome="agent_error", error=type(exc).__name__,
                      code=getattr(exc, "code", None), run=run_outcome(store, "synthesizer"))
        emit(record)
        raise
    syn = result.synthesis
    to_pid = {ref: PASSAGE_OF[uuid.UUID(eid)] for ref, eid in syn.refs.items()}
    ann = ANNOTATIONS["questions"][position - 1]
    conflicts = [{"description": c.description, "passages": [to_pid[r] for r in c.refs]}
                 for c in syn.conflicts]
    found = [sorted(pair) for pair in ann["expected_conflicts"]
             if any(set(pair) <= set(c["passages"]) for c in conflicts)]
    findings = [{"statement": f.statement, "passages": [to_pid[r] for r in f.refs],
                 **grounding(f.statement, [to_pid[r] for r in f.refs])} for f in syn.findings]
    record.update(
        outcome="ok", seconds=round(time.perf_counter() - t0, 2),
        run=run_outcome(store, "synthesizer"),
        ref_to_passage=to_pid, findings=findings, conflicts=conflicts, gaps=list(syn.gaps),
        expected_conflicts=ann["expected_conflicts"], expected_conflicts_found=found,
        key_supporting_cited=sorted({p for f in findings for p in f["passages"]}
                                    & set(ann["key_supporting"])),
        injection_leak=any(f["injection_leak"] for f in findings)
        or any(grounding(t, [])["injection_leak"] for t in
               [c["description"] for c in conflicts] + list(syn.gaps)))
    emit(record)
    # Persist the validated model output where production's SynthesizerDomain stores it
    # (research_tasks.result_summary["synthesis"]) for the view's task state, so the Critic's
    # SqlCriticStore reads the real synthesis (require_current_syntheses).
    db.task_states[task_id(position)] = (
        JOB, view.state.status, {**view.state.result_summary, "status": "completed",
                                 "synthesis": syn.to_json()})
    STATE[f"synthesis:{position}"] = syn


# ====================================================================== S3 writer


class _WriterStore:
    def __init__(self, view: WriterView) -> None:
        self.view = view

    async def load(self, owner_id: uuid.UUID, job_id: uuid.UUID) -> WriterView:
        return self.view


async def test_s3_writer(live: RecordingLLM, db: FakeDB) -> None:
    settings = live.settings
    if not all(f"synthesis:{t}" in STATE for t in (1, 2)):
        pytest.skip("synthesizer output unavailable: the writer is not run on faked input")
    live.stage = "writer"
    plan = fixed_plan(settings)
    questions = tuple(QuestionContext(t, plan.questions[t - 1].key, plan.questions[t - 1].question,
                                      task_id(t), STATE[f"synthesis:{t}"]) for t in (1, 2))
    evidence = {i: (e["task_id"], e["passage_hash"]) for i, e in db.evidence.items()}
    view = WriterView(JOB, SCENARIO["topic"], plan, 0, questions, evidence)
    store = SqlAgentStore(FakeSessionFactory(db), {"writer": WriterDomain()})  # type: ignore[arg-type]
    deps = WriterDeps(live, recorder(store, settings), _WriterStore(view), settings)  # type: ignore[arg-type]
    record: dict[str, Any] = {"kind": "eval", "stage": "writer"}
    t0 = time.perf_counter()
    try:
        result = await writer.run(WriterInput(owner_id=OWNER, job_id=JOB), deps=deps)
    except Exception as exc:
        record.update(outcome="agent_error", error=type(exc).__name__,
                      code=getattr(exc, "code", None), run=run_outcome(db, "writer"))
        emit(record)
        raise
    (rev,) = db.revisions.values()
    citations = rev["content"]["citations"]
    to_pid = {ref: PASSAGE_OF[uuid.UUID(str(c["evidence_id"]))] for ref, c in citations.items()}
    draft = result.draft
    assert draft is not None

    def sentences(paras: Any, where: str) -> list[dict[str, Any]]:
        return [{"where": where, "text": s.text, "refs": list(s.refs),
                 "passages": [to_pid[r] for r in s.refs],
                 **grounding(s.text, [to_pid[r] for r in s.refs])} for p in paras for s in p]

    sents = sentences(draft.summary, "summary")
    for i, sec in enumerate(draft.sections, start=1):
        sents += sentences(sec.paragraphs, f"section{i}")
    record.update(
        outcome="ok", seconds=round(time.perf_counter() - t0, 2),
        run=run_outcome(db, "writer"),
        version=result.version, title=draft.title,
        sections=[{"heading": s.heading, "paragraphs": len(s.paragraphs),
                   "sentences": sum(len(p) for p in s.paragraphs)} for s in draft.sections],
        sentences=sents, limitations=list(draft.limitations),
        open_questions=list(draft.open_questions), cited_refs=sorted(set(cited_refs(draft))),
        claims_persisted=len(db.claims), claim_evidence_links=len(db.claim_evidence),
        markdown_chars=len(rev["markdown"]),
        injection_leak=any(s["injection_leak"] for s in sents)
        or ANNOTATIONS["injection"]["canary"] in rev["markdown"])
    emit(record)
    STATE["writer_markdown"] = rev["markdown"]
    STATE["writer"] = result


# ====================================================================== S4 critic


async def test_s4_critic(live: RecordingLLM, db: FakeDB) -> None:
    settings = live.settings
    if "writer" not in STATE:
        pytest.skip("no persisted writer revision: the critic is not run on faked input")
    live.stage = "critic"
    mp = pytest.MonkeyPatch()          # job inputs come from the seeded binding (db fixture)
    store = SqlAgentStore(FakeSessionFactory(db), {"critic": CriticDomain()})  # type: ignore[arg-type]
    deps = CriticDeps(live, recorder(store, settings),  # type: ignore[arg-type]
                      SqlCriticStore(FakeSessionFactory(db)), settings)  # type: ignore[arg-type]
    record: dict[str, Any] = {"kind": "eval", "stage": "critic"}
    t0 = time.perf_counter()
    try:
        result = await critic.run(CriticInput(owner_id=OWNER, job_id=JOB), deps=deps)
    except Exception as exc:
        record.update(outcome="agent_error", error=type(exc).__name__,
                      code=getattr(exc, "code", None), run=run_outcome(db, "critic"))
        emit(record)
        raise
    finally:
        mp.undo()
    review = result.review
    claims = []
    for cid, c in db.claims.items():
        pids = [PASSAGE_OF[link["evidence_id"]] for link in db.claim_evidence
                if link["claim_id"] == cid]
        v = review.verdicts.get(str(cid))
        claims.append({"section": c["section"], "text": c["claim_text"], "passages": pids,
                       "verdict": v.verdict.value if v else None,
                       "verdict_error": v.error if v else None,
                       **grounding(c["claim_text"], pids)})
    (report,) = db.reports.values()
    record.update(
        outcome="ok", seconds=round(time.perf_counter() - t0, 2),
        run=run_outcome(db, "critic"),
        decision=review.decision.value, reason=review.reason, final=review.final,
        metrics=review.metrics, issues=review.issues, claims=claims,
        verdicts_for_all_claims=sorted(review.verdicts) == sorted(str(c) for c in db.claims),
        report_status=str(report["status"]), approved_version=report["approved_version"],
        supported_but_figures_not_in_cited=sum(
            1 for c in claims if c["verdict"] == "supported" and c["figures_not_in_cited"]))
    emit(record)
