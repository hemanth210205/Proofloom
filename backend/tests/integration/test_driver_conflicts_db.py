"""Driver regression for the Phase 4.8 Critic corrections, against the real PostgreSQL
``_test`` database: the sequential driver over the REAL agents (``LiveAgents``) with plan
approval, Stage 5, Synthesizer (stale v1 → reopened as v2), Writer and Critic (deterministic
conflicts + fail-closed synthesis checks). Scripted LLM (by output schema), search and
fetcher — no Ollama, no network.

The fetched pages (tests.integration.test_researcher_db.page) state 21 percent (survey 1) and
22 percent (survey 2) for RQ-001; the scripted Synthesizer reports that as a conflict.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from typing import Any

import pytest

from proofloom.agents.conflicts import ACKNOWLEDGED, ONE_SIDED
from proofloom.agents.driver import run_job
from proofloom.agents.errors import AgentError
from proofloom.database.session import Database
from proofloom.llm.errors import LLMUnavailableError
from proofloom.llm.types import ChatMessage, GenerationOptions, LLMResponse
from tests.integration.test_driver_db import Rig, SchemaProvider, new_job
from tests.integration.test_researcher_db import Q1, fetch

pytestmark = pytest.mark.integration

CONFLICT = "Survey 1 reports 21 percent but survey 2 reports 22 percent."
_EVIDENCE = re.compile(r'<evidence ref="(E\d+)"[^>]*>\n(.*?)\n</evidence>', re.S)
_FINDING = re.compile(r'<finding refs="(T1-E\d+)">\n(.*?)\n</finding>', re.S)


class ConflictProvider(SchemaProvider):
    """Q1's synthesis reports the 21 vs 22 percent conflict; the Writer states the 21 side
    (``both``: also the 22 side). Everything else as ``SchemaProvider``."""

    def __init__(self, *, both: bool = False, **kw: Any) -> None:
        super().__init__(**kw)
        self.both = both

    async def chat(self, messages: Sequence[ChatMessage], *, options: GenerationOptions,
                   json_schema: dict[str, Any] | None = None,
                   timeout_seconds: float | None = None) -> LLMResponse:
        title = (json_schema or {}).get("title", "")
        user = messages[-1].content
        if title == "SynthDraft" and Q1 in user:
            self.calls.append(title)
            if title in self.fail:
                raise self.fail[title]
            refs = {pct: ref for ref, text in _EVIDENCE.findall(user)
                    for pct in ("21", "22") if f"{pct} percent" in text}
            content = json.dumps({
                "findings": [{"statement": f"Survey reports {p} percent.", "refs": [r]}
                             for p, r in sorted(refs.items())],
                "conflicts": [{"description": CONFLICT, "refs": [refs["21"], refs["22"]]}],
                "gaps": []})
        elif title == "WriterSectionsDraft":
            self.calls.append(title)
            by = {pct: ref for ref, text in _FINDING.findall(user)
                  for pct in ("21", "22") if f"{pct} percent" in text}
            # the claims state the period the pages give (2026), so they are ALIGNED (D3)
            s1 = [{"text": "Efficiency rose to 21 percent in 2026.", "refs": [by["21"]]}]
            if self.both:
                s1.append({"text": "A second survey found 22 percent efficiency in 2026.",
                           "refs": [by["22"]]})
            content = json.dumps({"sections": [{"paragraphs": [s1]}, {"paragraphs": [[
                {"text": "Tandem modules lead.", "refs": ["T2-E1"]}]]}]})
        elif title == "WriterSummaryDraft":
            self.calls.append(title)
            content = json.dumps({"title": "Solar 2026", "summary": [[
                {"text": "Tandem modules lead the market.", "refs": ["T2-E1"]}]]})
        else:
            return await super().chat(messages, options=options, json_schema=json_schema,
                                      timeout_seconds=timeout_seconds)
        return LLMResponse(content=content, model=self.model, done_reason="stop",
                           prompt_tokens=10, completion_tokens=10, total_seconds=0.01)


async def tasks_of(pg: Any, job: uuid.UUID) -> dict[str, uuid.UUID]:
    return {k: t for t, k in await fetch(pg, "SELECT id, question_key FROM research_tasks "
                                             "WHERE job_id = %s", job)}


async def critic_state(pg: Any, job: uuid.UUID) -> dict[str, Any]:
    return {
        "runs": await fetch(pg, "SELECT execution_key, status::text FROM agent_runs WHERE "
                                "job_id = %s AND agent_name = 'critic' ORDER BY execution_key",
                            job),
        "events": await fetch(pg, "SELECT idempotency_key FROM research_events WHERE "
                                  "job_id = %s AND agent_name = 'critic' ORDER BY seq", job),
        "revision": await fetch(pg, "SELECT rv.critic_review, rv.critic_score, "
                                    "rv.unresolved_issues FROM report_revisions rv JOIN "
                                    "reports r ON r.id = rv.report_id WHERE r.job_id = %s",
                                job),
        "claims": await fetch(pg, "SELECT id, verification_status::text, confidence_score "
                                  "FROM research_claims WHERE job_id = %s ORDER BY id", job),
        "report": await fetch(pg, "SELECT status::text, approved_version FROM reports "
                                  "WHERE job_id = %s", job)}


def issue_codes(state: dict[str, Any]) -> list[str]:
    ((review, _, _),) = state["revision"]
    return sorted(i["code"] for i in review["issues"])


# ---------------------------------------------------------------- full driver path


async def test_driver_persists_a_one_sided_conflict_despite_supported_verdicts(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, "d1")
    rig = Rig(database, ConflictProvider())                       # every verdict "supported"
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert (result.stage, result.tasks, result.version, result.score) == (
        "revision_requested", 2, 1, 90)
    s = await critic_state(pg, job)
    assert issue_codes(s) == [ONE_SIDED] and s["report"] == [("draft", None)]
    ((review, score, unresolved),) = s["revision"]
    assert score == 90 and review["decision"] == "revise"
    assert [i["code"] for i in unresolved] == [ONE_SIDED]
    assert all(status == "supported" for _, status, _ in s["claims"])   # model said so


async def test_driver_approves_when_both_sides_are_stated_and_disclosed(
        pg: Any, database: Database) -> None:
    owner, job = await new_job(pg, "d2")
    rig = Rig(database, ConflictProvider(both=True))
    result = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert (result.stage, result.version, result.score) == ("approved", 1, 98)
    s = await critic_state(pg, job)
    assert issue_codes(s) == [ACKNOWLEDGED] and s["report"] == [("approved", 1)]


@pytest.mark.parametrize("old_version", ["synthesizer.v1", "synthesizer.v2"])
async def test_driver_recovers_after_a_stale_synthesis_refusal(
        pg: Any, database: Database, old_version: str) -> None:
    """1. run → the Critic's LLM is down → verification_pending (attempt a1, not final);
    2. the stored T1 synthesis becomes synthesizer.v1 → a standalone Critic is refused and
       writes nothing; 3. resume → the Synthesizer stage reopens T1 as v2 (T2 is reused),
       the Writer is skipped (revision 1 exists), the Critic reopens as a2 and persists the
       one-sided conflict. Not stuck."""
    owner, job = await new_job(pg, f"d3{old_version[-1]}")
    provider = ConflictProvider(fail={"CriticVerdicts": LLMUnavailableError("down")})
    rig = Rig(database, provider)
    first = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert first.stage == "verification_pending"
    tasks = await tasks_of(pg, job)
    t1 = tasks["RQ-001"]
    await pg.execute("UPDATE research_tasks SET result_summary = jsonb_set(result_summary, "
                     "'{synthesis,prompt_version}', to_jsonb(%s::text)) "
                     "WHERE id = %s", (old_version, t1))
    await pg.commit()
    before = await critic_state(pg, job)
    calls = len(provider.calls)
    with pytest.raises(AgentError) as err:                        # standalone Critic
        await rig.agents.critique(owner, job)
    assert err.value.code == "synthesis_outdated"
    assert len(provider.calls) == calls and await critic_state(pg, job) == before

    provider.fail.clear()                                         # the LLM is back
    synth_before = provider.count("SynthDraft")
    second = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    # T1 was regenerated AFTER revision 1 was written: revision 1 is no longer bound to its
    # inputs (critical, P7), so the Critic asks for a new revision instead of approving
    assert (second.stage, second.version) == ("revision_requested", 1)
    assert provider.count("SynthDraft") == synth_before + 1       # only T1 regenerated
    assert provider.count("WriterSectionsDraft") == 1             # revision 1 reused
    synth_runs = await fetch(pg, "SELECT execution_key FROM agent_runs WHERE job_id = %s AND "
                                 "agent_name = 'synthesizer' ORDER BY execution_key", job)
    assert sorted(k for (k,) in synth_runs) == sorted(
        [f"synth:{t1}:x1:a1", f"synth:{t1}:x1:a2", f"synth:{tasks['RQ-002']}:x1:a1"])
    ((summary,),) = await fetch(pg, "SELECT result_summary FROM research_tasks WHERE id = %s",
                                t1)
    assert summary["synthesis"]["prompt_version"] == "synthesizer.v3"
    assert [s["prompt_version"] for s in summary["synthesis_superseded"]] == [old_version]
    s = await critic_state(pg, job)
    assert s["runs"] == [("critic:v1:a1", "succeeded"), ("critic:v1:a2", "succeeded")]
    assert {ONE_SIDED, "revision_binding_mismatch"} <= set(issue_codes(s))
    third = await run_job(owner, job, deps=rig.deps, auto_approve=True)   # final: reused
    assert (third.stage, third.score) == ("revision_requested", second.score)
    assert (await critic_state(pg, job))["runs"] == s["runs"]


async def test_driver_recovers_a_deleted_synthesis_on_a_cited_task(
        pg: Any, database: Database) -> None:
    """A standalone ``critique`` refuses a cited task's DELETED synthesis
    (``synthesis_missing``); the next driver run's Synthesizer stage reopens it over the same
    persisted evidence (no Stage 5 rerun — that stays refused with ``evidence_cited``), and
    the Critic then evaluates the regenerated v2 result."""
    owner, job = await new_job(pg, "d4")
    rig = Rig(database, ConflictProvider(fail={"CriticVerdicts": LLMUnavailableError("x")}))
    assert (await run_job(owner, job, deps=rig.deps, auto_approve=True)).stage \
        == "verification_pending"
    t1 = (await tasks_of(pg, job))["RQ-001"]
    rev_sql = "SELECT rv.version, rv.content::text, rv.markdown FROM report_revisions rv " \
              "JOIN reports r ON r.id = rv.report_id WHERE r.job_id = %s ORDER BY rv.version"
    revisions = await fetch(pg, rev_sql, job)
    await pg.execute("UPDATE research_tasks SET result_summary = result_summary - "
                     "'synthesis' WHERE id = %s", (t1,))
    await pg.commit()
    with pytest.raises(AgentError) as err:
        await rig.agents.critique(owner, job)
    assert err.value.code == "synthesis_missing"
    evidence = await fetch(pg, "SELECT id, passage_hash FROM evidence WHERE task_id = %s "
                               "ORDER BY id", t1)
    rig.provider.fail.clear()
    synth_before = rig.provider.count("SynthDraft")
    resumed = await run_job(owner, job, deps=rig.deps, auto_approve=True)
    assert (resumed.stage, resumed.version) == ("revision_requested", 1)   # P7: rebind
    assert rig.provider.count("SynthDraft") == synth_before + 1    # only T1 regenerated
    assert rig.provider.count("WriterSectionsDraft") == 1          # revision 1 reused
    ((summary,),) = await fetch(pg, "SELECT result_summary FROM research_tasks WHERE id = %s",
                                t1)
    assert summary["synthesis"]["prompt_version"] == "synthesizer.v3"
    assert summary["synthesis"]["attempt"] == 2
    assert await fetch(pg, "SELECT id, passage_hash FROM evidence WHERE task_id = %s "
                           "ORDER BY id", t1) == evidence        # same evidence
    s = await critic_state(pg, job)
    assert s["runs"] == [("critic:v1:a1", "succeeded"), ("critic:v1:a2", "succeeded")]
    assert {ONE_SIDED, "revision_binding_mismatch"} <= set(issue_codes(s))
    assert s["report"] == [("draft", None)]
    assert await fetch(pg, rev_sql, job) == revisions             # revision 1 byte-identical
    tasks = await tasks_of(pg, job)
    synth_keys = sorted(k for (k,) in await fetch(
        pg, "SELECT execution_key FROM agent_runs WHERE job_id = %s AND "
            "agent_name = 'synthesizer'", job))
    assert synth_keys == sorted([f"synth:{t1}:x1:a1", f"synth:{t1}:x1:a2",
                                 f"synth:{tasks['RQ-002']}:x1:a1"])   # only T1 regenerated
    # Stage 5 refetch of the cited task stays refused
    from proofloom.agents import researcher
    from proofloom.research.store import TaskNotRunnableError
    with pytest.raises(TaskNotRunnableError, match="evidence_cited"):
        await researcher.run(
            researcher.ResearcherInput(owner_id=owner, job_id=job, task_id=t1, rerun=True),
            deps=researcher.ResearcherDeps(rig.agents.acquisition,
                                           rig.agents.researcher_store, rig.agents.settings))
