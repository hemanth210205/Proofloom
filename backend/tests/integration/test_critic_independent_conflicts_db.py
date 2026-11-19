"""Independent numerical-conflict detection (Phase 4.8, plan r3) on the real ``_test`` DB.

The live synthesizer.v3 run synthesized T1 with ``conflicts=[]`` although its two cited
passages disagree (1,240 households installed vs 980 completed installations); the Critic
approved. Here the same chain runs through the real SQL paths (``World`` from
``test_critic_conflicts_db``: Planner → Researcher/Stage 5 → Synthesizer → UNCHANGED Writer →
Critic) with Varnholt-style pages — proper nouns, stage words and explicit years in the
measurement sentences, so the independent detector can compare them. (The solar pages of the
existing file have no proper nouns and are intentionally never comparable.)

T1 is synthesized with ``conflicts=[]`` unless a test says otherwise. Tampering uses
``SET LOCAL session_replication_role = replica`` in one transaction.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

from proofloom.agents import synthesizer
from proofloom.agents.conflicts import ACKNOWLEDGED, ONE_SIDED, UNDISCLOSED
from proofloom.agents.decide import Decision
from proofloom.agents.recorder import AgentRunRecorder
from proofloom.agents.sql_store import SqlAgentStore
from proofloom.agents.synthesizer import (
    SqlSynthesizerStore,
    SynthesizerDeps,
    SynthesizerDomain,
    SynthesizerInput,
)
from proofloom.database.session import Database
from proofloom.search.types import RawHit
from proofloom.tools.fetcher import FetchResult
from tests.integration.test_critic_conflicts_db import World, codes
from tests.integration.test_researcher_db import Harness, fetch, settings, url
from tests.unit.agents_fakes import llm_service
from tests.unit.research_fakes import Script
from tests.unit.search_fakes import ScriptedProvider

pytestmark = pytest.mark.integration

LEASE = 60.0
CONFLICTS = (ONE_SIDED, UNDISCLOSED, ACKNOWLEDGED)
# Page id = URL number (unique per page, so worlds of one test never share a URL).
PAGES = {
    # T1 — installations (S1/S2 of the live scenario, on solar so Stage 5 ranks them)
    11: "In its year-end statement, the Varnholt town council reported that 1,240 households "
        "installed solar panels under the 2026 solar subsidy programme. The council had "
        "approved 1,500 applications in total.",
    12: "An audit by the Regional Energy Office counted 980 completed solar panel "
        "installations under Varnholt's 2026 solar subsidy programme. The audit attributed "
        "the shortfall to a shortage of certified solar installers.",
    13: "A survey by the Regional Energy Office counted 1,100 completed solar panel "
        "installations under Varnholt's 2026 solar subsidy programme.",
    14: "An audit by the Regional Energy Office counted 980 completed solar farm inspections "
        "under Varnholt's 2026 solar subsidy programme.",                     # other metric
    15: "An audit by the Regional Energy Office counted 980 approved solar panel "
        "installations under Varnholt's 2026 solar subsidy programme.",       # other stage
    16: "An audit by the Regional Energy Office counted 980 completed solar panel "
        "installations under Brindle's 2026 solar subsidy programme.",        # other town
    17: "An audit by the Regional Energy Office counted 980 completed solar panel "
        "installations under Varnholt's 2025 solar subsidy programme.",       # other year
    18: "A second review by the Regional Energy Office counted 980 completed solar panel "
        "installations under Varnholt's 2026 solar subsidy programme.",       # equal to 12
    19: "In 2026, Varnholt installed 1,240 solar panels. In 2026, Varnholt received 1,500 "
        "solar applications.",                                                 # user's example
    20: "In 2026, Varnholt completed 980 solar panel installations.",
    21: "The Varnholt town council approved 1,240 solar panel installations under the 2026 "
        "solar subsidy programme.",                                     # entity: installations
    22: "The Varnholt town council approved 980 solar panel applications under the 2026 "
        "solar subsidy programme.",                                     # entity: applications
    # T2 — programme money (unchanged roles: budget vs paid, no proper nouns)
    31: "The most efficient solar module types programme had a budget of 3.1 million euros "
        "in 2026.",
    32: "By December 2026 the most efficient solar module types programme had paid out "
        "2,900,000 euros.",
}
C1240 = ("The Varnholt town council reported that 1,240 households installed solar panels "
         "under the 2026 solar subsidy programme.")
C980 = ("The Regional Energy Office counted 980 completed solar panel installations under "
        "Varnholt's 2026 solar subsidy programme.")
C1100 = ("A survey by the Regional Energy Office counted 1,100 completed solar panel "
         "installations under Varnholt's 2026 solar subsidy programme.")
INSTALLS = "The sources disagree on installations: 1,240 versus 980."
GAP = "The difference between the 1,240 and 980 installation figures is not explained."


def page(i: int) -> FetchResult:
    body = f"Solar subsidy report\n\n{PAGES[i]}".encode()
    return FetchResult(url=url(i), final_url=url(i), status=200, content_type="text/plain",
                       charset="utf-8", body=body)


class VarnholtWorld(World):
    """``World`` with the pages above: T1 = ``t1_pages``, T2 = the money pages."""

    def __init__(self, db: Database, t1_pages: tuple[int, ...] = (11, 12)) -> None:
        self.db = db
        q1 = [RawHit(url(i)) for i in t1_pages]
        self.h = Harness(db, ScriptedProvider([q1] * 2 + [[RawHit(url(31)), RawHit(url(32))]]))
        self.h.fetcher.scripts.update({url(i): Script(page(i)) for i in (*t1_pages, 31, 32)})

    async def synthesize(self, task: uuid.UUID, conflicts: list[tuple[str, list[str]]], *,
                         force: bool = False, gaps: tuple[str, ...] = ()) -> Any:
        if not gaps:
            return await super().synthesize(task, conflicts, force=force)
        findings = [{"statement": f"Finding {chr(64 + n)}.", "refs": [f"E{n}"]}
                    for n in range(1, len(self.rows[task]) + 1)]
        reply = json.dumps({"findings": findings, "gaps": list(gaps), "conflicts": [
            {"description": d, "refs": [self.ref(task, f) for f in figs]}
            for d, figs in conflicts]})
        service, _ = llm_service([reply])
        store = SqlAgentStore(self.db.session_factory, {"synthesizer": SynthesizerDomain()})
        return await synthesizer.run(
            SynthesizerInput(owner_id=self.owner, job_id=self.job, task_id=task),
            deps=SynthesizerDeps(service, AgentRunRecorder(store, lease_seconds=LEASE),
                                 SqlSynthesizerStore(self.db.session_factory), settings()),
            force=force)


async def vworld(pg: Any, db: Database, tag: str, t1_pages: tuple[int, ...] = (11, 12), *,
                 t1: list[tuple[str, list[str]]] | None = None,
                 gaps: tuple[str, ...] = ()) -> VarnholtWorld:
    w = await VarnholtWorld(db, t1_pages).build(pg, tag)
    assert len(w.rows[w.t1]) == len(t1_pages)                    # every page became evidence
    await w.synthesize(w.t1, t1 or [], gaps=gaps)                # live v3: conflicts=[]
    await w.synthesize(w.t2, [])
    return w


async def tamper(pg: Any, sql: str, *args: Any) -> None:
    await pg.execute("SET LOCAL session_replication_role = replica")
    await pg.execute(sql, args)
    await pg.commit()


# ---------------------------------------------------------------- live replay (cases 1, 2, 4)


async def test_live_replay_conflicts_empty_is_caught_and_not_approved(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "lr")
    stored = (await fetch(pg, "SELECT result_summary FROM research_tasks WHERE id = %s",
                          w.t1))[0][0]
    assert stored["synthesis"]["conflicts"] == []                 # the Synthesizer missed it
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    s0 = await w.persisted(pg)
    assert s0["content"]["draft"]["limitations"] == []            # nothing for the Writer
    result = await w.review(pg)                                   # every verdict "supported"
    s = await w.persisted(pg)
    assert codes(result.review) == [UNDISCLOSED] and result.decision is Decision.REVISE
    (issue,) = s["review"]["issues"]
    assert (issue["severity"], issue["code"]) == ("major", UNDISCLOSED)
    assert issue["target"].startswith("conflict:")
    assert (s["score"], s["status"], s["approved"]) == (90, "draft", None)
    assert [i["code"] for i in s["unresolved"]] == [UNDISCLOSED]
    assert (s["content"], s["markdown"]) == (s0["content"], s0["markdown"])   # immutable


# ---------------------------------------------------------------- case 3: one side via relevance


async def test_one_figure_stated_with_both_passages_cited_is_one_sided(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "os")
    await w.write([(C1240, ["1,240", "980"])])                    # 980 relevant, unstated
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert codes(result.review) == [ONE_SIDED] and result.decision is Decision.REVISE
    assert (s["score"], s["status"], s["approved"]) == (90, "draft", None)


VERBOSE = ("The Varnholt 2026 solar subsidy programme saw 1,240 households install solar "
           "panels, according to the town council's year-end statement.")


async def test_verbose_live_claim_citing_both_passages_is_one_sided(
        pg: Any, database: Database) -> None:
    """The live L1 wording: its descriptor overlap with the 980 page is below 0.5, so only
    the claim fallback (same stage, subject and period; the 980 page's counted entity and core
    named by the claim) aligns it. One side stated, the other contradicts it → one-sided."""
    w = await vworld(pg, database, "vb")
    await w.write([(VERBOSE, ["1,240", "980"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert codes(result.review) == [ONE_SIDED] and result.decision is Decision.REVISE
    (issue,) = s["review"]["issues"]
    assert (issue["severity"], issue["code"]) == ("major", ONE_SIDED)
    assert (s["score"], s["status"], s["approved"]) == (90, "draft", None)


# ---------------------------------------------------------------- case 5: disclosed → minor


async def test_disclosed_then_resynthesized_without_conflicts_is_acknowledged(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "ak", t1=[(INSTALLS, ["1,240", "980"])])
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    assert (await w.persisted(pg))["content"]["draft"]["limitations"] == [
        "Conflicting evidence: " + INSTALLS]
    await w.synthesize(w.t1, [], force=True)                      # now conflicts=[]
    result = await w.review(pg)
    s = await w.persisted(pg)
    # the independent path still classifies the pair (acknowledged); the regeneration after
    # the write leaves revision 1 unbound (critical, P7): a new revision is required
    assert ACKNOWLEDGED in codes(result.review)
    assert "revision_binding_mismatch" in codes(result.review)
    assert result.decision is Decision.REVISE and (s["status"], s["approved"]) == ("draft", None)


# ---------------------------------------------------------------- case 6: open questions only


async def test_figures_only_in_open_questions_stay_major(pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "oq", gaps=(GAP,))
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    draft = (await w.persisted(pg))["content"]["draft"]
    assert draft["limitations"] == [] and GAP in draft["open_questions"]
    result = await w.review(pg)
    assert UNDISCLOSED in codes(result.review) and result.decision is Decision.REVISE


# ---------------------------------------------------------------- case 7 + adversarial: no conflict


def restated(i: int) -> str:
    """Page ``i``'s figure sentence as a claim: "The Regional Energy Office counted …"."""
    return PAGES[i].split(" by ", 1)[1].replace("the Regional", "The Regional")


@pytest.mark.parametrize(("other", "tag"), [(14, "metric"), (15, "stage"), (16, "subject"),
                                            (17, "period")])
async def test_not_comparable_pairs_raise_nothing(
        pg: Any, database: Database, other: int, tag: str) -> None:
    w = await vworld(pg, database, f"nc{tag}", (11, other))
    await w.write([(C1240, ["1,240"]), (restated(other), ["980"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert not set(codes(result.review)) & set(CONFLICTS)
    assert result.decision is Decision.APPROVE and (s["score"], s["status"]) == (100, "approved")


async def test_an_equal_pair_raises_nothing_and_is_no_agreement_signal(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "eq", (12, 18))
    await w.write([(C980, ["An audit"]), (PAGES[18], ["second review"])])   # 980 = 980
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert not set(codes(result.review)) & set(CONFLICTS)
    assert result.decision is Decision.APPROVE and (s["score"], s["status"]) == (100, "approved")


# ---------------------------------------------------------------- case 9: uncited side


async def test_an_uncited_passage_never_enters_the_pool(pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "uc")
    await w.write([(C1240, ["1,240"])])                           # 980 page: evidence, uncited
    result = await w.review(pg)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE


# ---------------------------------------------------------------- cases 10, 11: integrity


@pytest.mark.parametrize("kind", ["other_job", "other_task", "passage", "empty", "missing"])
async def test_foreign_tampered_or_missing_rows_raise_the_critical_issue_only(
        pg: Any, database: Database, kind: str) -> None:
    w = await vworld(pg, database, f"t{kind[:4]}")
    await w.write([(C1240, ["1,240"]), (C980, ["980"])])
    eid = w.eid(w.t1, "980")
    if kind == "other_job":
        other = await vworld(pg, database, "tx", (13,))
        await tamper(pg, "UPDATE evidence SET job_id = %s, task_id = %s WHERE id = %s",
                     other.job, other.t1, eid)
    elif kind == "other_task":
        await tamper(pg, "UPDATE evidence SET task_id = %s WHERE id = %s", w.t2, eid)
    elif kind == "passage":                                       # hash no longer matches
        await tamper(pg, "UPDATE evidence SET passage = replace(passage, '980', '1,240') "
                         "WHERE id = %s", eid)
    elif kind == "empty":
        await tamper(pg, "UPDATE evidence SET passage = '' WHERE id = %s", eid)
    else:
        await tamper(pg, "DELETE FROM evidence WHERE id = %s", eid)
    result = await w.review(pg)
    found = set(codes(result.review))
    assert found & {"foreign_ref", "evidence_hash_mismatch", "unresolvable_ref"}
    assert not found & set(CONFLICTS)
    assert result.decision is not Decision.APPROVE
    s = await w.persisted(pg)
    assert (s["status"], s["approved"]) != ("approved", 1)


# ---------------------------------------------------------------- adversarial: alignment


async def test_users_example_unanchored_figure_is_never_paired(
        pg: Any, database: Database) -> None:
    """Page 19 holds 1,240 installed (would conflict with 980) and 1,500 applications; the
    report cites it only for the applications, so nothing is flagged."""
    w = await vworld(pg, database, "ue", (19, 20))
    await w.write([("In 2026, Varnholt received 1,500 solar applications.", ["1,500"]),
                   ("In 2026, Varnholt completed 980 solar panel installations.", ["980"])])
    result = await w.review(pg)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE


async def test_a_passage_cited_only_for_a_figure_free_claim_is_not_one_sided(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "ff")
    await w.write([("The Varnholt town council published a year-end statement.", ["1,240"]),
                   (C980, ["980"])])
    result = await w.review(pg)
    assert codes(result.review) == [] and result.decision is Decision.APPROVE


async def test_approved_installations_vs_approved_applications_is_no_conflict(
        pg: Any, database: Database) -> None:
    """Each page cited and stated by its own claim, so each claim anchors only its own row.
    ``compare`` alone would call 1,240 vs 980 a conflict (same stage {intent}, overlap 3/5);
    the pair-time stage-noun entity veto keeps it out: no issue, the report approves."""
    w = await vworld(pg, database, "ev", (21, 22))
    await w.write([(PAGES[21], ["installations"]), (PAGES[22], ["applications"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert not set(codes(result.review)) & set(CONFLICTS)
    assert result.decision is Decision.APPROVE
    assert (s["score"], s["status"], s["approved"]) == (100, "approved", 1)


# ---------------------------------------------------------------- adversarial: several figures


async def test_three_sources_are_classified_pairwise(pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "th", (11, 12, 13))
    await w.write([(C1240, ["1,240"]), (C980, ["980"]), (C1100, ["1,100"])])
    result = await w.review(pg)
    s = await w.persisted(pg)
    assert codes(result.review) == [UNDISCLOSED] * 3
    assert len({i["target"] for i in s["review"]["issues"]}) == 3
    assert (s["score"], s["status"], s["approved"]) == (70, "draft", None)


# ---------------------------------------------------------------- dedup with the known path


async def test_a_synthesis_flagged_pair_yields_exactly_one_issue(
        pg: Any, database: Database) -> None:
    w = await vworld(pg, database, "dd", t1=[(INSTALLS, ["1,240", "980"])])
    await w.write([(C1240, ["1,240"])])
    result = await w.review(pg)
    assert codes(result.review) == [ONE_SIDED]                    # the existing path's issue
