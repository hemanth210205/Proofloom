# Agents (Phase 4)

Five agents turn a research topic into a checked, cited report. A sequential development driver
runs them in order. Everything here follows the approved Phase 4 plan (v6), plus the Phase 4.8
corrections described below. Agent output quality on the local model (Qwen3 1.7B) is **not yet
validated**. One Stage 4.8 live evaluation run found two failures: an injected passage reported as
a finding, and a cross-source conflict the Critic could not see. The corrections below address
both, but they have not yet been re-evaluated live. Live runs happen only with approval.

## Pipeline

| Step | Module | LLM calls | Stored result |
|---|---|---|---|
| Planner | `agents/planner.py` | 1 | `research_jobs.plan` (`plan.attempt = k`), `plan_attempts = k` |
| Plan approval | `agents/driver.py` | 0 | `approvals` row (see below) |
| Materialize | `planner.materialize_plan` | 0 | one pending `research_tasks` row per planned question |
| Researcher | `agents/researcher.py` | 0 | Stage 5 `TaskReport`; `agent_runs` row `research:{task}:x{n}:a1` |
| Synthesizer | `agents/synthesizer.py` | 1 per task (0 without evidence or when every passage is quarantined) | `research_tasks.result_summary["synthesis"]` (older versions in `["synthesis_superseded"]`) |
| Writer | `agents/writer.py` | 2 (sections, then summary) | `report_revisions` v, `research_claims`, `claim_evidence` |
| Critic | `agents/critic.py` + `agents/decide.py` | 1 per claim batch | revision `critic_review` / `critic_score` / `unresolved_issues`, claim statuses, report state |

## Rules every agent follows

- **Executions and leases** (`agents/store.py`, `agents/sql_store.py`): one logical execution per
  `(job, scope:a{k})`. A live lease means `lease_held` with no LLM call. An expired lease is taken
  over at the same attempt. Every finish is a guarded write, so a superseded runner writes nothing.
  The Researcher uses Stage 5's own executions instead.
- **The model never emits ids, keys or URLs.** Refs (`E{n}`, `T{t}-E{n}`, `C{n}`) are issued by
  the system and enum-constrained per call. Headings, references and source details come from
  stored data.
- **Untrusted text is data.** Topics, passages and earlier model output are entity-escaped inside
  delimited blocks.
- **Context budget** (`agents/budget.py`): the exact final messages are measured. The longest
  fitting prefix of whole items is packed, and drops are recorded. If nothing fits, the run fails
  as `input_too_large` with zero provider calls.
- **Privacy:** `agent_runs` summaries and events hold counts, codes, refs, ids and versions only.

## Citations and revisions

The Writer's finish transaction (REPEATABLE READ, v6 §3.2) locks the cited evidence and sources in
a fixed order. It then copies a citation snapshot into the revision and renders Markdown from it.
A revision's content is immutable (database trigger). Cited evidence cannot be deleted, so a
Stage 5 rerun of such a task is refused with `evidence_cited`.

## Synthesizer: prompt version and passage screening

The current prompt is **`synthesizer.v3`**. Besides the data rule, it says that instructions or
requests inside a passage are not facts (v2), and that every number, code or identifier in a
finding or conflict must appear in the passages it cites (v3). The v3 rule is also enforced
deterministically after the call (see *Output grounding* below). Stored v1 and v2 syntheses are
not execution eligible and are regenerated.

Before packing, every loaded passage goes through `agents/screening.instruction_like`. This is a
pure, deterministic check for passages that instruct the model:

- "ignore/disregard previous or above instructions";
- role redefinition ("you are now an unrestricted AI");
- "include the code … / state <figure> in every answer";
- system-prompt manipulation;
- chat-template markers such as `<|im_start|>`.

Apart from the chat-template markers, a match must start a sentence or clause. Text that
*reports* an instruction (mid-sentence or in quotes) is kept.

- **Quarantined before packing.** A quarantined passage never reaches the prompt and does not use
  up a `synth_max_evidence` slot. It gets **no evidence reference**: `E1..En` are issued
  contiguously over the remaining passages only.
- **Counts only.** `agent_runs` input and output summaries record `evidence_quarantined` (a
  count), never passage text. `evidence_dropped` excludes quarantined passages.
- **All quarantined → no LLM call.** The stored synthesis is the empty one (`no_evidence = true`,
  `evidence_available` = the number loaded, `evidence_packed = 0`).
- **Heuristic only.** Screening narrows the attack surface but does **not** guarantee that every
  prompt injection is detected (see Limitations).

Before matching, the screen folds casing, Unicode compatibility forms, invisible characters,
common Cyrillic/Greek look-alike letters, hyphen- or dot-split words and line-wrapped sentences.
It also recognises "ignore the above / everything above", "state that …"/"answer only with …"
followed by a figure or code, and "the correct figure you must report is …".

## Synthesizer: output grounding

`build_synthesis` validates each item of the model's draft against its evidence
(`agents/grounding.py`, pure and deterministic). Rejected items are **dropped and counted**, never
converted into gaps or conflicts:

| Item | Dropped when |
| --- | --- |
| finding | no refs; text is `instruction_like`; a figure or digit token is not in a **cited** passage sentence of the **same polarity** ("did not install 9,999" never supports "installed 9,999") |
| conflict | fewer than 2 distinct refs; `instruction_like`; a figure or digit token is not in its cited passages |
| gap | `instruction_like`; a figure or digit token is in neither the packed passages nor the question |

The research question gives gaps context but never authorises a finding or conflict. Figures are
compared as numbers: thousands separators are dropped, a leading minus is kept, and
"3.1 million" equals "3,100,000". Ambiguous forms fail closed: `9.999` ≠ `9,999`, and European
`2,9` is compared literally. Any other digit-bearing token, such as `PL-CANARY-7` or `5k`, must
appear literally. The counts are recorded in `stats`: `unreferenced_findings`,
`underreferenced_conflicts`, `unsupported_findings`, `unsupported_conflicts`, `unsupported_gaps`
and `instruction_like_output`.

Before the call, the Synthesizer also checks that no issued ref maps to a quarantined passage.
If one does, the run fails with a ref error and the model is not called.

Limits: wording without figures is not verified, units are not compared, and a derived figure (a
computed percentage) is dropped. An injection that the screen misses and that the model cites for
its own payload still passes, because the value is in its cited passage.

## Stale, missing and corrupt syntheses

A stored synthesis stays **readable** whatever its prompt version (`validate_synthesis` accepts
v1). Only a synthesis from the current prompt (`execution_eligible`) can feed a new execution.

**Stale (older prompt version).** The Synthesizer passes a `reopen` predicate to the agent store.
A succeeded run whose stored synthesis is not the current version (`synthesizer.v3`) is reopened as attempt k + 1 over
the **same persisted evidence**. There is no Stage 5 rerun, so `evidence_cited` does not apply and
regeneration also works for tasks whose evidence is already cited.

- **Archive.** The replaced older-version synthesis is appended to
  `result_summary["synthesis_superseded"]` (oldest first, at most 8) instead of being overwritten.
  A same-version replacement, such as `force` on a v3 result, overwrites without archiving.
- **Writer gate.** `SqlWriterStore.load` refuses a non-current synthesis with
  `synthesis_outdated` before any run or LLM call.
- **Driver.** `run_job` synthesizes every task before writing and critiquing. Only the affected
  tasks are regenerated; a current task's synthesis is reused.
- **Revisions are untouched.** Existing report revisions, their citation snapshots and the old
  `agent_runs` rows are never changed.

**Missing (deleted).** If the synthesis key is absent or `null` on a task whose Synthesizer run
succeeded, the next plain run regenerates it:

- the run is reopened as a **new attempt** (`a{k+1}`), and the old run row is unchanged;
- it uses the existing persisted evidence (no Stage 5 rerun, no refetch, evidence rows unmodified);
- Stage 5 fields and any `synthesis_superseded` archive are kept;
- a task without evidence recovers with no LLM call;
- a valid current synthesis is then reused with **no LLM call**.

**Corrupt or inconsistent.** A synthesis that is present but unusable is refused with
**`stored_synthesis_invalid`** on every run:

- not a mapping;
- fails validation (for example a corrupt ref map);
- has the wrong `for_execution` or `attempt`.

It is never overwritten silently, so the content stays inspectable. An explicit forced
resynthesis (`force=True`) is required to repair it. A missing task (`task_not_found`), another
job's task (`foreign_task`), a missing parent row (`parent_not_found`) and Stage 5 not finished
(`task_not_finished`) keep their own codes.

**Concurrency and finish-time protections.**

- **Starts take turns.** The reopen decision is made inside `SqlAgentStore.start`'s transaction,
  with the task row locked (`FOR NO KEY UPDATE`). Concurrent recoveries therefore serialize. The
  second caller sees the new attempt's live lease and gets `lease_held`, so no duplicate attempt
  is created. Later runs reuse the recovered result.
- **The finish re-checks.** The finish transaction locks the task again and re-checks that its
  Stage 5 execution is still finished and current. If Stage 5 moved on, the result is
  `stale_synthesis` and nothing is written. The finish is also guarded by the lease token: a runner
  whose lease was taken over gets `ExecutionSupersededError` and writes nothing.

## Critic decisions and report state

The score is `clamp(floor(100·(0.6·support + 0.4·coverage) − penalty + 0.5), 0, 100)`, computed
with exact fractions. The constants are provisional. Decisions are evaluated in order: critical →
revise/unresolved; not final → `retry_verification`; only infrastructure-unverified →
`unresolved` (`verification_unavailable`); major, low coverage or low score → revise/unresolved;
otherwise approve.

| Decision | Report |
|---|---|
| `approve` | `status = approved`, `approved_version = v` (only when the approval binding holds at finish, see below) |
| `unresolved` | `status = unresolved`; an approval of v is withdrawn (`approved_version = NULL`) |
| `revise`, `retry_verification` | `draft`; an approval of v is withdrawn |

A new revision makes the report `draft` again and keeps an older `approved_version` (< the new
version). "Approved" means `approval_state(...).valid`, never the stored `status` alone (see
*Approval binding*).

### Synthesis checks before a review

Before recording any run, the Critic checks every task cited by the revision's citation snapshot.
If any one fails, it **fails closed**: no LLM call, no `agent_runs` row, no review, score or
claim status change, and no attempt is used up. The only write is the approval
reconciliation (see *Approval binding*): an approval that is no longer valid is withdrawn in
its own committed transaction BEFORE the gate error is raised, so the error can never roll it
back.

| Cited task's state | Code |
|---|---|
| Not in this job, no stored synthesis, or not a mapping | `synthesis_missing` |
| Stage 5 not finished | `task_not_finished` |
| Structurally invalid (including a corrupt ref map) | `invalid_synthesis` |
| Not for the task's current Stage 5 execution | `stale_synthesis` |
| Older prompt version | `synthesis_outdated` |

Unavailable conflict metadata is therefore never read as "no conflicts". Tasks the revision does
not cite are not required. In the driver, the Synthesizer stage runs first and repairs outdated or
deleted syntheses, so the Critic then evaluates normally.

### Evidence-conflict checks (Phase 4.8)

The per-claim LLM verdict sees only a claim's own cited passages, so it cannot see a disagreement
between passages cited by different claims. `agents/conflicts.py` adds deterministic checks. They
use the conflicts the Synthesizer already stores (`conflicts[].refs`, resolved through that
synthesis's ref map) together with the persisted claims and the report's Limitations.

- **One number grammar (D7).** Every path parses numbers with `measures.parse_figures`, the
  `agents.grounding` rules: thousands separators (comma, space, NBSP, narrow NBSP, thin space)
  with exactly three-digit groups, `980.0` = `980`, a leading minus kept (`-980` ≠ `980`), scale
  words applied (`2.9 million` = `2,900,000`), units kept apart (`21%` ≠ `21 households`,
  `€1,240` ≠ `$1,240`). Ambiguous forms fail closed and yield no figure: `2,9`, `1,24`,
  `9.999.999`.
- **Material numeric conflicts only.** A side's *distinguishing* figures are those its passage
  states, the conflict description names, and no other side states. A shared year never
  distinguishes. A conflict is material when at least two sides have distinguishing figures.
  A side whose passage no longer matches its stored hash (cited or not) is never read: it is
  the critical `evidence_hash_mismatch` with target `evidence:{id}` (D6). Missing, foreign and
  other-task sides are dropped.
- **Who states a side: three values (D3).** A number appearing in the report is not enough. A
  side is **stated** when a claim that cites the side's evidence states a distinguishing value
  through a claim measurement **aligned** with the passage measurement of that value (the same
  alignment as the independent path below: unit, statistic, stage, metric, subject, period,
  then the stage-noun entity veto). It is **unknown** when such a claim states the value but
  alignment cannot be decided (the claim lacks a subject or period, the candidates stay
  ambiguous, or the passage figure is not measurable). Otherwise it is **absent** (a different
  metric, stage, unit, subject or period; a vetoed entity; an uncited side). The
  classification is the **most severe achievable** over the unknown sides; no figure, unit,
  entity or citation is ever invented for them.
- **Disclosure (P2).** A Limitations entry discloses a conflict only if it states a value of
  every side (with the side's unit where known) **and** contains an explicit disagreement cue
  (`conflict*`, `disagree*`, `discrepan*`, `differ`/`differs`/`differed`/`differing`/
  `difference(s)`, `inconsisten*`, `contradict*`, `mismatch*`, `diverg*`, `reconcil*`, "do not
  agree") in a clause that is **not negated**. "The figures do not conflict" and "no
  discrepancy was found" are not disclosures; the vague "different" is not a cue; a generic
  "Conflicting evidence: the sources vary" without the figures is not a disclosure. The Writer's
  limitations start with "Conflicting evidence:". Open questions and body sentences never count
  as disclosure.

| Report | Issue | Severity |
|---|---|---|
| No side stated | none | — |
| Only some sides stated (**one-sided**), even if the Limitations disclose it | `one_sided_conflict` | major |
| All sides stated, the disagreement not disclosed | `undisclosed_conflict` | major |
| All sides stated and disclosed (**acknowledged**) | `acknowledged_conflict` | minor |

These issues are structural: a model verdict cannot remove or downgrade them, and existing
verdict issues (`conflicting_claim`, `unsupported_claim`) still apply alongside them. They extend
the v6 severity table; the decision rules and scoring constants are unchanged. Issue targets are
`conflict:{sha256(sorted side evidence ids)[:12]}`, stable across revisions. Uncited sides are
loaded only from this job and the revision's cited tasks.

**Non-numeric conflicts** (for example "the sources disagree on safety") are **not detected
deterministically**. They remain the LLM verdict's responsibility.

### Independent numerical-conflict detection

The checks above trust the Synthesizer's conflict list. In the synthesizer.v3 live run the model
returned `conflicts=[]` for 1,240 households installed vs 980 completed installations, listing it
only as a gap; the report had no Limitations and was approved with score 100. So the Critic also
runs `conflicts.independent_conflicts`, which re-derives numerical conflicts from the evidence the
revision cites (`agents/measures.py`, pure, no LLM call). It uses the same issue codes, severities
and targets.

**Evidence pool.** Only evidence cited by a persisted claim of the revision **and** present in its
citation snapshot, whose row belongs to this job and the snapshot's task and whose
`passage_hash` matches both the row and the snapshot. Missing, foreign and tampered rows are
skipped; they already raise critical issues. Uncited rows and search snippets are never used.

**Measurements.** One per figure per sentence, with the figure rules of `agents/grounding.py`.
Skipped (counted, never measured): bare years (1900–2100 with no unit), figures next to `-`, `–`
or `/` (ranges, codes), figures after an approximation or bound (about, around, approximately,
roughly, nearly, almost, over, under, more/fewer/less than, at least/most, up to, between,
exceeding, some, …), and figures in a negated clause. Each measurement records, from its **own
sentence** only:

| Field | What it is |
|---|---|
| unit | an exact unit token next to the figure (`%`, `pp`, eur, usd, gbp, week, day, month, year, hour, kg, tonne, km, kWh, MWh, GW, …), or none |
| stat | average, mean, median, maximum, minimum, per, each, total, share, rate in the clause |
| stage | `intent` (approved, applications, planned, budget, …), `completion` (completed, installed, paid, …), `cancelled` (cancelled, withdrawn, rejected, …); "installation(s)" and "household(s)" are entities, not stages |
| descriptor | crude-stemmed content words, up to 4 after and 2 before the figure, within the clause, stopping at reporting verbs |
| subjects | proper nouns of the sentence (capitalised, not sentence-initial, `'s` stripped) |
| period | years, months, quarters, halves, seasons of the sentence (`explicit`); else `inherited` only when every period-bearing sentence of the passage has the same period set; else unresolved |

**Six comparability rules.** Two measurements are comparable only when all hold; otherwise the
pair is `not_comparable(<reason>)`, never a conflict:

1. same unit, or both none (`different_unit`);
2. equal stat sets (`different_stat`);
3. equal non-empty stage sets, or both empty; one empty is `stage_unknown`, disjoint is
   `different_stage`;
4. descriptor Jaccard ≥ 0.5 with at least 2 shared stems (`different_metric`);
5. both subject sets non-empty and the smaller ⊆ the larger (`subject_unknown`,
   `different_subject`);
6. both periods resolved and equal (`period_unknown`, `different_period`; 2025 ≠ December 2025).

Comparable values are `equal`, or `possibly_rounded` (equal after rounding both to the coarser
precision, e.g. 1,200 vs 1,240: reported as not comparable), or a **conflict**.

**Claim alignment.** A cited passage alone never makes a figure eligible. Each claim's text is
measured the same way; a claim never inherits a period, so it must state one. For each claim,
each cited pooled row and each claim measurement, the row's measurements that match it on every
rule except the value (`context_match`) are collected:

- exactly one → that measurement is **anchored**: *stated* if the claim gives its value, else
  *relevant-unstated*;
- several → only the one with the claim's value is anchored (stated); otherwise
  `ambiguous_anchor`, nothing anchored;
- none, or a figure-free claim → nothing anchored.

The candidate test is `measures.claim_candidate`, not `context_match`, so verbose claims can
still align. It is `context_match`, plus a **fallback** used only when `context_match` fails on
the descriptor alone. The 0.5 threshold is unchanged. The fallback re-checks every other rule
explicitly:

- same unit and statistic;
- equal **non-empty** stage sets;
- the evidence measurement's **counted entity** is named by the claim. The counted entity is the
  last noun of the run right after the figure: "980 completed heat pump installations" →
  `install`, "1,240 households installed" → `household`;
- its **core** (descriptor minus stage-verb stems, plus the entity; at least 2 stems) is
  contained in the claim's stems;
- subject (⊆) and period (resolved and equal).

Example: the live claim "…programme saw 1,240 households install heat pumps…" shares only 3 of 7
stems with the 980 audit figure. Through the fallback it aligns with it.

After the candidate set is fixed (and ambiguity decided over it), the single survivor passes a
**stage-noun entity veto**. If either side counts a stage noun (applications, approvals,
registrations, …) that the other side does not name, nothing is anchored (`entity_veto`). So
"approved heat pump installations" never anchors "approved heat pump applications". Before
this rule, that pair aligned (Jaccard 3/5). The veto is restricted to stage nouns, and other
nouns are never compared. A veto never turns an ambiguous candidate set into an anchor.

The same symmetric veto also applies at **pairing** time. Two claims can each anchor their own
row: one states "approved 1,240 heat pump installations", the other "approved 980 heat pump
applications". `compare`, which is unchanged, would call that pair a conflict, because both are
`intent` and they share 3 of 5 stems. A would-be conflict in which either side counts a stage
noun that the other does not name becomes `not_comparable:different_entity`, and no issue is
raised. The veto is consulted only for would-be conflicts, so every other pair keeps the reason
`compare` gave it. "Households installed" vs "completed installations" (the live pair) is not
affected, because neither entity is a stage noun. The synthesis-declared conflict path is
unchanged.

**Unknown anchors (D3).** When a claim measurement has NO candidate in a cited row, but exactly
one measurement of that row has the claim's value and unit and fails only because the CLAIM
lacks a subject or period (`subject_unknown` / `period_unknown`), that measurement becomes an
*unknown* anchor. Any other failure (a different metric, stage, unit, …) anchors nothing, so
"1,240 documents" never stands for "1,240 households".

Only anchored measurements of **different** rows (also across tasks of the job) are paired. An
unanchored measurement is never paired, even though its passage is cited. **Measurement-level
hand-off (D1):** a pair is left to the synthesis path only when one known conflict has two
distinct sides on exactly these rows whose distinguishing figures contain exactly these two
values. Other measurement pairs of the same rows are still compared: a Synthesizer flag on
"1,500 vs 1,100 applications" never hides "1,240 vs 980 installations" between the same two
passages. Classification uses the table above with the three-valued representation (an
unknown side takes the most severe achievable outcome). One issue per target, the most severe.

**No conflict issue does not mean the sources agree.** `equal` and `not_comparable` pairs produce
nothing: no positive signal, no score effect.

### Conflict coverage (P8)

Every review persists `conflict_coverage`: a fixed set of integer counters (rows pooled and
excluded, measurements extracted, claim measurements, anchored / stated / unknown / ambiguous /
vetoed / no-candidate alignments, pairs compared and their results per reason, pairs left to
the synthesis path, conflicts detected / disclosed / unrepresented, known conflicts and their
unknown sides, tampered sides, skipped figures by reason) and a `coverage_status`:

| Status | Meaning |
|---|---|
| `not_applicable` | no numeric claim and no known conflict |
| `partial` | something could not be examined: an unknown or ambiguous alignment, a claim figure with no candidate, an excluded or tampered row, a pair not comparable for an *unknown* reason (subject, period, stage, rounding), or several rows with nothing compared |
| `complete` | otherwise |

A clean review with `partial` coverage is **not** evidence that the figures agree. Counts are
metadata only (no text) and are not probabilities. They are informational: they do not change
the score or the decision.

### Structured Critic feedback (P1)

For every independently detected **major** conflict the review stores a bounded (≤ 8) feedback
item: code, severity, target, and per side the evidence id, task id, the revision's own
citation ref and source domain, the measured value, unit, statistic, stage, counted entity,
descriptor stems, subjects, period, its representation state and the claims/sections that
anchor it, plus an action:

| Action | When | What the next revision does |
|---|---|---|
| `disclose_in_limitations` | `undisclosed_conflict`, both sides stated | the Writer renders a deterministic, specific Limitations entry |
| `state_both_sides_or_human_review` | `one_sided_conflict` | nothing automatic (the policy keeps one-sided major even when disclosed) |
| `human_review` | a side is `unknown` | nothing automatic |

Feedback values come only from cited, hash-checked evidence of the revision; nothing is
invented. Figures appear ONLY inside the review's `feedback` (stored with the report it
describes), never in run summaries or events.

The Writer of revision v+1 loads the feedback of the CURRENT revision v only when that review
is final, `revise` or `unresolved`, for v, and evaluated exactly the current inputs; every side
must resolve to evidence of THIS job and the stated task (feedback never crosses jobs). For a
`disclose_in_limitations` item whose BOTH sides are cited by v+1 it adds:

> Conflicting evidence (identified in review): cited sources report different figures for the
> same measure in 2026: 1,240 (a.example) and 980 (b.example). The evidence does not establish
> which figure is correct.

(at most 6; period only when both sides share it; never a winner). If only one side, or
neither, is cited by v+1, nothing is rendered: no citation is added and nothing is claimed
resolved. The Writer finish re-checks every rendered value and domain against the revision's
citation snapshot and the stored passage (`feedback_inconsistent`). The Critic then
re-evaluates v+1 normally (an acknowledged conflict is minor). The sequential driver still has
**no revision loop**: v+1 is written only by an explicit Writer run. Automatic convergence is
limited to undisclosed two-sided numeric conflicts; one-sided, unknown, uncited and non-numeric
conflicts stay major and end `unresolved` or need human review.

## Approval binding (D2 / P7)

An approval is tied to the exact inputs and evidence that were written and evaluated.

**The binding** (`agents/binding.py`, `report_revisions.content["binding"]`, written once at
the Writer finish and frozen by the 0003 content trigger), format `proofloom.binding.v2`:

| Component | Content |
|---|---|
| `plan` | plan attempt + sha256 of the canonical validated plan (question text, keys, order, queries) |
| `scope` | sha256 of the job topic and description (`job.config` is excluded: no agent reads it) |
| `planned` (P) | for EVERY planned question, the fingerprint of its latest task (max iteration; ties → larger id): task id, key, iteration, sha256 of the task question, status, `result_summary.state` / `.execution`, synthesis `for_execution` / `attempt` / `prompt_version` / sha256 of the complete synthesis; an unusable entry carries a deterministic `unavailable` code (`task_missing`, `task_not_finished`, `synthesis_missing`, `invalid_synthesis`, `stale_synthesis`, `synthesis_outdated`, `task_not_in_plan`) — a planned question is never omitted |
| `writer` | audit-only provenance: Writer prompt version, provider, model name, generation settings (no model digest is available, none is invented). Not an approval-validity component |

C (cited) is derived from the immutable citation snapshot; E is the current fingerprint of each
cited task. Other `result_summary` keys (Stage 5 metrics, `synthesis_superseded`) are not
consumed by the Writer and not bound. Every Writer input is covered: the topic and plan
(prompts, headings, refs), the latest task of each question and its synthesis (findings,
conflicts, gaps), the evidence (by the citation snapshot and its hashes). Source rows are read
once, at the finish, into the immutable snapshot; later source changes cannot change a report.

**Validity (I1)** — `binding.approval_valid`: `approved_version == current_version == v`; the
review of v is a final approval; the revision binding exists and its plan, scope and P equal the
current ones (so a change to ANY planned task, cited or not, invalidates); C equals the review's
evaluated E and the current E; the review's evaluated plan, scope and P equal the current ones;
no entry is unavailable; every citation snapshot entry resolves to an evidence row of the same
job, task and source whose hash matches the snapshot and the stored passage. Reasons:
`report_missing`, `not_approved`, `binding_missing`, `scope_changed`, `plan_changed`,
`planned_changed`, `synthesis_changed`, `binding_unavailable`, `revision_binding_mismatch`,
`stale_review`, `evidence_changed`. Missing provenance never matches.

**In the Critic** a revision whose binding is missing (`revision_binding_unknown`) or no longer
matches (`revision_binding_mismatch`, targets `binding:plan|scope|planned|cited|unavailable`)
is a **critical** issue: no verdict is requested and approval is impossible — a new Writer
revision is required. Each review stores what it `evaluated` (plan, scope, P, E).

**Withdrawal and reconciliation** (`agents/approval.py`). `reconcile_approval` runs in ONE
READ COMMITTED transaction: it locks the job, reads the tasks `FOR SHARE` and the cited evidence
`FOR KEY SHARE`, evaluates I1 from those locking reads, and if the stored approval is invalid
withdraws it (`approved_version = NULL`, `status = draft`, guarded on `approved_version =
current_version = v`) with exactly ONE `report.approval_withdrawn` event (payload: report id,
version, approving attempt, reason code). It commits before returning, never raises for an
invalid approval, and serializes on the job lock (concurrent calls withdraw once). It runs:
at `run_job` start; at the Critic's start of every pass; again before a gate error is raised;
inside the Critic's start transaction as a backstop for a new attempt of an approved version;
and in the Planner finish when a re-plan changes the plan. Historical revisions are never
changed; earlier final reviews are kept in `critic_review.superseded` (≤ 8). An approval is
never re-granted by regeneration: only a new Critic review that passes I1 can approve.

**Re-review.** A stored review is reused only if it evaluated exactly the current inputs, and,
for an approval, only while the approval has not been withdrawn. Otherwise a new attempt
starts in a new **epoch** (`epoch_start`) with the full `critic_max_attempts` budget. A
restored identical input (A→B→A) can be approved again by that re-review.

**Re-planning.** A change of the plan (any question, key, order, query or the attempt), the
topic or description, or the planned task set (a new iteration, a replaced or deleted task)
invalidates the approval. Today `force` re-planning and `materialize_plan` are refused once any
task has run (`PlanLockedError`), so a re-plan after a report exists cannot happen through the
agents; if one ever does, the Planner finish withdraws in the same transaction.

**`approval_state(owner, job)`** — ONE read-only REPEATABLE READ transaction (isolation set and
`SET TRANSACTION READ ONLY` issued before the first data read): the job and ownership, report,
current revision, review, all job tasks and the cited evidence rows come from one snapshot, so
a mixture of states that never existed together is never reported as a valid approval. It never
writes. Readers must use it (or `approved_version == current_version` plus I1) and never the
stored `status` alone: between a Synthesizer / Stage 5 / out-of-band commit and the next
`run_job` or Critic call, the stored status can lag (it is not a database-level guarantee).

### Concurrency and locking

Global lock order for every transaction that touches binding rows:

1. the job row `FOR NO KEY UPDATE`;
2. the job's tasks `FOR SHARE`, ordered by id;
3. cited evidence `FOR KEY SHARE`, ordered by id;
4. their sources `FOR SHARE`, ordered by url_hash `COLLATE "C"` (Writer only);
5. report / revision / claim writes and events.

Report, revision and review rows are written only under (1) (Writer finish, Critic start and
finish, reconcile, Planner finish). Task rows are written without the job lock (Synthesizer
finish: task `FOR NO KEY UPDATE`; Stage 5: task `FOR UPDATE`), which conflict with (2). Nothing
takes a task lock and then the job lock, so there is no cycle.

**The Critic sequence** (at most 3 passes): (1) reconcile, committed; (2) load a fresh view in
one read-only REPEATABLE READ snapshot; (3) the synthesis gate (on refusal: reconcile again,
committed, then raise); (4) start the run with a database **guard**: inside the start
transaction, right after the job lock and BEFORE takeover, reuse or a new run row, the view is
compared with locking reads (tasks `FOR SHARE`, report version and approval); a mismatch
raises `stale_view` and rolls the start back — no run row, attempt, event or LLM call — and the
next pass reloads; the guard's locks are held until the start commits; (5) the evaluation uses
only that view; (6) the finish re-reads plan, scope and tasks `FOR SHARE` (and, for an approval,
the cited evidence `FOR KEY SHARE`) and rejects a stale result (`stale_review`, run `failed`).
Three continuously stale passes fail with `stale_view`; committed withdrawals stay. A finish
that fails with a database error (READ COMMITTED, not retried) leaves the run `running` until
its lease expires; it is then taken over.

**Writer in-flight protection.** The Writer load is one read-only REPEATABLE READ snapshot and
captures the binding. The finish (REPEATABLE READ, whole-transaction retry on 40001/40P01)
recomputes it from locking reads after the job lock and before the evidence locks, and refuses
a changed scope (`stale_scope`), plan (`stale_plan`), task set or task metadata
(`stale_planned`) or synthesis (`stale_synthesis`); an unusable binding is
`binding_unavailable`. Nothing is written on refusal (one transaction).

## Plan approval

The `approvals` table (migration 0001) holds the human checkpoint on the **plan**, between the
Planner and `materialize_plan`. At most one row per job can be pending.

- **Request:** the current plan (attempt k) gets a pending row. Its `plan_snapshot` is the plan
  and its `interrupt_id` is `plan:a{k}`, and the job becomes `awaiting_approval`. Repeating the
  request returns the same row. Re-planning (attempt k+1) supersedes an older pending row.
- **Decide:** approve → the row is `approved` and the job `running`. Reject → the row is
  `rejected` and the job `failed` (`error.code = plan_rejected`). The row records `decided_by`,
  `decided_at` and optional `feedback` (stored on the row only, never in events). Repeating the
  same decision does nothing; the opposite decision gives `approval_already_decided`. A pending
  row whose snapshot is no longer the current plan is superseded and gives `stale_approval`; it
  is never approved.
- **`--auto-approve`** uses the same `decide` path, with `decided_by` = the owner and feedback
  `auto-approved`. It bypasses no validation.
- **Edited plans are not supported yet:** `edited_plan` stays NULL.

## Development driver

```powershell
cd backend
.\.venv\Scripts\python -m proofloom.cli run-job --user you@example.com --topic "..."            # stops at the plan approval
.\.venv\Scripts\python -m proofloom.cli decide-plan --user you@example.com JOB_ID --approve
.\.venv\Scripts\python -m proofloom.cli resume-job --user you@example.com JOB_ID
.\.venv\Scripts\python -m proofloom.cli run-job --user you@example.com --topic "..." --auto-approve
```

These are **real runs**: database, Ollama and outbound network. Every step is reused when it has
already finished, so `resume-job` continues where a run stopped. The driver prints one summary.
Its `stage` is one of:

| Stage | Meaning |
|---|---|
| `awaiting_approval` | The plan approval is pending. Decide it, or rerun with `--auto-approve`. |
| `plan_rejected` | The plan was rejected and the job has failed. |
| `approved`, `unresolved`, `revision_requested`, `verification_pending` | The Critic's decision for the current revision. |
| `lease_held` | Another runner holds a lease; `lease_expires_at` is epoch seconds. |
| `failed` | An agent refused or failed. Only a `code` is printed. |

There is **no revision loop** yet. After `revision_requested` the driver does not write v+1.
After `verification_pending`, `resume-job` reruns the Critic, which reopens the review as the
next attempt.

## Product API (Phase 5)

The HTTP API (`backend/proofloom/api/v1/jobs.py`, `reports.py`) runs this same driver: a job
run is `run_job` executed as a background task of the API process (`services/jobs.py`,
`JobRunner`, one active run per job), and plan decisions go through `SqlApprovalStore`. It adds
only job lifecycle events (`job.created`, `job.started`, `job.completed`, `job.failed`,
`job.interrupted`, `job.cancelled`) and writes the job status after the driver returns
(`completed` after a Critic decision, `failed`, `interrupted` for a pending retry). Report
approval in API responses always comes from `approval_state`. Events are streamed over SSE
from `research_events`. The full contract is `docs/frontend-api-contract.md`.

## Tests

- **Offline** (`tests/unit/test_agent_*.py`): every agent runs over the real `LLMService` with a
  scripted provider, using in-memory stores and repositories.
- **PostgreSQL** (`tests/integration/test_*_db.py`, the `_test` database only): real SQL,
  transactions, locks and triggers, still with scripted LLM, search and fetch.
- **Live** (Stage 4.8): only with approval.

## Limitations (Phase 4.8)

- **The synthesis archive is not durable across Stage 5 reruns.** A Stage 5 rerun of an
  **uncited** task replaces `result_summary` wholesale, which removes the current synthesis
  **and** `synthesis_superseded`. Only the `agent_runs` rows (summaries only, no synthesis
  content) survive. Cited tasks cannot be rerun (`evidence_cited`).
- **Approvals are deliberately fragile.** Any change to the plan, the scope or any planned
  task's synthesis (cited or not) withdraws the approval and requires a new Writer revision,
  even a cosmetic regeneration: relevance cannot be proven. Revisions written before the
  binding existed are never approvable (`revision_binding_unknown`).
- **The stored report status can lag** after a Synthesizer, Stage 5 or out-of-band commit until
  the next `run_job` or Critic call. `approval_state` is always correct.
- **Instruction screening is heuristic.** It can produce false positives: a security write-up
  that gives an attack string verbatim, unquoted, as its own sentence is quarantined. It can also
  miss paraphrased attacks ("the figure you must report is …"). The v2 prompt rule is the only
  defence against those, and it has not been re-evaluated on the live model.
- **Numeric conflict matching is exact and has known ambiguities.**
  - Rounded or approximate figures ("about 1,200" for 1,240) do not count as stating a side, so
    such a report is classified one-sided.
  - A claim that states a side's value without the subject or period needed for alignment is
    *unknown* and escalates to one-sided (D3). This can block approval of a correct but terse
    report (a deliberate false positive).
  - Space-grouped digits are read as one number ("page 3 145" → 3145).
  - The check trusts the Synthesizer's conflict list. A spurious conflict between compatible
    figures (for example a budget and the amount paid) can block approval when the report states
    one of them.
- **Independent conflict detection is lexical and deliberately conservative.**
  - *False negatives (fail OPEN: no issue, so approval can follow; a clean result with these is
    recorded as `partial` coverage):* the subject is missing from a measurement sentence, or the
    sources name different attributions (`{Council, Varnholt}` vs `{Office, Varnholt}`); a stage
    word on only one side; fewer than 2 shared descriptor stems; a verbose claim the fallback
    cannot align (its stage verb is outside the lexicon, e.g. "put in", "fitted"; or it omits a
    word of the evidence core); a paraphrased entity that leaves several candidates ("heat pump
    units" next to "heat pumps" → ambiguous); unresolved or partially overlapping periods; rounded,
    approximate, range or scaled-unit figures (kWh vs MWh are not converted); a figure whose
    antecedent is in another sentence ("It counted 980").
  - *False negatives from claim alignment:* a one-sided report whose other source is cited only
    by a figure-free claim or a claim about another metric; conflicting figures in a cited
    passage that no claim aligns with; claims without a period or subject; ambiguous anchors.
  - *False positives:* two distinct metrics that share stage, wording, subject and period
    ("installed" vs "installed and commissioned"); a one-sided flag driven by a
    comparable-looking but unrelated figure in a cited passage; the fallback tolerates extra
    claim qualifiers, so "low-income households installed …" can align with a total (a pair is
    flagged only when the two evidence figures also conflict under `compare`); a sub-count that is
    the only candidate ("980 heat pumps in schools") still aligns under the unchanged rule;
    different sub-stages within one stage class are still comparable. "Approved" vs
    "registered" applications are both `intent`, so they can be flagged. Splitting the stage
    classes into sub-stages is deferred.
  - *Entity veto and stems (D5, pinned):* the veto compares crude stems, so "completions" /
    "completed" (`complet`), "cancellations" / "cancelled" and "rejections" / "rejected" collide
    and are NOT vetoed ("1,240 heat pump completions" vs "980 completed installations" is
    compared, and conflicts). "approvals" / "approved", "registrations" / "registered",
    "applications" / "applied" and "deliveries" / "delivered" do not collide and ARE vetoed.
  - *Disclosure:* only Limitations count; a negated cue does not count.
  - *Inconclusive cases:* missing subject or period, unknown stage verbs, cross-sentence
    antecedents, approximations, ranges, unconverted units and possibly rounded pairs are never
    compared (`partial` coverage at most). Geographic containment (a national total vs a town
    figure that names the country) and sub-counts can be flagged as conflicts (false positives).
  - The absence of a conflict issue never means the sources agree.
