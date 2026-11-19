# Critic reliability review before Phase 5

Status: **remediated 2026-11-19** (see *Resolution* below). The findings that follow are the
original review and describe the code as it was before the remediation.
Original review date: 2026-11-19.

## Resolution

| ID | Status | Where |
|---|---|---|
| D1 | Fixed: the synthesis hand-off is per measurement pair, never per row pair | `agents/conflicts.py` (`_handled`) |
| D2 | Fixed: approval binding (`proofloom.binding.v2`: plan, scope, every planned task, cited syntheses, evidence) stored with the revision and evaluated by every review; any change withdraws the approval and requires a new revision | `agents/binding.py`, `agents/approval.py`, `agents/critic.py`, `agents/sql_store.py` |
| D3 | Fixed: three-valued, alignment-based representation (stated / unknown / absent), most severe achievable outcome | `agents/conflicts.py` |
| D4 | Fixed: finish-time validation from locking reads (Critic and Writer), a start guard that prevents a stale view from creating a run or LLM call | `agents/critic.py`, `agents/sql_store.py` |
| D5 | Fixed in the docs; the stem collisions are pinned by tests | `docs/agents.md`, `tests/unit/test_agent_reliability.py` |
| D6 | Fixed: hash-inconsistent conflict sides are critical (`evidence_hash_mismatch`, target `evidence:{id}`); evidence ownership includes the snapshot source | `agents/conflicts.py`, `agents/critic.py` |
| D7 | Fixed: one shared number grammar (`measures.parse_figures`) | `agents/measures.py` |
| P1 | Implemented option (a): structured, grounded Critic feedback; the next Writer revision renders a deterministic disclosure only when both sides are cited; one-sided, unknown and uncited conflicts are not auto-resolved | `agents/conflicts.py`, `agents/writer.py` |
| P2 | Decided: negated cues and the vague "different" no longer count; a disclosure must state every side's value (with its unit) | `agents/conflicts.py` |
| P7 | Decided: withdraw (durable, idempotent, one event) and re-review; a changed input makes the revision unapprovable (new revision required) | `agents/approval.py` |
| P8 | Implemented option (b): persisted integer coverage counters and a `complete` / `partial` / `not_applicable` status (informational) | `agents/conflicts.py` |
| U1, U2 | Covered by unit and PostgreSQL tests | `tests/unit/test_agent_approval_flow.py`, `tests/integration/test_reliability_db.py` |
| L1–L9, P3–P6, U3–U7 | Unchanged and tracked (L6–L8 now surface as `partial` coverage; L6 subject- or period-less claims that state a conflicting side are now escalated through D3) | — |

Severity policy, scoring constants and decision thresholds are unchanged. No migration was
needed (the binding is JSONB content frozen by the 0003 trigger). Baseline: the reported full suite passes (2,315 tests, 13 live/web tests
deselected). For this review the offline Critic and conflict suites were re-run:
`test_agent_independent_conflicts.py`, `test_agent_critic_conflicts.py`,
`test_agent_conflicts.py`, `test_agent_critic.py` and `test_agent_decide.py` gave 241 passed.

## Method

Every finding was checked against the current source. Where a behaviour could be run without a
database or a model, it was run: a scratchpad script called the real, pure functions
`measures.measurements`, `measures.compare`, `conflicts.independent_conflicts`,
`conflicts.classify` and `conflicts.discloses` on constructed inputs. No database, Ollama or
network was used. Findings marked **(probed)** were reproduced that way. Findings marked
**(code)** come from reading the code only and are labelled as such.

Files inspected:

- `backend/proofloom/agents/critic.py`: load, `require_current_syntheses`, `structural_issues`,
  `assemble`, `CriticDomain.apply`, `run`
- `backend/proofloom/agents/conflicts.py`: synthesis-declared path, independent path, disclosure
- `backend/proofloom/agents/measures.py`: extraction, stage and entity rules, `context_match`,
  `claim_candidate`, `entity_vetoed`, `compare`
- `backend/proofloom/agents/grounding.py`: number grammar, `negated`
- `backend/proofloom/agents/decide.py`: severities, score, decision table
- `backend/proofloom/agents/synthesizer.py`: conflict output, grounding, `execution_eligible`,
  `validate_synthesis`
- `backend/proofloom/agents/writer.py`: `notes()` (where Limitations come from), load-time
  synthesis checks
- `backend/proofloom/agents/sql_store.py`: succeeded-run reuse and reopen; revision content shape
- `backend/proofloom/agents/recorder.py`, `backend/proofloom/agents/driver.py`
- `backend/proofloom/agents/citations.py`, `backend/proofloom/agents/render.py`
- `backend/proofloom/database/repositories/critic.py`,
  `backend/proofloom/database/repositories/reports.py`
- `backend/proofloom/research/sql_store.py`, `backend/proofloom/research/types.py`
  (`evidence_cited`, `result_summary` keys)
- Tests: `tests/unit/test_agent_independent_conflicts.py`, `test_agent_critic_conflicts.py`,
  `test_agent_conflicts.py`, `test_agent_critic.py`, plus the reuse assertions in
  `tests/integration/test_critic_db.py` and `test_driver_conflicts_db.py`
- Docs: `docs/agents.md` (Critic, conflict and Limitations sections), `README.md` roadmap

## Summary

| ID | Finding | Class | Severity | Blocks Phase 5 |
|---|---|---|---|---|
| D1 | A synthesis flag on one figure pair hides a different conflict between the same two rows | Defect | High | **Yes** |
| D2 | A final review, including an approval, is reused after the synthesis changes | Defect (fail-open) | High | **Yes** |
| D3 | The synthesis path counts a side as "represented" on a bare figure match | Defect | Medium | No (fix with D1) |
| D4 | Critic finish does not re-check that the synthesis is still current | Defect (race) | Medium | Conditional |
| D5 | Documentation errors: the "completions" veto example and the "fail closed" label | Defect (docs) | Low | No |
| D6 | Uncited synthesis-conflict sides are not hash-verified | Defect | Low | No |
| D7 | The synthesis path parses numbers with a different grammar from the independent path | Defect | Low | No |
| L1 | Sub-stages within one stage class are comparable | Limitation (FP) | Medium | No |
| L2 | Sub-counts and extra qualifiers are compared with totals | Limitation (FP) | Medium | No |
| L3 | Geographic containment passes the subject-subset rule | Limitation (FP) | Medium | No |
| L4 | An exact value can anchor the wrong measurement | Limitation | Low | No |
| L5 | A spurious synthesis-declared conflict can block approval | Limitation (FP) | Low | No |
| L6 | Missing subject or period disables the conflict check | Limitation (FN, **not** fail-closed) | Medium-High | No (policy P8) |
| L7 | Unknown stage verbs, antecedents, periods, rounding and qualifiers are skipped | Limitation (FN) | Medium | No |
| L8 | Ambiguous anchors anchor nothing | Limitation (FN) | Low | No |
| L9 | Non-numeric conflicts are not checked | Limitation (FN) | Medium | No |
| P1 | A conflict only the independent path finds can never be disclosed | Policy | High | **Decision required** |
| P2 | Synthesis-declared conflicts disclose themselves through the Writer prefix | Policy | Medium | Decision required |
| P3 | An acknowledged conflict (minor) allows auto-approval | Policy | Medium | Decision required |
| P4 | Open questions that name the discrepancy do not count as disclosure | Policy | Low | No |
| P5 | Should stage classes be split into sub-stages? | Policy | Medium | No |
| P6 | Should non-stage entity nouns be compared (households vs heat pumps)? | Policy | Medium | No |
| P7 | What happens to an approval when its synthesis changes? | Policy | High | **Decision required** (with D2) |
| P8 | Is approval acceptable when the conflict check could not run? | Policy | Medium | No |
| U1–U7 | Unverified risks (see the last section) | Needs tests | — | U1 and U2 conditional |

FP = false positive (an issue that blocks approval although the report is fine).
FN = false negative (no issue, so a flawed report can be approved).

---

## 1. Confirmed implementation defects

### D1. A synthesis flag on one figure pair hides a different conflict between the same two rows (probed)

1. **Description.** The independent path skips every measurement pair whose two evidence rows
   are both sides of *any* synthesis-flagged conflict. The skip works at row level, not
   measurement level. The synthesis-declared path judges that flagged conflict only by the
   figures its description names. A different conflicting figure pair in the same two rows is
   therefore checked by neither path.
2. **Example.** Row A: "In 2025, Varnholt installed 1,240 heat pumps. The council approved 1,500
   applications in 2025." Row B: "In 2025, Varnholt installed 980 heat pumps. The office
   reviewed 1,100 applications in 2025." The Synthesizer flags 1,500 vs 1,100 applications
   (refs A, B). The report states 1,240 (citing A) and 980 (citing B).
   - Without the flag, the independent path gives `undisclosed_conflict`.
   - With the flag, the independent path gives no issue (`synthesis_flagged: 1`), and
     `classify` returns `None` for the flagged conflict, because neither 1,500 nor 1,100 is
     stated.
   - Result: no conflict issue, and approval is possible.
3. **Location.** `backend/proofloom/agents/conflicts.py:319` (`flagged` = sets of evidence ids)
   and `:326-328` (the `{ka[0], kb[0]} <= f` skip).
4. **Current behaviour.** Skipped at row granularity.
5. **Expected behaviour.** Skip a pair only when the synthesis path actually classifies *that*
   pair: both anchored values are among the distinguishing figures of the corresponding
   `KnownConflict` sides. Otherwise evaluate it independently.
6. **Risk.** FN, ending in approval. It needs multi-figure passages, which are common: the live
   S1 passage already had two figures.
7. **Severity.** High.
8. **Recommended fix.** Store `(evidence_id, distinguishing figures)` per known conflict. Skip
   only when `a.m.value ∈ side_a.distinguishing` and `b.m.value ∈ side_b.distinguishing` for
   one known conflict. The targets stay the same, so the dedup in `structural_issues` still
   prevents duplicate issues.
9. **Regression tests.**
   - The example above: `undisclosed_conflict` appears with and without the flag.
   - A flagged pair on the *same* figures still yields exactly one issue
     (`test_12_a_synthesis_flagged_pair_yields_exactly_one_issue` must keep passing).
   - A three-side known conflict, with a fourth unflagged figure pair across two of its rows.
10. **Blocks Phase 5.** Yes. It is a fail-open hole in the safety net added for the live
    regression, and the fix is small and local.

### D2. A final review, including an approval, is reused after the synthesis changes (code)

1. **Description.** A revision records neither which synthesis it was written from nor which
   synthesis its review was checked against. Once `critic:v{v}` has succeeded with
   `final = true`, every later run returns the stored review. The flow is:
   `require_current_syntheses` passes on the regenerated synthesis, then the recorder reuses
   the old result because `reopen` is true only for non-final reviews. The new conflict
   metadata is never evaluated, and `approved` / `approved_version` stay as they were.
2. **Example.** v1 is approved under `synthesizer.v3`. A prompt bump to v4, a deleted
   synthesis, or `force` regenerates T1's synthesis with a new conflict that the report states
   one-sidedly. `resume-job` regenerates the synthesis, skips the Writer (version ≠ 0), and
   returns the stored `approve`.
3. **Location.** `backend/proofloom/agents/critic.py:689-693` (`reopen`) and `:685`; reuse at
   `backend/proofloom/agents/sql_store.py:218-223`. The revision content
   (`sql_store.py:402-403`) has only `format`, `draft` and `citations`, with no synthesis
   identity. `docs/agents.md:388-392` already documents this ("A review that is already final is
   not re-checked").
4. **Current behaviour.** The stale approval stays valid. The only currency check is that the
   synthesis is current *now*, not that it is the one that was reviewed.
5. **Expected behaviour.** A review is valid only for the exact synthesis set it evaluated. A
   change either invalidates the approval or forces a new review (see policy P7).
6. **Risk.** FN, ending in a stale approval.
7. **Severity.** High. It needs a regeneration event, but prompt bumps are routine, and Phase 5
   (graph re-entry) and Phase 6 (resume after restart) make re-entry paths more frequent.
8. **Recommended fix.**
   - Writer: add `syntheses: {task_id: {for_execution, attempt, prompt_version, sha256}}` to new
     revision content. JSONB, no migration; the 0003 content trigger already freezes it.
   - Critic: compute the same fingerprint from the current syntheses. A mismatch is refused
     (`synthesis_changed`) or treated as a critical issue, and an approval of that version is
     withdrawn.
   - Store the fingerprint in the review. `reopen` returns true when it differs from the
     current one.
   - Revisions written before this change have no fingerprint, so a policy is needed for them
     (treat as unknown → re-review).
9. **Regression tests.**
   - Approve, regenerate with an added conflict, resume: not `approved`.
   - Approve, regenerate an identical synthesis (same hash), resume: reused.
   - Deleted and then recovered synthesis.
   - A pre-fingerprint revision follows the chosen policy.
   - Integration: the same through `run_job` on `proofloom_test`.
10. **Blocks Phase 5.** Yes. At least the decision (P7) and the fingerprint must exist before
    the graph can re-enter the Critic.

### D3. The synthesis path counts a side as "represented" on a bare figure match (probed)

1. **Description.** In the synthesis-declared path, `classify` treats a side as represented
   when any claim cites its row and contains one of its distinguishing figures, whatever metric
   that figure belongs to. The independent path requires an *aligned* claim measurement. The two
   paths therefore apply different metric-identity rules to the same question.
2. **Example.** A known conflict is 1,240 (row A) vs 980 (row B). The claims "Varnholt reviewed
   1,240 documents in 2025." (cites A) and "Varnholt hired 980 staff in 2025." (cites B) give
   `undisclosed_conflict`. With the Writer's automatic Limitations entry they give
   `acknowledged_conflict` (minor).
   - It can turn a true `one_sided_conflict` (major) into `acknowledged` (minor): side B is
     "represented" only by an unrelated claim that happens to share its value.
   - It can also create an FP issue where no side is really stated.
3. **Location.** `backend/proofloom/agents/conflicts.py:202-212` (`classify`, lines 205-206).
4. **Current behaviour.** Any matching figure value represents the side.
5. **Expected behaviour.** The same rule as the independent path: the side's figure must be
   stated by a claim measurement aligned with that side's measurement (`claim_match`), or at
   least by a measurement of the same clause.
6. **Risk.** Both directions; the FN direction needs a coincidental value.
7. **Severity.** Medium.
8. **Recommended fix.** Build `KnownConflict` sides from `measures` measurements whose value is
   a distinguishing figure, and reuse the independent anchoring to decide "stated". Fix it
   together with D1, because both live in the synthesis/independent hand-off.
9. **Regression tests.** The example above, with and without Limitations. The existing
   `test_citing_a_side_for_an_unrelated_figure_does_not_represent_it` must keep passing.
10. **Blocks Phase 5.** No. Recommended in the same change as D1.

### D4. Critic finish does not re-check that the synthesis is still current (code)

1. **Description.** `require_current_syntheses` runs once, on the view loaded before the LLM
   calls. `CriticDomain.apply` re-checks only that the report version is current and that the
   verdict set is complete. A Synthesizer regeneration that commits between load and finish
   does not stop the review from being applied. The two agents lock different parents: the job
   row for the Critic, the task row for the Synthesizer.
2. **Example.** Phase 5 dispatches the Synthesizer (regenerating T1) and the Critic for the same
   job concurrently. The Critic approves against the old metadata.
3. **Location.** `backend/proofloom/agents/critic.py:601-640`.
4. **Current behaviour.** Not reachable in the Stage 4.7 sequential driver; possible under
   parallel orchestration.
5. **Expected behaviour.** `apply` re-reads the cited tasks' synthesis fingerprints (D2) inside
   the finish transaction and refuses (`stale_review` / `synthesis_changed`) on a change.
6. **Risk.** FN (stale approval).
7. **Severity.** Medium.
8. **Recommended fix.** The same fingerprint as D2, re-checked in `apply`. Alternatively, the
   Phase 5 graph guarantees that the Synthesizer of every cited task finishes before the Critic
   starts and never runs during it.
9. **Regression tests.** An integration test that commits a regenerated synthesis between
   `load` and `apply` (a fake store hook) and expects refusal.
10. **Blocks Phase 5.** Conditional: yes if the Phase 5 graph can run the Synthesizer and the
    Critic of one job concurrently.

### D5. Documentation errors: the "completions" veto example and the "fail closed" label (probed)

1. **Description.** Two statements in `docs/agents.md` do not match the code.
   - **The veto example.** The docs say that "1,240 heat pump completions" vs "980 completed
     installations" is vetoed. It is not, because `stem("completions") == stem("completed") ==
     "complet"`. The same collision exists for cancellations/cancelled (`cancell`) and
     rejections/rejected (`reject`). It does not exist for approvals/approved (`approval` vs
     `approv`), registrations/registered, applications/applied or deliveries/delivered. So the
     stage-noun veto treats "N completions" as the same metric as "N completed X", but
     "N approvals" as a different metric from "N approved X".
   - **The "fail closed" label.** The docs label the independent detector's false negatives as
     "(fail closed)". With respect to approval they fail *open*: no issue is raised and the
     report can be approved (see L6).
2. **Example.** `compare(1,240 heat pump completions, 980 completed heat pump installations)`
   returns `conflict` and `entity_vetoed` returns `False`.
3. **Location.** `docs/agents.md:405` and `:425-427`; `backend/proofloom/agents/measures.py:161-185`
   (`stem`, `STAGE_NOUN_STEMS`) and `:508-517`.
4. **Current behaviour.** As probed. The behaviour for completions is arguably *right*; the docs
   are wrong.
5. **Expected behaviour.** The docs describe the actual behaviour, and the stage-noun handling
   is consistent across nouns (a policy choice, P5/P6).
6. **Risk.** It misleads reviewers about where the safety net is.
7. **Severity.** Low.
8. **Recommended fix.** Correct the docs. Optionally, add an explicit noun-to-verb equivalence
   table (approval↔approved, …) instead of relying on stem collisions.
9. **Regression tests.** Pin the stem pairs above, so that a stemmer change cannot silently flip
   veto behaviour.
10. **Blocks Phase 5.** No.

### D6. Uncited synthesis-conflict sides are not hash-verified (code)

1. **Description.** `known_conflicts` reads `row.passage` for every side, including uncited
   sides loaded through `owned_evidence`, without checking `passage_hash`. Cited rows are
   hash-checked by `structural_issues` (a critical issue). Uncited rows are checked by nothing.
2. **Example.** An uncited side whose passage was altered bypassing the `evidence_immutable`
   trigger loses its distinguishing figure, so the conflict is dropped.
3. **Location.** `backend/proofloom/agents/conflicts.py:184-189`;
   `backend/proofloom/agents/critic.py:257-259`.
4. **Current behaviour.** The altered text is used as is.
5. **Expected behaviour.** A side with `passage_hash(row.passage) != row.passage_hash` fails
   closed: a critical issue, or the conflict treated as unavailable metadata (refuse).
6. **Risk.** FN. It needs a database tamper that bypasses the trigger.
7. **Severity.** Low.
8. **Recommended fix.** Check the hash in `known_conflicts`, and give a hash-inconsistent side
   a critical code such as `evidence_hash_mismatch` with a `conflict:` target.
9. **Regression tests.** A tampered uncited side yields a critical issue (unit and integration,
   using the existing `session_replication_role` tamper technique).
10. **Blocks Phase 5.** No.

### D7. The synthesis path parses numbers with a different grammar from the independent path (probed)

1. **Description.** `conflicts.figures` has its own regex. It reads `"2,9"` as {2, 9}, where the
   grounding and measures grammar fails closed with no figure. It drops the sign (`-980` →
   980). It also offers the unscaled value (`1.24 thousand` → {1.24, 1240}). The synthesis path,
   the represented check and `discloses` use this parser; the independent path uses
   `grounding._NUMBER`.
2. **Example.** A Limitations entry "Conflicting evidence: 2,9 vs 980" is read as stating 9 and
   980.
3. **Location.** `backend/proofloom/agents/conflicts.py:104-123`.
4. **Current behaviour.** Two grammars.
5. **Expected behaviour.** One number grammar, shared with `agents.grounding`, with the same
   fail-closed ambiguity rules.
6. **Risk.** FP or FN in disclosure and representation matching on unusual formats.
7. **Severity.** Low.
8. **Recommended fix.** Implement `figures` on top of `grounding.terms(..., claim=False)`.
9. **Regression tests.** A parity table of number formats across `figures`, `grounding` and
   `measures`.
10. **Blocks Phase 5.** No.

---

## 2. Known limitations

The cases below are deliberate, conservative heuristics. **Fail-closed** applies only to the
first group, false positives that *block* approval. The false-negative group *does not* fail
closed: it raises no issue, and the decision then rests on the per-claim LLM verdict, which by
design cannot see cross-claim conflicts.

### 2a. False positives (fail-closed: they block approval)

#### L1. Sub-stages within one stage class are comparable (probed)

1. **Description.** Stage is coarse (`intent` / `completion` / `cancelled`), so distinct
   pipeline steps inside one class compare as the same metric.
2. **Examples.** Each of these gives `undisclosed_conflict`:
   - "approved 1,240 heat pump applications" vs "registered 980 heat pump applications"
   - "projected 1,240 installations" vs "approved 980 installations"
   - "delivered 1,240 heat pumps" vs "installed 980 heat pumps"
3. **Location.** `backend/proofloom/agents/measures.py:110-123`.
4. **Current behaviour.** A conflict. This is tested as intended:
   `test_approved_vs_registered_applications_still_conflicts_substages_deferred`.
5. **Expected behaviour.** Not comparable when the sub-stages differ (the P5 decision).
6. **Risk.** FP, leading to revise or unresolved.
7. **Severity.** Medium.
8. **Recommended fix.** Sub-stage tokens (approved, registered, applied, planned, projected,
   delivered, installed, commissioned, paid) compared after the class check, if P5 is approved.
9. **Regression tests.** The three pairs above, both orders, plus the live pair, which must still
   conflict.
10. **Blocks Phase 5.** No.

#### L2. Sub-counts and extra qualifiers are compared with totals (probed)

1. **Description.** One extra descriptor stem rarely breaks the Jaccard threshold (≥ 0.5 with
   ≥ 2 shared stems), and lower-case qualifiers are not subjects.
2. **Examples.** Each of these, in separate rows, gives `undisclosed_conflict`:
   - "Varnholt installed 1,240 heat pumps" vs "… 120 heat pumps in schools"
   - "… 300 heat pumps in rural areas"
   - "1,240 households" vs "300 low-income households"

   Inside one passage the sub-count only makes the anchor ambiguous
   (`test_a_sub_count_in_the_same_passage_keeps_the_anchor_ambiguous`). Across rows it
   conflicts.
3. **Location.** `backend/proofloom/agents/measures.py:444-468` (`context_match`) and `:475-505`
   (the fallback tolerates extra *claim* stems).
4. **Current behaviour.** A conflict.
5. **Expected behaviour.** Not comparable when one side carries a scope qualifier the other
   lacks (in/among/for + noun, or adjectives such as low-income, rural, urban, private, public,
   school, residential).
6. **Risk.** FP.
7. **Severity.** Medium.
8. **Recommended fix.** A "scope qualifier" set. An asymmetric qualifier makes the pair
   `not_comparable:different_scope`. Apply it in `compare` and in the `claim_candidate`
   fallback, so claim alignment and evidence pairing stay consistent.
9. **Regression tests.** The three pairs above; the live pair still conflicts; the qualifier on
   the claim side only (low-income claim vs total evidence) does not anchor.
10. **Blocks Phase 5.** No.

#### L3. Geographic containment passes the subject-subset rule (probed)

1. **Description.** Subjects compare as "smaller ⊆ larger". A national total and a town figure
   that names the country are therefore comparable.
2. **Example.** "In 2025, Germany installed 356,000 heat pumps." vs "In 2025, Varnholt in Germany
   installed 980 heat pumps." gives `undisclosed_conflict`.
3. **Location.** `backend/proofloom/agents/measures.py:461-463` and `:498-500`.
4. **Current behaviour.** A conflict. The rule exists so that an attribution ("Regional Energy
   Office, Varnholt") can contain the place ("Varnholt").
5. **Expected behaviour.** Not comparable when the larger set adds a proper noun that is a place
   rather than a source attribution.
6. **Risk.** FP.
7. **Severity.** Medium.
8. **Recommended fix.** Exclude subjects that follow reporting or attribution words ("by the …",
   "according to …") from the subset test, and require equal *place* subjects. A place
   gazetteer is out of scope, so a positional rule is the realistic option.
9. **Regression tests.** The example above; the live S1/S2 attribution case still conflicts.
10. **Blocks Phase 5.** No.

#### L4. An exact value can anchor the wrong measurement (probed)

1. **Description.** When several candidates match, the one with the claim's value is anchored,
   even when it is a sub-count and the claim presents it as a total.
2. **Example.** Row A: "Varnholt installed 980 heat pumps. Varnholt installed 1,240 heat pumps in
   homes." Row B: "Varnholt installed 980 heat pumps." The claim "Varnholt installed 1,240 heat
   pumps" (citing A) anchors the *homes* figure as stated, and pairs it with B's 980. The result
   is `undisclosed_conflict`, although both sources agree on 980. The report *is* wrong, but the
   issue names a source conflict rather than a misstated claim.
3. **Location.** `backend/proofloom/agents/conflicts.py:303-309`.
4. **Current behaviour.** The pair is flagged under a misleading code.
5. **Expected behaviour.** No anchor when the exact-value survivor has qualifiers (L2) that the
   claim lacks. The misstatement is left to the verdict.
6. **Risk.** A wrong diagnosis rather than a wrong decision: approval is blocked either way.
7. **Severity.** Low.
8. **Recommended fix.** Falls out of L2's scope rule.
9. **Regression tests.** The example above.
10. **Blocks Phase 5.** No.

#### L5. A spurious synthesis-declared conflict can block approval (code; documented)

1. **Description.** The synthesis path trusts the model's conflict list. It does not run
   `compare`, so it can flag what the independent path would reject, for example a budget of
   3.1 million vs 2.9 million paid. The independent path never re-evaluates that pair, because
   it is skipped.
2. **Example.** A report stating only the budget gives `one_sided_conflict` (major).
3. **Location.** `backend/proofloom/agents/conflicts.py:171-199`; `docs/agents.md:401-403`.
4. **Current behaviour.** Major when one-sided. When both sides are stated it is minor, because
   of the automatic disclosure (P2).
5. **Expected behaviour.** Policy. Either keep trusting the Synthesizer (fail-closed) or require
   `compare` ≠ `not_comparable` for a known conflict to count.
6. **Risk.** FP.
7. **Severity.** Low.
8. **Recommended fix.** Decision only. If it changes, keep the material-figure rule and add
   alignment.
9. **Regression tests.** The budget vs paid case under whichever policy is chosen.
10. **Blocks Phase 5.** No.

### 2b. False negatives (no issue, so approval can follow)

#### L6. Missing subject or period disables the conflict check (probed)

1. **Description.** A measurement needs at least one non-sentence-initial proper noun and a
   resolved period. A claim never inherits a period.
2. **Examples.**
   - "In 2025, 1,240 households installed heat pumps." vs "In 2025, 980 households installed
     heat pumps.": nothing is compared, and no counts are recorded.
   - "By December 2025" vs "in 2025": `different_period`.
3. **Location.** `backend/proofloom/agents/measures.py:316-331` and `:459-467`;
   `backend/proofloom/agents/conflicts.py:298`.
4. **Current behaviour.** No issue, and nothing in the review records that the check could not
   run. `Detection.counts` is not persisted.
5. **Expected behaviour.** Either a weaker comparison when *both* sides lack a subject but every
   other rule holds, or a recorded signal that the conflict check was unavailable for those
   claims (P8).
6. **Risk.** FN, ending in approval. Subject-less claims are common in model-written prose.
7. **Severity.** Medium-High.
8. **Recommended fix.** Decide P8 first. At minimum, persist anchored/unanchored counts in the
   review so evaluations can measure coverage.
9. **Regression tests.** The two-subject-less-rows case pinned to the chosen policy.
10. **Blocks Phase 5.** No, but it should be measured in the Phase 9 evaluation.

#### L7. Unknown stage verbs, antecedents, periods, rounding and qualifiers are skipped (probed; documented)

1. **Description.** Several kinds of figure are never compared:
   - stage verbs outside the lexicon, such as "fitted" (gives `stage_unknown`);
   - figures whose antecedent is in another sentence ("It counted 980");
   - approximations, bounds, ranges and negated clauses (skipped at extraction);
   - unconverted units (kWh vs MWh);
   - possibly rounded pairs (1,200 vs 1,240).
2. **Example.** "Varnholt fitted 1,240 heat pumps" vs "Varnholt installed 980 heat pumps" gives
   `not_comparable:stage_unknown`.
3. **Location.** `backend/proofloom/agents/measures.py:110-123`, `:282-293` and `:535-544`.
4. **Current behaviour.** No issue.
5. **Expected behaviour.** Largely acceptable; widen the lexicon only from evaluation data.
6. **Risk.** FN.
7. **Severity.** Medium.
8. **Recommended fix.** An evaluation-driven lexicon (put in, fitted, set up, rolled out), and
   unit scaling within a family.
9. **Regression tests.** One pinned case per category (several exist in `test_skipped_figures`
   and `test_period_context`).
10. **Blocks Phase 5.** No.

#### L8. Ambiguous anchors anchor nothing (code and tests)

1. **Description.** When there are several candidates and none has the claim's value, nothing
   is anchored (`ambiguous_anchor`). This is the correct conservative choice, and the entity
   veto never resolves the ambiguity (tested).
2. **Example.** `test_paraphrased_units_stay_ambiguous`.
3. **Location.** `backend/proofloom/agents/conflicts.py:305-309`.
4. **Current behaviour.** No issue.
5. **Expected behaviour.** As now. It could feed the P8 signal.
6. **Risk.** FN.
7. **Severity.** Low.
8. **Recommended fix.** None beyond P8.
9. **Regression tests.** Exist.
10. **Blocks Phase 5.** No.

#### L9. Non-numeric conflicts are not checked (code; documented)

1. **Description.** A synthesis conflict whose description has no figure is ignored by both
   paths. Only the verdict can catch it, and only within one claim's passages.
2. **Example.** "The sources disagree on whether the programme was extended."
3. **Location.** `backend/proofloom/agents/conflicts.py:180-182`.
4. **Current behaviour.** No issue.
5. **Expected behaviour.** Policy: at minimum a minor `non_numeric_conflict` when a declared
   non-numeric conflict's sides are both cited.
6. **Risk.** FN.
7. **Severity.** Medium.
8. **Recommended fix.** Decision; a representation check is possible on citations alone.
9. **Regression tests.** `test_a_non_numeric_conflict_is_not_checked`, updated to match the
   decision.
10. **Blocks Phase 5.** No.

### 2c. Fail-closed controls verified as working

These were checked and found correct. No action is needed.

- **Snapshot integrity.** A missing row gives `unresolvable_ref`; another job's or task's row
  gives `foreign_ref`; a passage that differs from the row or snapshot hash gives
  `evidence_hash_mismatch`. All are critical (`critic.py:340-354`). The independent pool
  applies the same three checks before use (`conflicts.py:260-278`). Uncited rows and snippets
  never enter the pool.
- **Claims vs draft.** Persisted claims must equal the draft's cited sentences with their
  evidence sets, else `reference_mismatch`, critical (`critic.py:377-384`).
- **Synthesis availability.** Every cited task needs a finished Stage 5, a stored and valid
  synthesis, `for_execution` = the current execution and the current prompt version. Otherwise
  the run is refused *before* it is recorded (`critic.py:173-206`). Task summaries are job-scoped
  (`task_summaries_stmt`), and uncited conflict sides are job- and cited-task-scoped
  (`owned_evidence_stmt`).
- **Cited evidence is immutable.** `evidence_immutable` trigger, and Stage 5 reruns of cited
  tasks are refused (`research/sql_store.py:94,124`, `evidence_cited`). So *evidence* cannot
  change under an approval; only the synthesis can (D2).
- **Finish checks.** The revision must be current (`stale_review`). Verdicts must cover exactly
  the database claims with matching hashes, and an approval needs `final` and no unverified
  verdict (`critic.py:610-626`).
- **The model cannot override the checks.** Conflict issues are structural and are added
  regardless of verdicts. The model supplies only enum-constrained per-claim verdicts.
- **Revisions and approval.** A new revision resets the report to `draft` and keeps
  `approved_version` (`reports.py:143-145`). Consumers must treat "approved" as
  `approved_version == current_version`. See U7.

---

## 3. Policy decisions requiring human approval

The current disclosure policy is unchanged by this review. The items below are the decisions
the findings expose.

### P1. A conflict only the independent path finds can never be disclosed (code)

1. **Description.** Limitations are produced deterministically by the Writer from the
   synthesis conflicts plus the omission notice (`writer.py:321-331`). The Writer takes no
   Critic feedback (no reference to issues in `writer.py`). A conflict found only by the
   independent path, which is exactly the live regression, is therefore always
   `undisclosed_conflict` or `one_sided_conflict` (major) in every revision. With the Phase 5
   bounded revision loop (`max_revision_iterations = 2`), such a job can only end
   `unresolved`, unless the model happens to drop one side's claim.
2. **Example.** The live 1,240 vs 980 case with `conflicts=[]`: v1, v2 and v3 are all major, so
   the job ends `unresolved`.
3. **Location.** `backend/proofloom/agents/writer.py:88-89` and `:321-331`;
   `backend/proofloom/agents/conflicts.py:344`.
4. **Decision required.** How may a revision disclose a Critic-detected conflict? Options:
   - (a) The Writer receives conflict targets (evidence ids only, no text) and renders a
     deterministic Limitations entry from the two evidence figures and sources.
   - (b) The Synthesizer is re-run with the Critic's finding.
   - (c) Such conflicts always need human review (Phase 6 `interrupt()`).
5. **Risk if undecided.** Revision-loop churn and systematic `unresolved` outcomes. This is not
   unsafe.
6. **Severity.** High (design).
7. **Regression tests (after the decision).** v1 has an independent-only conflict, v2 carries
   the chosen disclosure, and v2's review is `acknowledged_conflict` (or an interrupt).
8. **Blocks Phase 5.** **The decision is required before the revision loop is designed.** Code
   can follow within Phase 5.

### P2. Synthesis-declared conflicts disclose themselves through the Writer prefix (code)

1. **Description.** Every synthesis conflict becomes the Limitations entry
   `"Conflicting evidence: " + description`. The prefix always matches `DISCLOSURE_CUE`, and the
   material-figure rule guarantees that the description names a figure of every side. So *every*
   synthesis-declared conflict with all sides represented is automatically `acknowledged`
   (minor). The cue requirement therefore only matters for text the Writer never emits. In the
   current pipeline the cue check, negated cues ("do not conflict" counts, probed) and loose cues
   ("different", probed) have no practical effect. They would matter if Limitations ever became
   model-written.
2. **Example.** `test_live_scenario_with_the_partial_verdict_still_approves`: the declared
   conflict plus the prefix gives minor, and approval.
3. **Location.** `backend/proofloom/agents/writer.py:89` and `:324`;
   `backend/proofloom/agents/conflicts.py:98-100` and `:215-225`.
4. **Decision required.**
   - Is a Synthesizer-authored description, prefixed deterministically, sufficient disclosure
     for approval?
   - If Limitations ever become model-written, should negated cues be excluded (for example a
     `grounding.negated`-style check on the cue clause) and `differ\w*` be narrowed?
   - Should only `draft.limitations` count? Current answer: yes. Body text, summary and open
     questions never reach `discloses` (verified at `critic.py:388-394`).
5. **Risk.** If the policy is too loose: a disclosure that says little ("Conflicting evidence:
   1,240 vs 980") permits approval.
6. **Severity.** Medium.
7. **Regression tests.** Pin the current behaviour (the negated cue counts) explicitly, so a
   policy change is deliberate. Today it is only documented.
8. **Blocks Phase 5.** A decision is needed if Phase 5 lets the Writer author Limitations text.

### P3. An acknowledged conflict (minor) allows auto-approval

- **Description.** An acknowledged conflict costs 2 points and does not block (`decide.py`).
- **Decision.** Should any acknowledged numeric conflict require a human checkpoint (Phase 6)
  before final approval?
- **Severity.** Medium.
- **Blocks Phase 5.** No, because Phase 6 owns `interrupt()`. The answer shapes the Phase 5
  state model, though.

### P4. Open questions that name the discrepancy do not count as disclosure

- **Description.** In the live report, the open question "The discrepancy between the 1,240
  reported installations and the 980 …" was not counted. This is tested in
  `test_6_figures_only_in_open_questions_stay_major`.
- **Decision.** Keep (recommended: an open question states uncertainty, not that the report
  presents both values), or count gaps that carry a cue and both figures.
- **Severity.** Low.
- **Blocks Phase 5.** No.

### P5. Should stage classes be split into sub-stages?

- **Description.** The trade-off between L1 (FP) and FN: splitting stops "approved" vs
  "registered" from conflicting, but also hides real disagreements reported with different
  verbs.
- **Decision.** Approve the split, and decide which verbs are equivalent (for example installed
  ≡ completed?).
- **Severity.** Medium.
- **Blocks Phase 5.** No.

### P6. Should non-stage entity nouns be compared (households vs heat pumps)?

- **Description.** Non-stage entities are never compared, by design: the live pair counts
  *households* against *installations*, and is meant to conflict. So "1,240 households
  installed heat pumps" vs "Varnholt installed 980 heat pumps" conflicts (probed), although a
  household could install more than one. D5's stem collisions also make the stage-noun
  equivalences inconsistent.
- **Decision.** Keep entity-blind comparison for non-stage nouns, or add an explicit
  equivalence table (household ≈ installation ≈ heat pump for this domain?).
- **Severity.** Medium.
- **Blocks Phase 5.** No.

### P7. What happens to an approval when its synthesis changes? (with D2)

- **Decision.** Choose one:
  - (a) withdraw the approval and re-review automatically;
  - (b) withdraw the approval and require a new revision;
  - (c) keep the approval but flag it.

  Also decide how revisions written before fingerprints existed are treated.
- **Recommendation.** (a) when the fingerprint differs and the evidence is the same. Treat a
  pre-fingerprint revision as "unknown", which means re-review.
- **Blocks Phase 5.** **Yes** (it is the decision behind D2).

### P8. Is approval acceptable when the conflict check could not run?

- **Description.** When no claim measurement could be anchored (L6–L8), the review is
  indistinguishable from "checked, no conflict".
- **Decision.** Choose one:
  - (a) accept, and document it (current behaviour);
  - (b) persist coverage counts (anchored, unanchored, ambiguous) in the review, which is
    informational;
  - (c) add a minor `conflict_check_incomplete` when a multi-source numeric report has no
    anchored pair.
- **Recommendation.** (b) now, (c) after evaluation data.
- **Blocks Phase 5.** No.

---

## 4. Unverified risks requiring additional tests

| ID | Risk | Why it is unverified | Test to add | Blocks Phase 5 |
|---|---|---|---|---|
| U1 | Approval reuse after synthesis regeneration (D2) | Inferred from `reopen` and `sql_store.py:218-223`; no test covers *final* review + later regeneration (the driver test covers only a refusal before the first review) | Unit and integration: approve → regenerate with an added conflict → `run_job` | With D2 |
| U2 | Critic/Synthesizer interleaving (D4) | No concurrency test; not reachable in the sequential driver | Integration with a hook between `load` and `apply` | Only if Phase 5 runs them concurrently |
| U3 | Cross-pair disclosure: one Limitations entry that shares both values discloses a different pair (probed: "1,240 applications vs 980 approvals" discloses a 1,240 vs 980 installations pair) or a cross-task pair | Function-level probe only; not tested at report level | Critic-level test with two conflicts sharing values | No |
| U4 | Several distinct conflicts between the same two rows collapse into one target (the most severe code is kept) | Not tested; also limits issue history across revisions | Two figure pairs in rows A/B, one acknowledged and one undisclosed → one major | No |
| U5 | Comparative one-sentence claims ("1,240 households … vs 980 counted by the Office"): the second figure gets an empty or weak descriptor, so it may not count as stating side B (probed: "vs" gives the 980 a descriptor of `{pump, vs}`; the "while" phrasing works) | Only phrasing probes | Report-level test for "vs", "compared with", parentheses | No |
| U6 | Live-model behaviour after the independent detector and claim-alignment changes | No live re-evaluation since synthesizer.v3 hardening; requires approval and RAM | The approved live harness (`tests/live/test_agents_live.py`) | No (recommended before Phase 9) |
| U7 | Consumers reading `reports.status = approved` without checking `approved_version == current_version` | No API or consumer exists yet | API contract test when the report endpoints land | No, but becomes a Phase 5/7 requirement |

---

## Phase 5 readiness recommendation

**Recommendation: not ready yet, but close. Proceed to Phase 5 implementation once the blocking
conditions below are met.** The Critic's fail-closed controls (provenance, hashes, ownership,
synthesis currency at load, finish-time completeness and stale-revision checks) are sound and
well tested. The independent detector closes the live regression. The remaining heuristic
limitations (L1–L9) are acceptable for Phase 5 as long as they are documented and tracked.

Blocking conditions:

1. **D1 fixed.** The synthesis-flag skip applies only to the pair the synthesis path actually
   classifies, with the regression tests listed under D1.
2. **D2 and P7 resolved.** A decision on approval validity when the synthesis changes, plus a
   synthesis fingerprint recorded at write time and checked by the Critic (load, and `reopen`),
   with U1's tests.
3. **P1 decided.** How an independently detected conflict can be disclosed or escalated in a
   revision. Without it, the Phase 5 bounded revision loop cannot converge for the live
   regression class.
4. **D4 / U2, conditionally.** If the Phase 5 graph can run a Synthesizer and the Critic of the
   same job concurrently: either the graph forbids it, or `CriticDomain.apply` re-checks the
   fingerprint.
5. **D5 docs corrected,** so that Phase 5 design does not rely on the wrong veto and "fail
   closed" statements. This is cheap and non-functional.

Not blocking, but recommended in the same follow-up: D3 (shares the hand-off with D1), D6, D7,
pinning tests for P2's current cue behaviour, and persisted coverage counts (P8 option b).

## Assumptions not verified

- **Phase 5 scope.** Taken from the README roadmap ("LangGraph orchestration (typed state, Send
  dispatch, bounded revision loop)"). Whether Phase 5 will run agents of one job concurrently
  (D4) is not specified anywhere I could find.
- **D2 and D4 by code only.** They were established by reading the code; no test or probe
  executed the end-to-end reuse or the race.
- **No database or live runs.** No database or integration test was run for this review, and the
  2,315-test figure is the one reported to me, not re-run in full. Only the 241 offline Critic
  and conflict tests were re-run.
- **Evidence trigger.** The tamper resistance of `evidence_immutable` was taken from the model
  docstring and the earlier verification notes. I did not inspect the migration SQL for this
  review.
- **Frequency.** Real-world rates of L1–L3 and L6 (how often model prose omits subjects or uses
  scoped sub-counts) are unknown without evaluation data.
