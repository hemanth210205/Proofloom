# Backend contract gaps found while building the frontend

Proof-Loom Studio uses only what `docs/frontend-api-contract.md` documents. The gaps below
limit the UI; none of them is papered over with invented data. Nothing in the backend was
changed for the frontend.

| # | Gap | Effect in the UI | Possible backend change |
|---|---|---|---|
| 1 | `JobSummary` carries no report approval state | The dashboard and history fetch `GET /reports?limit=100` to show approval per job; beyond the 100 most recent reports the table shows "Available" instead of an approval badge | add an `approval` object (from `approval_state`) to job summaries that have a report |
| 2 | No endpoint lists a task's evidence passages | The source explorer shows the passages that are **cited** (from `/citations`) and, per task, source status and evidence **counts** (from `/tasks`), but not uncited passages | `GET /jobs/{id}/tasks/{task_id}/evidence` (owner-scoped, passages + hashes) |
| 3 | No projects API | The sidebar has no Projects section (jobs are grouped in one implicit project server-side) | project CRUD and `project_id` on jobs |
| 4 | No search endpoint | The top bar has no search (none would be backed by data) | `GET /jobs?q=` over topics |
| 5 | No product API to create a report revision | Revision history is read-only; no "revise" action exists | an explicit, approval-guarded "write next revision" operation (the Critic's feedback is already stored) |
| 6 | Agent events carry no durations | Stage durations are computed from event timestamps (`created_at` = the inserting transaction's start), so they are approximate | include `duration_ms` in `agent.finished` / `agent.failed` payloads |
| 7 | No token refresh | A session ends when the JWT expires (default 60 minutes); the user signs in again | a refresh-token flow, or a longer-lived session endpoint |
| 8 | `CitationOut` does not name the research question | The UI maps `task_id` to the question through `GET /jobs/{id}/tasks` | include `question_key` / `question` |
| 9 | Runs live inside the API process | A server restart interrupts a run; the job then shows `interrupted` (or remains `running` if the process was killed) until the user resumes it | a durable worker (out of scope for Phase 5) |
