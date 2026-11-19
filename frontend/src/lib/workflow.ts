// The agent timeline, derived ONLY from persisted events plus the authoritative job status,
// approval and task list. Nothing is estimated: a stage without evidence is "waiting".

import type { ApprovalInfo, JobStatus, ResearchEvent, TaskInfo } from "@/types/api";

export type StageState = "waiting" | "running" | "done" | "failed" | "attention";

export interface Stage {
  key: "planner" | "approval" | "researcher" | "synthesizer" | "writer" | "critic";
  label: string;
  state: StageState;
  detail: string | null;
  durationMs: number | null;
  events: ResearchEvent[];
}

type AgentStage = "planner" | "synthesizer" | "writer" | "critic";

export function sortEvents(events: Iterable<ResearchEvent>): ResearchEvent[] {
  return [...events].sort((a, b) => a.id - b.id);
}

function agentStage(key: AgentStage, label: string,
                    events: ResearchEvent[]): Stage {
  const mine = events.filter((e) => e.agent === key && e.type.startsWith("agent."));
  const started = mine.filter((e) => e.type === "agent.started");
  const finished = mine.filter((e) => e.type === "agent.finished");
  const failed = mine.filter((e) => e.type === "agent.failed");
  const last = mine[mine.length - 1];
  let state: StageState = "waiting";
  if (last?.type === "agent.failed") state = "failed";
  else if (started.length > finished.length + failed.length) state = "running";
  else if (finished.length > 0) state = "done";
  else if (last?.type === "agent.lease_taken") state = "running";
  let durationMs: number | null = null;
  const firstStart = started[0];
  const lastEnd = [...finished, ...failed].sort((a, b) => a.id - b.id).pop();
  if (firstStart && lastEnd && state !== "running") {
    durationMs = Date.parse(lastEnd.created_at) - Date.parse(firstStart.created_at);
  }
  let detail: string | null = null;
  const summary = finished[finished.length - 1]?.payload;
  if (key === "writer" && summary && typeof summary.version === "number") {
    detail = `Revision ${summary.version}`;
  } else if (key === "critic" && summary && typeof summary.decision === "string") {
    detail = `Decision: ${summary.decision}`;
  } else if (key === "synthesizer" && finished.length) {
    detail = `${finished.length} synthesis run${finished.length === 1 ? "" : "s"}`;
  } else if (state === "failed") {
    const err = (last?.payload?.error as { code?: string } | undefined)?.code;
    detail = err ? `Failed: ${err}` : "Failed";
  }
  return { key, label, state, detail, durationMs, events: mine };
}

export function deriveStages(events: ResearchEvent[], status: JobStatus | undefined,
                             approval: ApprovalInfo | null | undefined,
                             tasks: TaskInfo[] | undefined): Stage[] {
  const ordered = sortEvents(events);
  const planner = agentStage("planner", "Planner", ordered);
  const approvalEvents = ordered.filter((e) => e.type.startsWith("approval."));
  let approvalState: StageState = "waiting";
  let approvalDetail: string | null = null;
  if (approval?.status === "pending") {
    approvalState = "attention";
    approvalDetail = "Your decision is required";
  } else if (approval?.status === "approved") {
    approvalState = "done";
    approvalDetail = "Plan approved";
  } else if (approval?.status === "rejected") {
    approvalState = "failed";
    approvalDetail = "Plan rejected";
  } else if (approval?.status === "superseded") {
    approvalDetail = "Superseded";
  }

  const research = ordered.filter((e) => e.agent === "acquisition");
  const counts = { total: tasks?.length ?? 0, done: 0, failed: 0, running: 0 };
  for (const t of tasks ?? []) {
    if (t.status === "completed") counts.done += 1;
    else if (t.status === "failed") counts.failed += 1;
    else if (t.status === "running") counts.running += 1;
  }
  let researchState: StageState = "waiting";
  if (counts.running > 0) researchState = "running";
  else if (counts.total > 0 && counts.done + counts.failed === counts.total && counts.total > 0
           && research.length > 0) researchState = counts.failed === counts.total ? "failed" : "done";
  else if (research.some((e) => e.type === "task.started")) researchState = "running";
  const researchDetail = counts.total
    ? `${counts.done}/${counts.total} questions researched${counts.failed ? `, ${counts.failed} failed` : ""}`
    : null;
  let researchDuration: number | null = null;
  const firstTask = research.find((e) => e.type === "task.started");
  const lastTask = [...research].reverse().find((e) => e.type === "task.completed"
                                                   || e.type === "task.failed");
  if (firstTask && lastTask && researchState !== "running") {
    researchDuration = Date.parse(lastTask.created_at) - Date.parse(firstTask.created_at);
  }

  const stages: Stage[] = [
    planner,
    { key: "approval", label: "Plan approval", state: approvalState, detail: approvalDetail,
      durationMs: null, events: approvalEvents },
    { key: "researcher", label: "Researcher", state: researchState, detail: researchDetail,
      durationMs: researchDuration, events: research },
    agentStage("synthesizer", "Synthesizer", ordered),
    agentStage("writer", "Writer", ordered),
    agentStage("critic", "Critic", ordered),
  ];
  // a run that is no longer live cannot have a running stage: show what the events say
  if (status && !["planning", "running"].includes(status)) {
    for (const s of stages) if (s.state === "running") s.state = "waiting";
  }
  return stages;
}

/** One-line, human description of an event for the activity feed. */
export function describeEvent(e: ResearchEvent): string {
  const p = e.payload ?? {};
  const agent = e.agent ? e.agent.charAt(0).toUpperCase() + e.agent.slice(1) : "";
  switch (e.type) {
    case "job.created": return "Research job created";
    case "job.started": return `Run started (${String(p.mode ?? "run")})`;
    case "job.completed": return `Run completed: ${String(p.stage ?? "")}`.trim();
    case "job.failed": return `Run failed${p.code ? `: ${String(p.code)}` : ""}`;
    case "job.interrupted": return "Run interrupted; it can be resumed";
    case "job.cancelled": return "Job cancelled";
    case "agent.started": return `${agent} started (attempt ${String(p.attempt ?? 1)})`;
    case "agent.finished": return `${agent} finished`;
    case "agent.failed": {
      const code = (p.error as { code?: string } | undefined)?.code;
      return `${agent} failed${code ? `: ${code}` : ""}`;
    }
    case "agent.lease_taken": return `${agent} resumed an interrupted execution`;
    case "approval.requested": return "Plan ready for approval";
    case "approval.decided": return `Plan ${String(p.status ?? "decided")}`;
    case "approval.superseded": return "Pending approval superseded";
    case "task.started": return "Research task started";
    case "search.completed": return `Search returned ${String(p.hits ?? 0)} results`;
    case "source.fetched": return `Fetched ${String(p.host ?? "a source")}`;
    case "source.cached": return `Reused cached ${String(p.host ?? "source")}`;
    case "source.duplicate": return `Skipped duplicate ${String(p.host ?? "source")}`;
    case "source.rejected": return `Rejected ${String(p.host ?? "source")}${p.reason ? ` (${String(p.reason)})` : ""}`;
    case "source.failed": return `Could not fetch ${String(p.host ?? "source")}${p.reason ? ` (${String(p.reason)})` : ""}`;
    case "evidence.selected": return `Stored ${String(p.inserted ?? 0)} evidence passages`;
    case "task.completed": return "Research task completed";
    case "task.failed": return "Research task failed";
    case "report.approval_withdrawn": return `Report approval withdrawn (${String(p.reason ?? "")})`;
    default: return e.type;
  }
}

export function eventTone(e: ResearchEvent): "ok" | "bad" | "warn" | "neutral" | "accent" {
  if (/failed|rejected|withdrawn/.test(e.type) || (e.type === "approval.decided"
                                                   && e.payload?.status === "rejected")) return "bad";
  if (/completed|finished|fetched/.test(e.type) || e.type === "approval.decided") return "ok";
  if (/interrupted|requested|superseded|cancelled/.test(e.type)) return "warn";
  if (/started/.test(e.type)) return "accent";
  return "neutral";
}
