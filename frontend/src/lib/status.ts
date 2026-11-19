import type { ApprovalState, JobStatus } from "@/types/api";

export type Tone = "neutral" | "accent" | "ok" | "warn" | "bad" | "info";

export interface StatusMeta {
  label: string;
  tone: Tone;
  live: boolean;          // a run is (or may be) in progress
  description: string;
}

export const JOB_STATUS: Record<JobStatus, StatusMeta> = {
  queued: { label: "Queued", tone: "neutral", live: false,
            description: "Created but not started." },
  planning: { label: "Planning", tone: "accent", live: true,
              description: "The Planner is drafting research questions." },
  awaiting_approval: { label: "Awaiting approval", tone: "warn", live: false,
                       description: "The research plan needs your decision." },
  running: { label: "Running", tone: "accent", live: true,
             description: "Research, synthesis, writing and review are in progress." },
  completed: { label: "Completed", tone: "ok", live: false,
               description: "The Critic reviewed the report." },
  failed: { label: "Failed", tone: "bad", live: false,
            description: "The run stopped with an error." },
  cancelled: { label: "Cancelled", tone: "neutral", live: false,
               description: "The job was cancelled." },
  interrupted: { label: "Interrupted", tone: "warn", live: false,
                 description: "The run stopped before finishing and can be resumed." },
};

export function statusMeta(status: JobStatus): StatusMeta {
  return JOB_STATUS[status] ?? { label: status, tone: "neutral", live: false, description: "" };
}

/** Which job actions the backend allows from this state (see the API contract). */
export function jobActions(status: JobStatus, running: boolean, errorCode?: string | null) {
  const rejected = errorCode === "plan_rejected";
  return {
    canResume: !running && (status === "queued" || status === "interrupted"
                            || (status === "failed" && !rejected)),
    canCancel: !running && ["queued", "awaiting_approval", "failed", "interrupted"]
      .includes(status),
    canDecide: status === "awaiting_approval",
  };
}

export interface ApprovalMeta {
  label: string;
  tone: Tone;
  detail: string;
}

const REASONS: Record<string, string> = {
  not_approved: "The Critic has not approved this revision.",
  report_missing: "No report exists yet.",
  binding_missing: "This revision predates approval binding and cannot be approved.",
  scope_changed: "The research topic or description changed after review.",
  plan_changed: "The research plan changed after review.",
  planned_changed: "A planned research task changed after review.",
  synthesis_changed: "A synthesis this report depends on changed after review.",
  binding_unavailable: "Some inputs of this revision are unavailable.",
  revision_binding_mismatch: "The revision no longer matches its reviewed inputs.",
  stale_review: "The review evaluated inputs that have since changed.",
  evidence_changed: "Cited evidence no longer matches the citation snapshot.",
};

/** Approval as the backend's authoritative ``approval_state`` reports it. */
export function approvalMeta(state: ApprovalState | null | undefined): ApprovalMeta {
  if (!state) return { label: "No report", tone: "neutral", detail: "No report exists yet." };
  if (state.approved) {
    return { label: "Approved", tone: "ok",
             detail: `Revision ${state.current_version} is approved and still bound to its reviewed inputs.` };
  }
  const stale = state.approved_version !== null && state.reason !== "not_approved";
  return {
    label: stale ? "Approval invalid" : "Not approved",
    tone: stale ? "bad" : "warn",
    detail: (state.reason && REASONS[state.reason]) || "The report is not approved.",
  };
}

export const SEVERITY_ORDER = ["critical", "major", "minor"] as const;

export function severityTone(severity: string): Tone {
  if (severity === "critical") return "bad";
  if (severity === "major") return "warn";
  return "info";
}

export const CONFLICT_CODES = ["one_sided_conflict", "undisclosed_conflict",
                               "acknowledged_conflict"] as const;
