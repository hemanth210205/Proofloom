import { describe, expect, it } from "vitest";

import { approvalMeta, jobActions } from "@/lib/status";
import { deriveStages, describeEvent } from "@/lib/workflow";
import type { ResearchEvent, TaskInfo } from "@/types/api";

let seq = 0;
function ev(type: string, agent: string | null, payload: Record<string, unknown> = {},
            at = "2026-01-01T00:00:00Z"): ResearchEvent {
  seq += 1;
  return { id: seq, job_id: "j", type, agent, created_at: at, payload };
}
const task = (status: string): TaskInfo => ({ id: `t${seq++}`, question_key: "RQ", question: "q",
                                              iteration: 0, status, sources: [] });

describe("agent timeline", () => {
  it("derives stages only from persisted events, status and tasks", () => {
    const events = [
      ev("agent.started", "planner", {}, "2026-01-01T00:00:00Z"),
      ev("agent.finished", "planner", {}, "2026-01-01T00:00:04Z"),
      ev("approval.requested", "driver"),
    ];
    const stages = deriveStages(events, "awaiting_approval",
                                { id: "a", status: "pending", plan_attempt: 1, created_at: "",
                                  decided_at: null }, []);
    expect(stages.map((s) => [s.key, s.state])).toEqual([
      ["planner", "done"], ["approval", "attention"], ["researcher", "waiting"],
      ["synthesizer", "waiting"], ["writer", "waiting"], ["critic", "waiting"]]);
    expect(stages[0]!.durationMs).toBe(4000);
  });

  it("is independent of arrival order and shows failures", () => {
    const a = ev("agent.started", "writer");
    const b = ev("agent.failed", "writer", { error: { code: "llm_timeout" } });
    const stages = deriveStages([b, a], "failed", null, [task("completed")]);
    const writer = stages.find((s) => s.key === "writer")!;
    expect(writer.state).toBe("failed");
    expect(writer.detail).toBe("Failed: llm_timeout");
  });

  it("never shows a running stage when no run is live", () => {
    const stages = deriveStages([ev("agent.started", "critic")], "interrupted", null, []);
    expect(stages.find((s) => s.key === "critic")!.state).toBe("waiting");
    const live = deriveStages([ev("agent.started", "critic")], "running", null, []);
    expect(live.find((s) => s.key === "critic")!.state).toBe("running");
  });

  it("describes events for the activity feed", () => {
    expect(describeEvent(ev("source.failed", "acquisition", { host: "x.org", reason: "timeout" })))
      .toBe("Could not fetch x.org (timeout)");
    expect(describeEvent(ev("approval.decided", "driver", { status: "approved" }))).toBe("Plan approved");
  });
});

describe("status rules", () => {
  it("offers resume only where the backend allows it", () => {
    expect(jobActions("interrupted", false).canResume).toBe(true);
    expect(jobActions("failed", false, "plan_rejected").canResume).toBe(false);
    expect(jobActions("completed", false).canResume).toBe(false);
    expect(jobActions("running", true).canCancel).toBe(false);
  });

  it("reads approval only from approval_state", () => {
    expect(approvalMeta({ approved: true, reason: null, current_version: 1, approved_version: 1 }).label)
      .toBe("Approved");
    expect(approvalMeta({ approved: false, reason: "evidence_changed", current_version: 1,
                          approved_version: 1 }).label).toBe("Approval invalid");
    expect(approvalMeta({ approved: false, reason: "not_approved", current_version: 2,
                          approved_version: 1 }).label).toBe("Not approved");
  });
});
