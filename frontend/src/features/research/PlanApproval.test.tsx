import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { PlanApproval } from "@/features/research/PlanApproval";
import { mockApi, now, renderApp, signIn } from "@/test/utils";
import type { ApprovalInfo, PlanResponse } from "@/types/api";

const PLAN: PlanResponse = {
  job_id: "j1", attempt: 1, prompt_version: "planner.v1",
  questions: [
    { key: "RQ-001", question: "How efficient were solar modules in 2026?",
      queries: ["solar module efficiency 2026"] },
    { key: "RQ-002", question: "Which module types lead?", queries: [] },
  ],
};
const PENDING: ApprovalInfo = { id: "a1", status: "pending", plan_attempt: 1, created_at: now(),
                                decided_at: null };
const JOB = { id: "j1", topic: "Solar", status: "running", created_at: now(), updated_at: now(),
              started_at: now(), completed_at: null, error: null, report_id: null,
              report_version: null, description: null, plan_attempts: 1, has_plan: true,
              running: true };

describe("plan approval", () => {
  it("shows the actual plan in order with its search queries", async () => {
    signIn();
    mockApi({ "GET /jobs/j1/plan": () => ({ body: PLAN }) });
    renderApp(<PlanApproval jobId="j1" approval={PENDING} topic="Solar" />);
    const items = await screen.findAllByRole("listitem");
    expect(items[0]).toHaveTextContent("How efficient were solar modules in 2026?");
    expect(screen.getByText("solar module efficiency 2026")).toBeInTheDocument();
    expect(screen.getByText("RQ-002")).toBeInTheDocument();
  });

  it("approves once even when clicked twice", async () => {
    signIn();
    const api = mockApi({
      "GET /jobs/j1/plan": () => ({ body: PLAN }),
      "POST /jobs/j1/plan/approve": () => ({ body: { approval: { ...PENDING, status: "approved",
                                                                 decided_at: now() }, job: JOB } }),
    });
    let decided = 0;
    renderApp(<PlanApproval jobId="j1" approval={PENDING} topic="Solar"
                            onDecided={() => { decided += 1; }} />);
    const approve = await screen.findByRole("button", { name: /approve plan/i });
    await userEvent.dblClick(approve);
    await waitFor(() => expect(decided).toBe(1));
    expect(api.calls.filter((c) => c.method === "POST")).toHaveLength(1);
    expect(api.calls.find((c) => c.method === "POST")!.body).toEqual({ feedback: null });
  });

  it("rejects with optional feedback after confirming", async () => {
    signIn();
    const api = mockApi({
      "GET /jobs/j1/plan": () => ({ body: PLAN }),
      "POST /jobs/j1/plan/reject": () => ({ body: { approval: { ...PENDING, status: "rejected" },
                                                    job: { ...JOB, status: "failed" } } }),
    });
    renderApp(<PlanApproval jobId="j1" approval={PENDING} topic="Solar" />);
    await userEvent.click(await screen.findByRole("button", { name: /reject plan/i }));
    const dialog = screen.getByRole("dialog");
    await userEvent.type(screen.getByLabelText(/feedback/i), "Too broad");
    await userEvent.click(within(dialog).getByRole("button", { name: /reject plan/i }));
    await waitFor(() => expect(api.calls.some((c) => c.url === "/jobs/j1/plan/reject")).toBe(true));
    expect(api.calls.find((c) => c.url === "/jobs/j1/plan/reject")!.body)
      .toEqual({ feedback: "Too broad" });
  });

  it("explains a conflicting decision from another session", async () => {
    signIn();
    mockApi({
      "GET /jobs/j1/plan": () => ({ body: PLAN }),
      "POST /jobs/j1/plan/approve": () => ({ status: 409, body: { error: {
        code: "conflict", message: "x", details: { reason: "approval_already_decided" } } } }),
    });
    renderApp(<PlanApproval jobId="j1" approval={PENDING} topic="Solar" />);
    await userEvent.click(await screen.findByRole("button", { name: /approve plan/i }));
    expect(await screen.findByText("This plan was already decided in another session."))
      .toBeInTheDocument();
  });

  it("offers no decision buttons once decided", async () => {
    signIn();
    mockApi({ "GET /jobs/j1/plan": () => ({ body: PLAN }) });
    renderApp(<PlanApproval jobId="j1" approval={{ ...PENDING, status: "approved",
                                                   decided_at: now() }} topic="Solar" />);
    await screen.findByText("How efficient were solar modules in 2026?");
    expect(screen.queryByRole("button", { name: /approve plan/i })).not.toBeInTheDocument();
  });
});

import { within } from "@testing-library/react";
