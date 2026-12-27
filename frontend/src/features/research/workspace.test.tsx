import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import DashboardPage from "@/features/dashboard/DashboardPage";
import NewResearchPage from "@/features/research/NewResearchPage";
import ResearchPage from "@/features/research/ResearchPage";
import { mockApi, now, renderApp, signIn } from "@/test/utils";
import type { JobDetail, JobStatusResponse } from "@/types/api";

const job = (over: Partial<JobDetail> = {}): JobDetail => ({
  id: "j1", topic: "Heat pumps in Varnholt", status: "interrupted", created_at: now(),
  updated_at: now(), started_at: now(), completed_at: null, error: null, report_id: null,
  report_version: null, description: "Installations per year.", plan_attempts: 1,
  has_plan: false, running: false, ...over });

const status = (over: Partial<JobStatusResponse> = {}): JobStatusResponse => ({
  job_id: "j1", status: "interrupted", running: false, error: null, plan_attempts: 1,
  approval: null, tasks: { pending: 0, running: 0, completed: 0, failed: 0, skipped: 0 },
  report_id: null, report_version: null, report_approval: null, last_event_id: 3, ...over });

function sse(frames: Array<{ id: number; type: string; agent: string | null; payload?: object }>,
             end = "interrupted"): Response {
  const text = frames.map((f) => `id: ${f.id}\nevent: ${f.type}\ndata: ${JSON.stringify({
    id: f.id, job_id: "j1", type: f.type, agent: f.agent, created_at: now(),
    payload: f.payload ?? {} })}\n\n`).join("")
    + `event: stream.end\ndata: {"status":"${end}"}\n\n`;
  return new Response(text, { status: 200, headers: { "content-type": "text/event-stream" } });
}

describe("research workspace", () => {
  it("renders persisted events, the workflow and resumes an interrupted job", async () => {
    signIn();
    let resumed = 0;
    const api = mockApi({
      "GET /jobs/j1": () => ({ body: job() }),
      "GET /jobs/j1/status": () => ({ body: status() }),
      "GET /jobs/j1/tasks": () => ({ body: [] }),
      "GET /jobs/j1/events": () => sse([
        { id: 1, type: "job.created", agent: "api" },
        { id: 3, type: "agent.finished", agent: "planner" },          // out of order
        { id: 2, type: "agent.started", agent: "planner", payload: { attempt: 1 } },
        { id: 2, type: "agent.started", agent: "planner", payload: { attempt: 1 } }]),  // dup
      "POST /jobs/j1/resume": () => {
        resumed += 1;
        return { status: 202, body: job({ status: "running", running: true }) };
      },
    });
    renderApp(<ResearchPage />, { route: "/research/j1", path: "/research/:jobId" });
    expect(await screen.findByRole("heading", { name: "Heat pumps in Varnholt" })).toBeInTheDocument();
    expect(screen.getByText("This run was interrupted.")).toBeInTheDocument();
    const feed = await screen.findByRole("list", { name: "Activity" });
    await waitFor(() => expect(within(feed).getAllByRole("listitem")).toHaveLength(3));
    const lines = within(feed).getAllByRole("listitem").map((li) => li.textContent ?? "");
    expect(lines[0]).toContain("Planner finished");                 // newest id first
    expect(lines[2]).toContain("Research job created");
    const timeline = screen.getByRole("list", { name: "Agent workflow" });
    expect(within(timeline).getAllByRole("listitem")[0]).toHaveTextContent("Completed");
    await userEvent.click(screen.getByRole("button", { name: /resume/i }));
    await waitFor(() => expect(resumed).toBe(1));
    const sseCall = api.calls.find((c) => c.url === "/jobs/j1/events")!;
    expect(sseCall.headers.Authorization).toBe("Bearer test-token");
  });

  it("shows an ownership-safe not-found state", async () => {
    signIn();
    mockApi({});
    renderApp(<ResearchPage />, { route: "/research/nope", path: "/research/:jobId" });
    expect(await screen.findByText("Research not found")).toBeInTheDocument();
    expect(screen.getByText(/belongs to another account/i)).toBeInTheDocument();
  });

  it("asks for confirmation before cancelling", async () => {
    signIn();
    let cancelled = 0;
    mockApi({
      "GET /jobs/j1": () => ({ body: job({ status: "awaiting_approval", has_plan: true }) }),
      "GET /jobs/j1/status": () => ({ body: status({ status: "awaiting_approval" }) }),
      "GET /jobs/j1/tasks": () => ({ body: [] }),
      "GET /jobs/j1/plan": () => ({ body: { job_id: "j1", attempt: 1, prompt_version: "p",
                                            questions: [] } }),
      "GET /jobs/j1/events": () => sse([], "cancelled"),
      "POST /jobs/j1/cancel": () => { cancelled += 1; return { body: job({ status: "cancelled" }) }; },
    });
    renderApp(<ResearchPage />, { route: "/research/j1", path: "/research/:jobId" });
    await userEvent.click(await screen.findByRole("button", { name: /^cancel$/i }));
    expect(cancelled).toBe(0);
    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button",
                                                                      { name: /cancel research/i }));
    await waitFor(() => expect(cancelled).toBe(1));
  });

  it("shows a meaningful failure reason on failed tasks with zero sources", async () => {
    signIn();
    mockApi({
      "GET /jobs/j1": () => ({ body: job({ status: "failed" }) }),
      "GET /jobs/j1/status": () => ({ body: status({ status: "failed",
        tasks: { pending: 0, running: 0, completed: 0, failed: 1, skipped: 0 } }) }),
      "GET /jobs/j1/tasks": () => ({ body: [{
        id: "t1", question_key: "q1", question: "How many heat pumps?", iteration: 1,
        status: "failed", error_reason: "search_blocked_challenge", sources: [],
      }] }),
      "GET /jobs/j1/events": () => sse([], "failed"),
    });
    renderApp(<ResearchPage />, { route: "/research/j1", path: "/research/:jobId" });
    const btn = await screen.findByRole("button", { name: /How many heat pumps\?/i });
    expect(btn).toHaveTextContent("Search blocked challenge");
    await userEvent.click(btn);
    expect(screen.getByText("Search provider blocked or challenged the request.")).toBeInTheDocument();
    expect(screen.queryByText("No sources recorded yet.")).not.toBeInTheDocument();
  });
});

describe("new research", () => {
  it("creates a job with one idempotency key per draft and opens it", async () => {
    signIn();
    let attempts = 0;
    const api = mockApi({
      "POST /jobs": () => {
        attempts += 1;
        if (attempts === 1) return { status: 503, body: { error: { code: "service_unavailable",
                                                                   message: "Try again", details: null } } };
        return { status: 201, body: job({ id: "new1", status: "planning" }) };
      },
    });
    renderApp(<NewResearchPage />, { route: "/research/new", path: "/research/new" });
    await userEvent.click(screen.getByRole("button", { name: /create research/i }));
    expect(screen.getByText(/at least 3 characters/)).toBeInTheDocument();
    expect(api.calls).toHaveLength(0);
    await userEvent.type(screen.getByLabelText("Research topic"), "  Heat   pumps in Varnholt ");
    await userEvent.click(screen.getByRole("button", { name: /create research/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Try again");
    await userEvent.click(screen.getByRole("button", { name: /create research/i }));
    expect(await screen.findByTestId("elsewhere")).toBeInTheDocument();     // navigated
    const [first, second] = api.calls;
    expect(first!.body).toEqual({ topic: "Heat pumps in Varnholt", description: null, start: true });
    expect(first!.headers["Idempotency-Key"]).toBeTruthy();
    expect(second!.headers["Idempotency-Key"]).toBe(first!.headers["Idempotency-Key"]);
  });
});

describe("dashboard", () => {
  it("lists real jobs with status and authoritative report approval", async () => {
    signIn();
    mockApi({
      "GET /auth/me": () => ({ body: { id: "u", email: "ada@example.com", display_name: "Ada Lovelace",
                                       is_active: true, created_at: now(), last_login_at: now() } }),
      "GET /jobs": () => ({ body: { items: [
        job({ id: "a", topic: "Plan pending", status: "awaiting_approval" }),
        job({ id: "b", topic: "Done", status: "completed", report_id: "r1", report_version: 1 })],
        total: 2, limit: 10, offset: 0 } }),
      "GET /reports": () => ({ body: { items: [{ id: "r1", job_id: "b", title: "T", topic: "Done",
        current_version: 1, created_at: now(), updated_at: now(),
        approval: { approved: true, reason: null, current_version: 1, approved_version: 1 } }],
        total: 1, limit: 100, offset: 0 } }),
    });
    renderApp(<DashboardPage />);
    expect(await screen.findByText("Your Research Workspace")).toBeInTheDocument();
    const table = await screen.findByRole("table");
    expect(within(table).getByText("Plan pending")).toBeInTheDocument();
    expect(within(table).getByText("Awaiting approval")).toBeInTheDocument();
    expect(await within(table).findByText("Approved")).toBeInTheDocument();
    expect(screen.getByText(/1 plan awaiting your approval/i)).toBeInTheDocument();
  });

  it("shows an empty state, not fabricated data", async () => {
    signIn();
    mockApi({
      "GET /auth/me": () => ({ body: { id: "u", email: "x@example.com", display_name: null,
                                       is_active: true, created_at: now(), last_login_at: null } }),
      "GET /jobs": () => ({ body: { items: [], total: 0, limit: 10, offset: 0 } }),
      "GET /reports": () => ({ body: { items: [], total: 0, limit: 100, offset: 0 } }),
    });
    renderApp(<DashboardPage />);
    expect(await screen.findByText("No research yet")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});
