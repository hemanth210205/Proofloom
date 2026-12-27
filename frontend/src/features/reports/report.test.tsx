import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { CriticPanel } from "@/features/critic/CriticPanel";
import ReportPage from "@/features/reports/ReportPage";
import { mockApi, now, renderApp, signIn } from "@/test/utils";
import type { ApprovalState, Citation, ReportDetail, Review, RevisionDetail } from "@/types/api";

const REVISION: RevisionDetail = {
  report_id: "r1", version: 2, created_at: now(), title: "Heat pumps in Varnholt",
  summary: [[{ text: "Installations rose sharply.", refs: ["T1-E1"] }]],
  sections: [{ heading: "How many households installed a heat pump?",
               paragraphs: [[{ text: "The council reported 1,240 households.", refs: ["T1-E1"] },
                             { text: "An audit counted 980 installations.", refs: ["T1-E2"] }]] }],
  limitations: ["Conflicting evidence: 1,240 vs 980."], open_questions: ["Why the gap?"],
  markdown: "# Heat pumps", critic_score: 88,
  claims: [{ id: "c1", section: "section:1", text: "The council reported 1,240 households.",
             verification_status: "supported", confidence: 1, evidence_ids: ["e1"] },
           { id: "c2", section: "section:1", text: "An audit counted 980 installations.",
             verification_status: "partially_supported", confidence: 0.5, evidence_ids: ["e2"] }],
};
const CITATIONS: Citation[] = [
  { ref: "T1-E1", evidence_id: "e1", task_id: "t1", source_id: "s1", url: "https://council.example/report",
    title: "Council year-end statement", domain: "council.example", publication_date: null,
    retrieved_at: now(), provenance: "same_text", passage: "1,240 households installed a heat pump.",
    passage_hash: "h1", integrity: "ok" },
  { ref: "T1-E2", evidence_id: "e2", task_id: "t1", source_id: "s2", url: "https://audit.example/x",
    title: "Regional Energy Office audit", domain: "audit.example", publication_date: null,
    retrieved_at: now(), provenance: "same_text", passage: "980 completed installations.",
    passage_hash: "h2", integrity: "ok" },
];
const APPROVAL: ApprovalState = { approved: false, reason: "synthesis_changed", current_version: 2,
                                  approved_version: 2 };
const REPORT: ReportDetail = { id: "r1", job_id: "j1", title: REVISION.title, topic: "Heat pumps",
                               current_version: 2, created_at: now(), updated_at: now(),
                               approval: APPROVAL, revisions: 2, current_revision: REVISION };
const CONFLICT_REVIEW: Review = {
  version: 2, reviewed: true, decision: "revise", reason: "major_issue", final: true,
  critic_attempt: 1, score: 88, metrics: {}, conflict_coverage: { pairs_compared: 1 },
  coverage_status: "complete",
  issues: [{ id: "i1", code: "undisclosed_conflict", severity: "major", target: "conflict:abc",
             first_seen_version: 1, infrastructure: false },
           { id: "i2", code: "partial_claim", severity: "minor", target: "c2",
             first_seen_version: 2, infrastructure: false }],
  feedback: [{ code: "undisclosed_conflict", severity: "major", target: "conflict:abc",
               action: "disclose_in_limitations", sides: [
    { evidence_id: "e1", task_id: "t1", ref: "T1-E1", domain: "council.example", value: "1,240",
      unit: null, stat: [], stage: ["completion"], entity: "household", descriptor: [],
      subjects: ["varnholt"], period: ["y2025"], state: "stated", claim_ids: ["c1"], sections: [] },
    { evidence_id: "e2", task_id: "t1", ref: "T1-E2", domain: "audit.example", value: "980",
      unit: null, stat: [], stage: ["completion"], entity: "install", descriptor: [],
      subjects: ["varnholt"], period: ["y2025"], state: "stated", claim_ids: ["c2"], sections: [] }] }],
  verdicts: { c1: "supported", c2: "partially_supported" },
};

function reportApi(review: Review = CONFLICT_REVIEW) {
  return mockApi({
    "GET /reports/r1": () => ({ body: REPORT }),
    "GET /reports/r1/approval": () => ({ body: APPROVAL }),
    "GET /reports/r1/revisions": () => ({ body: [
      { version: 1, created_at: now(), critic_score: 70, decision: "revise", final: true,
        issue_counts: { major: 1 } },
      { version: 2, created_at: now(), critic_score: 88, decision: "revise", final: true,
        issue_counts: { major: 1, minor: 1 } }] }),
    "GET /reports/r1/revisions/2": () => ({ body: REVISION }),
    "GET /reports/r1/revisions/1": () => ({ body: { ...REVISION, version: 1, title: "Old title",
      sections: [{ heading: REVISION.sections[0]!.heading,
                   paragraphs: [[{ text: "First draft sentence.", refs: ["T1-E1"] }]] }] } }),
    "GET /reports/r1/revisions/2/citations": () => ({ body: CITATIONS }),
    "GET /reports/r1/revisions/1/citations": () => ({ body: CITATIONS.slice(0, 1) }),
    "GET /reports/r1/revisions/2/review": () => ({ body: review }),
    "GET /reports/r1/revisions/1/review": () => ({ body: { ...review, version: 1 } }),
    "GET /jobs/j1/tasks": () => ({ body: [{ id: "t1", question_key: "RQ-001",
      question: "How many households installed a heat pump?", iteration: 0, status: "completed",
      sources: [] }] }),
  });
}

describe("report workspace", () => {
  it("opens the exact cited source when an inline citation is clicked", async () => {
    signIn();
    reportApi();
    renderApp(<ReportPage />, { route: "/reports/r1", path: "/reports/:reportId" });
    const content = await screen.findByRole("article");
    // citation numbers follow first appearance: T1-E1 → 1, T1-E2 → 2
    await userEvent.click(within(content).getByRole("button",
                                                    { name: /citation 2: regional energy office audit/i }));
    const panel = screen.getByRole("tabpanel");
    expect(within(panel).getByText("980 completed installations.")).toBeInTheDocument();
    expect(within(panel).getByRole("link", { name: /audit\.example\/x/ }))
      .toHaveAttribute("href", "https://audit.example/x");
    expect(within(panel).getByText("How many households installed a heat pump?")).toBeInTheDocument();
  });

  it("shows the authoritative approval state, not a stored status", async () => {
    signIn();
    const api = reportApi();
    renderApp(<ReportPage />, { route: "/reports/r1", path: "/reports/:reportId" });
    expect(await screen.findByText("Approval invalid")).toBeInTheDocument();
    expect(screen.getByText(/synthesis this report depends on changed/i)).toBeInTheDocument();
    expect(api.calls.some((c) => c.url === "/reports/r1/approval")).toBe(true);
  });

  it("lets the user view an older revision", async () => {
    signIn();
    reportApi();
    renderApp(<ReportPage />, { route: "/reports/r1", path: "/reports/:reportId" });
    await screen.findByRole("article");
    await userEvent.click(screen.getByRole("tab", { name: /revisions/i }));
    await userEvent.click(screen.getByRole("button", { name: /revision 1/i }));
    expect(await screen.findByText("First draft sentence.")).toBeInTheDocument();
    expect(screen.getByText(/viewing revision 1/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /new revision|create revision/i }))
      .not.toBeInTheDocument();
  });

  it("never links an unknown citation ref", async () => {
    signIn();
    reportApi();
    renderApp(<ReportPage />, { route: "/reports/r1?v=1", path: "/reports/:reportId" });
    // revision 1's snapshot only has T1-E1; its sentence cites T1-E1 → resolvable
    await screen.findByText("First draft sentence.");
    expect(screen.queryByText(/\[\?/)).not.toBeInTheDocument();
  });

  it("provides an export dropdown with Markdown, Excel, PDF and Print options", async () => {
    signIn();
    reportApi();
    const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock");
    const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    try {
      renderApp(<ReportPage />, { route: "/reports/r1", path: "/reports/:reportId" });
      await screen.findByRole("article");

      await userEvent.click(screen.getByRole("button", { name: /^export$/i }));
      const menu = screen.getByRole("menu", { name: /export options/i });
      expect(within(menu).getByRole("menuitem", { name: /markdown/i })).toBeInTheDocument();
      expect(within(menu).getByRole("menuitem", { name: /excel/i })).toBeInTheDocument();
      expect(within(menu).getByRole("menuitem", { name: /pdf/i })).toBeInTheDocument();
      expect(within(menu).getByRole("menuitem", { name: /print/i })).toBeInTheDocument();

      await userEvent.click(within(menu).getByRole("menuitem", { name: /excel/i }));
      expect(createUrl).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);

      await userEvent.click(screen.getByRole("button", { name: /^export$/i }));
      await userEvent.click(screen.getByRole("menuitem", { name: /pdf/i }));
      await userEvent.click(screen.getByRole("button", { name: /^export$/i }));
      await userEvent.click(screen.getByRole("menuitem", { name: /print/i }));
      const iframes = document.querySelectorAll<HTMLIFrameElement>('iframe[aria-hidden="true"]');
      expect(iframes.length).toBeGreaterThanOrEqual(2);
      const html = iframes[0]?.contentDocument?.documentElement.innerHTML ?? "";
      expect(html).toContain("Table of Contents");
      expect(html).toContain("Research Methodology");
      expect(html).toContain("Comparative Evidence Matrix");
      expect(html).toContain("References");
      iframes.forEach((el) => el.remove());
    } finally {
      createUrl.mockRestore();
      revokeUrl.mockRestore();
      clickSpy.mockRestore();
    }
  });
});

describe("critic conflicts", () => {
  it("shows both figures, their sources, disclosure status and severity", async () => {
    const opened: string[] = [];
    renderApp(<CriticPanel review={CONFLICT_REVIEW} claims={REVISION.claims} citations={CITATIONS}
                           onCite={(r) => opened.push(r)} />);
    const card = screen.getByRole("article", { name: /undisclosed conflict/i });
    expect(within(card).getByText("1,240")).toBeInTheDocument();
    expect(within(card).getByText("980")).toBeInTheDocument();
    expect(within(card).getByText("major")).toBeInTheDocument();
    expect(within(card).getByText(/does not disclose that the sources disagree/i)).toBeInTheDocument();
    expect(within(card).getAllByText(/2025/)).toHaveLength(2);
    await userEvent.click(within(card).getByRole("button", { name: "Regional Energy Office audit" }));
    expect(opened).toEqual(["T1-E2"]);
    expect(screen.getByText("Revise")).toBeInTheDocument();
    expect(screen.getByText("Partial claim")).toBeInTheDocument();
  });

  it("states a disclosed conflict as minor and shows a partial conflict check", () => {
    const review: Review = { ...CONFLICT_REVIEW, coverage_status: "partial", feedback: [],
      issues: [{ id: "i3", code: "acknowledged_conflict", severity: "minor", target: "conflict:x",
                 first_seen_version: 2, infrastructure: false }] };
    renderApp(<CriticPanel review={review} claims={[]} citations={CITATIONS} onCite={() => undefined} />);
    const card = screen.getByRole("article", { name: /disclosed conflict/i });
    expect(within(card).getByText("minor")).toBeInTheDocument();
    expect(within(card).getByText(/disclosed in the limitations/i)).toBeInTheDocument();
    expect(screen.getByText(/not proof that the sources agree/i)).toBeInTheDocument();
  });

  it("handles a revision that was not reviewed", () => {
    renderApp(<CriticPanel review={{ ...CONFLICT_REVIEW, reviewed: false }} claims={[]}
                           citations={[]} onCite={() => undefined} />);
    expect(screen.getByText("Not reviewed yet")).toBeInTheDocument();
  });
});
