import { ArrowRight, FlaskConical, Plus } from "lucide-react";
import { Link } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { EmptyState, ErrorState, Skeleton } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { JobsTable } from "@/features/dashboard/JobsTable";
import { useJobs } from "@/hooks/queries";
import { useApprovalsByJob } from "@/hooks/useApprovalsByJob";

export default function DashboardPage() {
  usePageCrumbs([{ label: "Dashboard" }]);
  const jobs = useJobs({ limit: 50 });
  const approvals = useApprovalsByJob();

  const items = jobs.data?.items ?? [];
  const totalCount = jobs.data?.total ?? 0;
  const completedCount = items.filter((j) => j.status === "completed").length;
  const inProgressCount = items.filter(
    (j) => j.status === "queued" || j.status === "planning" || j.status === "running",
  ).length;
  const awaitingCount = items.filter((j) => j.status === "awaiting_approval").length;
  const pending = items.filter((j) => j.status === "awaiting_approval");
  const recent = items.slice(0, 10);

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-5 py-8 md:px-10 md:py-10">
      {/* Editorial hero block inspired by warm parchment research notebooks */}
      <section className="grid gap-6 rounded-[28px] border border-line bg-surface p-7 shadow-panel md:grid-cols-[1.35fr_0.9fr] md:p-10">
        <div className="flex flex-col justify-center">
          <p className="label">Your Research Workspace</p>
          <h1 className="mt-4 font-serif text-[clamp(2.25rem,4.5vw,3.75rem)] font-medium leading-[1.03] tracking-[-0.03em] text-ink">
            Research grounded in real sources, not guesswork.
          </h1>
          <p className="mt-5 max-w-md text-[15px] leading-[1.65] text-muted">
            Propose a topic, approve the research plan, and read a cited report verified against
            its original passages.
          </p>
          <div className="mt-7 flex flex-wrap items-center gap-3">
            <Link to="/research/new" className={buttonClass("primary", "md")}>
              <Plus className="size-4" />
              New research
            </Link>
            <Link to="/reports" className={buttonClass("secondary", "md")}>
              Browse reports
            </Link>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-[22px] border border-line/80 bg-overlay p-6 shadow-[0_12px_32px_-20px_rgba(24,22,19,0.16)] md:p-7">
          <div>
            <p className="label">Workflow</p>
            <ol className="mt-4 divide-y divide-line/70">
              {[
                { step: "01", title: "Plan", note: "Focused research questions" },
                { step: "02", title: "Approve", note: "Review scope before searching" },
                { step: "03", title: "Gather", note: "Fetch & hash-verify passages" },
                { step: "04", title: "Synthesize", note: "Structured, cited chapters" },
                { step: "05", title: "Verify", note: "Claim-by-claim critic review" },
              ].map((item) => (
                <li key={item.step} className="flex items-baseline justify-between gap-3 py-2.5">
                  <span className="flex items-baseline gap-2.5">
                    <span className="font-mono text-[11px] text-faint">{item.step}</span>
                    <span className="font-serif text-[16px] font-medium text-ink">{item.title}</span>
                  </span>
                  <span className="text-right text-[12px] text-muted">{item.note}</span>
                </li>
              ))}
            </ol>
          </div>
          <p className="mt-4 border-t border-line/70 pt-3 font-mono text-[11.5px] text-muted">
            plan → approve → gather → synthesize → verify
          </p>
        </div>
      </section>

      {/* Live workspace counts in calm floating ivory cards */}
      <section aria-label="Research overview" className="grid grid-cols-2 gap-4 md:grid-cols-4">
        {[
          { label: "Total", value: totalCount },
          { label: "Completed", value: completedCount },
          { label: "In progress", value: inProgressCount },
          { label: "Needs review", value: awaitingCount },
        ].map((metric) => (
          <div
            key={metric.label}
            className="rounded-[20px] border border-line bg-surface px-6 py-5 shadow-panel"
          >
            <p className="label">{metric.label}</p>
            <p className="mt-3 font-serif text-[34px] font-medium leading-none tabular-nums tracking-[-0.02em] text-ink">
              {jobs.isLoading ? "—" : metric.value}
            </p>
          </div>
        ))}
      </section>

      {pending.length > 0 && (
        <div className="flex flex-col gap-3 rounded-[20px] border border-warn/30 bg-warn-soft px-6 py-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[14px] text-ink">
            <span className="font-medium text-warn">
              {pending.length} plan{pending.length > 1 ? "s" : ""} awaiting your approval.
            </span>{" "}
            <span className="text-ink-soft">Research continues only after you decide.</span>
          </p>
          <Link
            to={`/research/${pending[0]!.id}`}
            className="inline-flex shrink-0 items-center gap-1.5 text-[13.5px] font-medium text-ink hover:underline"
          >
            Review plan
            <ArrowRight className="size-3.5" />
          </Link>
        </div>
      )}

      {/* Central research list on a crisp ivory surface */}
      <section
        aria-labelledby="recent-heading"
        className="rounded-[24px] border border-line bg-surface p-6 shadow-panel md:p-7"
      >
        <div className="mb-4 flex items-baseline justify-between border-b border-line pb-3.5">
          <h2 id="recent-heading" className="font-serif text-[22px] font-medium tracking-[-0.02em] text-ink">
            Recent research
          </h2>
          {totalCount > recent.length && (
            <Link to="/research" className="text-[13px] font-medium text-muted hover:text-ink">
              View all {totalCount}
            </Link>
          )}
        </div>

        {jobs.isLoading && (
          <div className="space-y-3 py-2">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-12 w-full rounded-xl" />
            ))}
          </div>
        )}
        {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
        {jobs.data && items.length === 0 && (
          <EmptyState
            icon={<FlaskConical className="size-5" />}
            title="No research yet"
            action={
              <Link to="/research/new" className={buttonClass("primary", "sm")}>
                <Plus className="size-3.5" />
                Start research
              </Link>
            }
          >
            Start a topic to draft research questions, gather sources, and generate a verified report.
          </EmptyState>
        )}
        {jobs.data && items.length > 0 && <JobsTable jobs={recent} approvals={approvals} />}
      </section>
    </div>
  );
}
