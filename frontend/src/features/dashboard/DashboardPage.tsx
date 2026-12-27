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
  const recent = items.slice(0, 12);

  return (
    <div className="mx-auto max-w-6xl space-y-10 px-5 py-9 md:px-10">
      <header className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
        <div className="max-w-xl">
          <p className="label">Workspace</p>
          <h1 className="mt-2 font-serif text-[28px] font-medium leading-tight tracking-[-0.02em] text-ink md:text-[32px]">
            Your Research Workspace
          </h1>
          <p className="mt-2 text-[15px] leading-relaxed text-muted">
            Manage your investigations, review evidence and continue where you left off.
          </p>
        </div>
        <Link to="/research/new" className={buttonClass("primary", "md")}>
          <Plus className="size-4" />
          New research
        </Link>
      </header>

      {/* Compact overview backed strictly by live API counts */}
      <section aria-label="Research overview" className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line md:grid-cols-4">
        {[
          { label: "Total projects", value: totalCount },
          { label: "Completed", value: completedCount },
          { label: "In progress", value: inProgressCount },
          { label: "Awaiting approval", value: awaitingCount },
        ].map((metric) => (
          <div key={metric.label} className="bg-surface px-5 py-4">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted">
              {metric.label}
            </p>
            <p className="mt-1.5 font-serif text-2xl font-medium tabular-nums text-ink">
              {jobs.isLoading ? "—" : metric.value}
            </p>
          </div>
        ))}
      </section>

      {pending.length > 0 && (
        <div className="flex flex-col gap-2 border-l-2 border-warn bg-warn-soft/70 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[14px] text-ink">
            <span className="font-medium text-warn">
              {pending.length} plan{pending.length > 1 ? "s" : ""} awaiting your approval.
            </span>{" "}
            <span className="text-ink-soft">Research continues only after you decide.</span>
          </p>
          <Link
            to={`/research/${pending[0]!.id}`}
            className="inline-flex shrink-0 items-center gap-1.5 text-[13px] font-medium text-warn hover:underline"
          >
            Review {pending.length > 1 ? "latest" : "plan"}
            <ArrowRight className="size-3.5" />
          </Link>
        </div>
      )}

      <section aria-labelledby="recent-heading" className="space-y-4">
        <div className="flex items-baseline justify-between border-b border-line pb-3">
          <h2 id="recent-heading" className="font-serif text-lg font-medium text-ink">
            Recent research
          </h2>
          {totalCount > recent.length && (
            <Link to="/research" className="text-[13px] text-accent transition-colors hover:text-accent-strong">
              View all {totalCount}
            </Link>
          )}
        </div>

        {jobs.isLoading && (
          <div className="space-y-3 py-2">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-12 w-full" />
            ))}
          </div>
        )}
        {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
        {jobs.data && items.length === 0 && (
          <div className="rounded-lg border border-line bg-surface">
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
          </div>
        )}
        {jobs.data && items.length > 0 && (
          <JobsTable jobs={recent} approvals={approvals} />
        )}
      </section>
    </div>
  );
}
