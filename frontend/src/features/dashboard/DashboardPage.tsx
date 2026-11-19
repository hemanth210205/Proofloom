import { ArrowRight, FlaskConical, Plus } from "lucide-react";
import { Link } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { JobsTable } from "@/features/dashboard/JobsTable";
import { useJobs, useMe } from "@/hooks/queries";
import { useApprovalsByJob } from "@/hooks/useApprovalsByJob";

export default function DashboardPage() {
  usePageCrumbs([{ label: "Dashboard" }]);
  const me = useMe(true);
  const jobs = useJobs({ limit: 10 });
  const approvals = useApprovalsByJob();
  const pending = jobs.data?.items.filter((j) => j.status === "awaiting_approval") ?? [];
  const name = me.data?.display_name?.split(" ")[0];

  return (
    <div className="mx-auto max-w-6xl space-y-6 px-4 py-8 md:px-8">
      <header className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="label">Workspace</p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-ink">
            {name ? `Welcome back, ${name}` : "Your research"}
          </h1>
          <p className="mt-1 text-sm text-muted">
            Start a question, approve its plan, then read a cited, critic-reviewed report.
          </p>
        </div>
        <Link to="/research/new" className={buttonClass("primary")}>
          <Plus className="size-4" />New research
        </Link>
      </header>

      {pending.length > 0 && (
        <div className="flex flex-col gap-2 rounded-lg border border-warn/30 bg-warn-soft px-4 py-3
                        sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-ink">
            <span className="font-medium text-warn">
              {pending.length} plan{pending.length > 1 ? "s" : ""} awaiting your approval.
            </span>{" "}
            Research continues only after you decide.
          </p>
          <Link to={`/research/${pending[0]!.id}`}
                className="inline-flex items-center gap-1 text-sm text-warn hover:underline">
            Review {pending.length > 1 ? "the latest" : "plan"} <ArrowRight className="size-3.5" />
          </Link>
        </div>
      )}

      <Panel title="Recent research" bodyClassName="p-0"
             actions={jobs.data && jobs.data.total > 10 && (
               <Link to="/research" className="text-xs text-accent-strong hover:underline">
                 View all {jobs.data.total}
               </Link>)}>
        {jobs.isLoading && <div className="space-y-3 p-4">
          {[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-10 w-full" />)}</div>}
        {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
        {jobs.data && jobs.data.items.length === 0 && (
          <EmptyState icon={<FlaskConical className="size-5" />} title="No research yet"
                      action={<Link to="/research/new" className={buttonClass("primary", "sm")}>
                        <Plus className="size-3.5" />Start your first research</Link>}>
            A job turns a topic into research questions, gathers sources, and writes a report
            that a critic checks claim by claim.
          </EmptyState>
        )}
        {jobs.data && jobs.data.items.length > 0 && (
          <JobsTable jobs={jobs.data.items} approvals={approvals} />
        )}
      </Panel>
    </div>
  );
}
