import { ChevronLeft, ChevronRight, History } from "lucide-react";
import { useSearchParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { useApprovalsByJob } from "@/hooks/useApprovalsByJob";
import { JobsTable } from "@/features/dashboard/JobsTable";
import { useJobs } from "@/hooks/queries";
import { cx } from "@/lib/cx";
import { JOB_STATUS } from "@/lib/status";
import type { JobStatus } from "@/types/api";

const PAGE = 20;
const FILTERS: Array<JobStatus | "all"> = ["all", "awaiting_approval", "planning", "running",
                                           "completed", "failed", "interrupted", "cancelled",
                                           "queued"];

export default function HistoryPage() {
  usePageCrumbs([{ label: "Research history" }]);
  const [params, setParams] = useSearchParams();
  const status = (params.get("status") as JobStatus | null) ?? undefined;
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  const jobs = useJobs({ limit: PAGE, offset: page * PAGE, status });
  const approvals = useApprovalsByJob();
  const total = jobs.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE));

  function go(next: { status?: JobStatus | "all"; page?: number }) {
    const p = new URLSearchParams(params);
    if (next.status !== undefined) {
      if (next.status === "all") p.delete("status");
      else p.set("status", next.status);
      p.delete("page");
    }
    if (next.page !== undefined) p.set("page", String(next.page));
    setParams(p);
  }

  return (
    <div className="mx-auto max-w-6xl space-y-5 px-4 py-8 md:px-8">
      <header>
        <h1 className="text-xl font-semibold tracking-tight text-ink">Research history</h1>
        <p className="mt-1 text-sm text-muted">Every research job of your account.</p>
      </header>
      <div role="tablist" aria-label="Filter by status" className="flex flex-wrap gap-1.5">
        {FILTERS.map((f) => {
          const active = (status ?? "all") === f;
          return (
            <button key={f} type="button" role="tab" aria-selected={active}
                    onClick={() => go({ status: f })}
                    className={cx("rounded-md border px-2.5 py-1 text-xs transition-colors",
                                  active ? "border-accent/50 bg-accent-soft text-accent-strong"
                                         : "border-line text-ink-soft hover:border-line-strong")}>
              {f === "all" ? "All" : JOB_STATUS[f].label}
            </button>
          );
        })}
      </div>
      <Panel bodyClassName="p-0">
        {jobs.isLoading && <div className="space-y-3 p-4">
          {[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-10 w-full" />)}</div>}
        {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
        {jobs.data && jobs.data.items.length === 0 && (
          <EmptyState icon={<History className="size-5" />} title="Nothing here">
            {status ? "No job has this status." : "You have not started any research yet."}
          </EmptyState>
        )}
        {jobs.data && jobs.data.items.length > 0 && (
          <JobsTable jobs={jobs.data.items} approvals={approvals} />
        )}
      </Panel>
      {total > PAGE && (
        <nav aria-label="Pagination" className="flex items-center justify-between text-sm text-muted">
          <span>Page {page + 1} of {pages} · {total} jobs</span>
          <div className="flex gap-2">
            <Button size="sm" disabled={page === 0} onClick={() => go({ page: page - 1 })}
                    icon={<ChevronLeft className="size-3.5" />}>Previous</Button>
            <Button size="sm" disabled={page + 1 >= pages} onClick={() => go({ page: page + 1 })}>
              Next<ChevronRight className="size-3.5" />
            </Button>
          </div>
        </nav>
      )}
    </div>
  );
}
