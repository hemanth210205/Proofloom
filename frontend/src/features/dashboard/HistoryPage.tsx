import { ChevronLeft, ChevronRight, History } from "lucide-react";
import { useSearchParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, EmptyState, ErrorState, Skeleton } from "@/components/ui/primitives";
import { JobsTable } from "@/features/dashboard/JobsTable";
import { useJobs } from "@/hooks/queries";
import { useApprovalsByJob } from "@/hooks/useApprovalsByJob";
import { cx } from "@/lib/cx";
import { JOB_STATUS } from "@/lib/status";
import type { JobStatus } from "@/types/api";

const PAGE = 20;
const FILTERS: Array<JobStatus | "all"> = [
  "all",
  "awaiting_approval",
  "planning",
  "running",
  "completed",
  "failed",
  "interrupted",
  "cancelled",
  "queued",
];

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
    <div className="mx-auto max-w-6xl space-y-8 px-5 py-9 md:px-10">
      <header className="border-b border-line pb-6">
        <p className="label">Archive</p>
        <h1 className="mt-2 font-serif text-[28px] font-medium tracking-[-0.02em] text-ink md:text-[32px]">
          Research history
        </h1>
        <p className="mt-1.5 text-[15px] text-muted">
          Every research job associated with your account.
        </p>
      </header>

      <div role="tablist" aria-label="Filter by status" className="flex flex-wrap gap-1.5">
        {FILTERS.map((f) => {
          const active = (status ?? "all") === f;
          return (
            <button
              key={f}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => go({ status: f })}
              className={cx(
                "rounded-md border px-3 py-1.5 text-[13px] transition-colors",
                active
                  ? "border-accent/50 bg-accent-soft font-medium text-ink"
                  : "border-line text-muted hover:border-line-strong hover:text-ink-soft",
              )}
            >
              {f === "all" ? "All" : JOB_STATUS[f].label}
            </button>
          );
        })}
      </div>

      {jobs.isLoading && (
        <div className="space-y-3">
          {[0, 1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-12 w-full" />
          ))}
        </div>
      )}
      {jobs.isError && <ErrorState error={jobs.error} onRetry={() => void jobs.refetch()} />}
      {jobs.data && jobs.data.items.length === 0 && (
        <div className="rounded-lg border border-line bg-surface">
          <EmptyState icon={<History className="size-5" />} title="Nothing here">
            {status ? "No job has this status." : "You have not started any research yet."}
          </EmptyState>
        </div>
      )}
      {jobs.data && jobs.data.items.length > 0 && (
        <JobsTable jobs={jobs.data.items} approvals={approvals} />
      )}

      {total > PAGE && (
        <nav aria-label="Pagination" className="flex items-center justify-between text-[13px] text-muted">
          <span>
            Page {page + 1} of {pages} · {total} jobs
          </span>
          <div className="flex gap-2">
            <Button
              size="sm"
              disabled={page === 0}
              onClick={() => go({ page: page - 1 })}
              icon={<ChevronLeft className="size-3.5" />}
            >
              Previous
            </Button>
            <Button size="sm" disabled={page + 1 >= pages} onClick={() => go({ page: page + 1 })}>
              Next
              <ChevronRight className="size-3.5" />
            </Button>
          </div>
        </nav>
      )}
    </div>
  );
}
