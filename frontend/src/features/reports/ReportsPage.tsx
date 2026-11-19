import { ChevronLeft, ChevronRight, FileText } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { ApprovalBadge } from "@/components/ui/status";
import { useReports } from "@/hooks/queries";
import { relativeTime } from "@/lib/format";

const PAGE = 20;

export default function ReportsPage() {
  usePageCrumbs([{ label: "Reports" }]);
  const [params, setParams] = useSearchParams();
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  const reports = useReports({ limit: PAGE, offset: page * PAGE });
  const total = reports.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE));
  return (
    <div className="mx-auto max-w-5xl space-y-5 px-4 py-8 md:px-8">
      <header>
        <h1 className="text-xl font-semibold tracking-tight text-ink">Reports</h1>
        <p className="mt-1 text-sm text-muted">Approval shown here is re-validated against each
          report's current inputs.</p>
      </header>
      <Panel bodyClassName="p-0">
        {reports.isLoading && <div className="space-y-3 p-4">
          {[0, 1, 2].map((i) => <Skeleton key={i} className="h-14 w-full" />)}</div>}
        {reports.isError && <ErrorState error={reports.error} onRetry={() => void reports.refetch()} />}
        {reports.data?.items.length === 0 && (
          <EmptyState icon={<FileText className="size-5" />} title="No reports yet">
            A report appears after a research job's plan is approved and the Writer finishes.
          </EmptyState>
        )}
        <ul>
          {reports.data?.items.map((r) => (
            <li key={r.id} className="border-b border-line/60 last:border-0">
              <Link to={`/reports/${r.id}`} className="flex flex-col gap-2 px-4 py-3.5 hover:bg-raised/40
                                                     sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-ink">{r.title}</p>
                  <p className="truncate text-xs text-muted">{r.topic} · revision {r.current_version}
                    {" "}· updated {relativeTime(r.updated_at)}</p>
                </div>
                <ApprovalBadge state={r.approval} />
              </Link>
            </li>
          ))}
        </ul>
      </Panel>
      {total > PAGE && (
        <nav aria-label="Pagination" className="flex items-center justify-between text-sm text-muted">
          <span>Page {page + 1} of {pages}</span>
          <div className="flex gap-2">
            <Button size="sm" disabled={page === 0} icon={<ChevronLeft className="size-3.5" />}
                    onClick={() => setParams({ page: String(page - 1) })}>Previous</Button>
            <Button size="sm" disabled={page + 1 >= pages}
                    onClick={() => setParams({ page: String(page + 1) })}>
              Next<ChevronRight className="size-3.5" /></Button>
          </div>
        </nav>
      )}
    </div>
  );
}
