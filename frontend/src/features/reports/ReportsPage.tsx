import { ArrowUpRight, ChevronLeft, ChevronRight, FileText } from "lucide-react";
import { Link, useSearchParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, EmptyState, ErrorState, Skeleton } from "@/components/ui/primitives";
import { ApprovalBadge } from "@/components/ui/status";
import { useReports } from "@/hooks/queries";
import { formatDate, shortTopicTitle } from "@/lib/format";

const PAGE = 20;

export default function ReportsPage() {
  usePageCrumbs([{ label: "Reports" }]);
  const [params, setParams] = useSearchParams();
  const page = Math.max(0, Number(params.get("page") ?? 0) || 0);
  const reports = useReports({ limit: PAGE, offset: page * PAGE });
  const total = reports.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE));

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-5 py-9 md:px-10">
      <header className="border-b border-line pb-6">
        <p className="label">Publications</p>
        <h1 className="mt-2 font-serif text-[28px] font-medium tracking-[-0.02em] text-ink md:text-[32px]">
          Reports
        </h1>
        <p className="mt-1.5 max-w-xl text-[15px] text-muted">
          Generated research publications. Approval is re-validated against each report&apos;s current inputs.
        </p>
      </header>

      {reports.isLoading && (
        <div className="space-y-3">
          {[0, 1, 2].map((i) => (
            <Skeleton key={i} className="h-16 w-full" />
          ))}
        </div>
      )}
      {reports.isError && <ErrorState error={reports.error} onRetry={() => void reports.refetch()} />}
      {reports.data?.items.length === 0 && (
        <div className="rounded-lg border border-line bg-surface">
          <EmptyState icon={<FileText className="size-5" />} title="No reports yet">
            A report appears after a research job&apos;s plan is approved and the Writer finishes.
          </EmptyState>
        </div>
      )}

      {reports.data && reports.data.items.length > 0 && (
        <ul className="divide-y divide-line/70 border-b border-line">
          {reports.data.items.map((r) => (
            <li key={r.id}>
              <Link
                to={`/reports/${r.id}`}
                className="group flex flex-col gap-3 py-5 transition-colors hover:bg-surface sm:flex-row sm:items-center sm:justify-between sm:px-3"
              >
                <div className="min-w-0 max-w-2xl">
                  <p className="font-serif text-[18px] font-medium leading-snug text-ink transition-colors group-hover:text-accent-strong">
                    {r.title}
                  </p>
                  <p className="mt-1 truncate text-[13px] text-muted" title={r.topic}>
                    {shortTopicTitle(r.topic, 60)}
                  </p>
                  <p className="mt-1.5 font-mono text-[11px] uppercase tracking-[0.08em] text-faint">
                    Rev. {r.current_version} · Created {formatDate(r.created_at)}
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-5">
                  <ApprovalBadge state={r.approval} />
                  <ArrowUpRight className="size-4 text-faint transition-colors group-hover:text-accent" />
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}

      {total > PAGE && (
        <nav aria-label="Pagination" className="flex items-center justify-between text-[13px] text-muted">
          <span>
            Page {page + 1} of {pages}
          </span>
          <div className="flex gap-2">
            <Button
              size="sm"
              disabled={page === 0}
              icon={<ChevronLeft className="size-3.5" />}
              onClick={() => setParams({ page: String(page - 1) })}
            >
              Previous
            </Button>
            <Button
              size="sm"
              disabled={page + 1 >= pages}
              onClick={() => setParams({ page: String(page + 1) })}
            >
              Next
              <ChevronRight className="size-3.5" />
            </Button>
          </div>
        </nav>
      )}
    </div>
  );
}
