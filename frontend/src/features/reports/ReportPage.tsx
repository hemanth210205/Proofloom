import { ChevronDown, Download, FileSpreadsheet, FileText, History, Library, ListTree, Printer, Scale } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Badge, EmptyState, ErrorState, Skeleton } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { ApprovalBadge } from "@/components/ui/status";
import { CriticPanel } from "@/features/critic/CriticPanel";
import { ReportContent } from "@/features/reports/ReportContent";
import { exportExcel, exportMarkdown, printReport } from "@/lib/exportReport";
import { citationOrder, outline } from "@/lib/report";
import { SourcesPanel } from "@/features/reports/SourcesPanel";
import {
  useApproval,
  useCitations,
  useReport,
  useReview,
  useRevision,
  useRevisions,
  useTasks,
} from "@/hooks/queries";
import { ApiError } from "@/lib/api/client";
import { cx } from "@/lib/cx";
import { formatDate, humanize, relativeTime } from "@/lib/format";
import type { RevisionSummary } from "@/types/api";

type Tab = "sources" | "review" | "revisions";

function RevisionList({ revisions, current, selected, onSelect }: {
  revisions: RevisionSummary[] | undefined; current: number; selected: number;
  onSelect: (v: number) => void;
}) {
  if (!revisions) return <Skeleton className="h-20 w-full" />;
  return (
    <div className="space-y-3">
      <ul className="space-y-1">
        {[...revisions].reverse().map((r) => (
          <li key={r.version}>
            <button type="button" onClick={() => onSelect(r.version)}
                    aria-current={r.version === selected}
                    className={cx("w-full rounded-md border px-3 py-2 text-left",
                                  r.version === selected ? "border-accent/50 bg-accent-soft"
                                                         : "border-line hover:bg-raised")}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-medium text-ink">Revision {r.version}
                  {r.version === current && <span className="ml-2 text-xs text-muted">current</span>}</span>
                {r.critic_score !== null && <span className="font-mono text-xs text-ink-soft">
                  {r.critic_score}/100</span>}
              </div>
              <p className="mt-0.5 text-xs text-muted">
                {formatDate(r.created_at)}{r.decision ? ` · ${humanize(r.decision)}` : " · not reviewed"}
              </p>
              {Object.keys(r.issue_counts).length > 0 && (
                <p className="mt-1 flex gap-2 text-2xs text-muted">
                  {Object.entries(r.issue_counts).map(([k, n]) => <span key={k}>{n} {k}</span>)}
                </p>
              )}
            </button>
          </li>
        ))}
      </ul>
      <p className="text-xs text-faint">Revisions are immutable. A new revision is created only by
        a new Writer run; there is no revision action here.</p>
    </div>
  );
}

function ExportMenu({ version, revision, citations, topic }: {
  version: number; revision: NonNullable<ReturnType<typeof useRevision>["data"]>;
  citations: NonNullable<ReturnType<typeof useCitations>["data"]>; topic: string;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onDown(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setOpen(false);
    }
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  function runAndClose(action: () => void) {
    setOpen(false);
    action();
  }

  return (
    <div ref={ref} className="relative print:hidden">
      <button type="button" className={buttonClass("secondary", "sm")}
              aria-haspopup="menu" aria-expanded={open}
              onClick={() => setOpen((v) => !v)}>
        <Download className="size-3.5" />Export<ChevronDown className={cx("size-3.5 transition-transform",
                                                                          open && "rotate-180")} />
      </button>
      {open && (
        <div role="menu" aria-label="Export options"
             className="absolute right-0 z-20 mt-1.5 w-48 rounded-md border border-line bg-overlay p-1 shadow-pop">
          {revision.markdown && (
            <button type="button" role="menuitem"
                    onClick={() => runAndClose(() => exportMarkdown(version, revision.markdown!))}
                    className="flex w-full items-center gap-2 rounded-sm px-2.5 py-1.5 text-left text-xs text-ink-soft hover:bg-raised hover:text-ink">
              <FileText className="size-3.5 text-muted" />Markdown (.md)
            </button>
          )}
          <button type="button" role="menuitem"
                  onClick={() => runAndClose(() => exportExcel(revision, citations, topic))}
                  className="flex w-full items-center gap-2 rounded-sm px-2.5 py-1.5 text-left text-xs text-ink-soft hover:bg-raised hover:text-ink">
            <FileSpreadsheet className="size-3.5 text-muted" />Excel (.csv)
          </button>
          <button type="button" role="menuitem"
                  onClick={() => runAndClose(() => printReport(revision, citations, topic))}
                  className="flex w-full items-center gap-2 rounded-sm px-2.5 py-1.5 text-left text-xs text-ink-soft hover:bg-raised hover:text-ink">
            <Download className="size-3.5 text-muted" />PDF (.pdf)
          </button>
          <button type="button" role="menuitem"
                  onClick={() => runAndClose(() => printReport(revision, citations, topic))}
                  className="flex w-full items-center gap-2 rounded-sm px-2.5 py-1.5 text-left text-xs text-ink-soft hover:bg-raised hover:text-ink">
            <Printer className="size-3.5 text-muted" />Print
          </button>
        </div>
      )}
    </div>
  );
}

export default function ReportPage() {
  const { reportId = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const report = useReport(reportId);
  const approval = useApproval(reportId);
  const revisions = useRevisions(reportId);
  const current = report.data?.current_version ?? null;
  const requested = Number(params.get("v"));
  const version = Number.isInteger(requested) && requested >= 1 ? requested : current;
  const revision = useRevision(reportId, version);
  const citations = useCitations(reportId, version);
  const review = useReview(reportId, version);
  const tasks = useTasks(report.data?.job_id ?? "", !!report.data);
  const [tab, setTab] = useState<Tab>("sources");
  const [active, setActive] = useState<string | null>(null);
  usePageCrumbs([{ label: "Reports", to: "/reports" },
                 { label: report.data?.title ?? "Report" }]);
  useEffect(() => setActive(null), [version]);

  const order = useMemo(() => (revision.data ? citationOrder(revision.data) : new Map()),
                        [revision.data]);

  if (report.isLoading) {
    return <div className="mx-auto max-w-6xl space-y-4 px-4 py-8"><Skeleton className="h-8 w-1/2" />
      <Skeleton className="h-96 w-full" /></div>;
  }
  if (report.isError || !report.data) {
    return <ErrorState error={report.error} onRetry={() => void report.refetch()}
                       title={report.error instanceof ApiError && report.error.status === 404
                         ? "Report not found" : undefined} />;
  }
  const r = report.data;
  const viewingOld = version !== null && version !== r.current_version;

  function openCitation(ref: string) {
    setActive(ref);
    setTab("sources");
  }
  function selectVersion(v: number) {
    const p = new URLSearchParams(params);
    if (v === r.current_version) p.delete("v");
    else p.set("v", String(v));
    setParams(p);
  }

  const tabs: Array<{ id: Tab; label: string; icon: typeof Library; count?: number }> = [
    { id: "sources", label: "Sources", icon: Library, count: citations.data?.length },
    { id: "review", label: "Critic", icon: Scale,
      count: review.data?.reviewed ? review.data.issues.length : undefined },
    { id: "revisions", label: "Revisions", icon: History, count: revisions.data?.length },
  ];

  return (
    <div className="flex min-h-full flex-col">
      <header className="border-b border-line px-4 py-5 md:px-8">
        <div className="mx-auto flex max-w-[1400px] flex-col gap-4 lg:flex-row lg:items-start
                        lg:justify-between">
          <div className="min-w-0">
            <p className="label">Report · <Link to={`/research/${r.job_id}`}
                                              className="normal-case tracking-normal text-accent-strong
                                                         hover:underline">{r.topic}</Link></p>
            <h1 className="mt-1 text-xl font-semibold tracking-tight text-ink md:text-2xl">{r.title}</h1>
            <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted">
              <span>Revision {version} of {r.current_version}</span>
              <span>Updated {relativeTime(r.updated_at)}</span>
              {revision.data?.critic_score !== null && revision.data?.critic_score !== undefined && (
                <span>Critic score <span className="font-mono text-ink-soft">
                  {revision.data.critic_score}/100</span></span>
              )}
            </div>
          </div>
          <div className="flex shrink-0 flex-col items-start gap-3 lg:items-end">
            {/* authoritative: GET /reports/{id}/approval (approval_state), never a stored status */}
            {approval.data ? <ApprovalBadge state={approval.data} withDetail />
                           : <Skeleton className="h-5 w-32" />}
            {revision.data && version !== null && (
              <ExportMenu version={version} revision={revision.data}
                          citations={citations.data ?? []} topic={r.topic} />
            )}
          </div>
        </div>
        {viewingOld && (
          <div className="mx-auto mt-4 flex max-w-[1400px] items-center justify-between gap-3 rounded-md
                          border border-info/30 bg-info-soft px-3 py-2 text-sm text-info">
            <span>You are viewing revision {version}, not the current revision.</span>
            <button type="button" onClick={() => selectVersion(r.current_version)}
                    className="text-xs underline">Show current</button>
          </div>
        )}
      </header>

      <div className="mx-auto grid w-full max-w-[1400px] flex-1 gap-0 lg:grid-cols-[220px_minmax(0,1fr)_380px] print:block">
        <nav aria-label="Report sections" className="hidden border-r border-line px-4 py-6 lg:block print:hidden">
          <p className="label mb-2 flex items-center gap-1.5"><ListTree className="size-3.5" />Contents</p>
          {revision.data && (
            <ul className="sticky top-4 space-y-0.5">
              {outline(revision.data).map((o) => (
                <li key={o.id}>
                  <a href={`#${o.id}`} className="block rounded-sm px-2 py-1 text-sm text-ink-soft
                                                  hover:bg-raised hover:text-ink line-clamp-2">
                    {o.label}</a>
                </li>
              ))}
            </ul>
          )}
        </nav>
        <main className="min-w-0 px-4 py-8 md:px-10">
          {revision.isLoading && <div className="mx-auto max-w-[72ch] space-y-3">
            {[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-4 w-full" />)}</div>}
          {revision.isError && <ErrorState error={revision.error} onRetry={() => void revision.refetch()} />}
          {revision.data && (
            <ReportContent revision={revision.data} citations={citations.data ?? []}
                           active={active} onCite={openCitation} />
          )}
        </main>
        <aside className="border-t border-line lg:border-l lg:border-t-0 print:hidden">
          <div className="sticky top-0 flex max-h-screen flex-col">
            <div role="tablist" aria-label="Report panels" className="flex border-b border-line px-2">
              {tabs.map(({ id, label, icon: Icon, count }) => (
                <button key={id} type="button" role="tab" aria-selected={tab === id}
                        aria-controls={`panel-${id}`} onClick={() => setTab(id)}
                        className={cx("flex items-center gap-1.5 border-b-2 px-3 py-3 text-sm",
                                      tab === id ? "border-accent text-ink"
                                                 : "border-transparent text-muted hover:text-ink")}>
                  <Icon className="size-4" />{label}
                  {count !== undefined && <Badge className="ml-0.5">{count}</Badge>}
                </button>
              ))}
            </div>
            <div id={`panel-${tab}`} role="tabpanel" className="min-h-0 flex-1 overflow-y-auto p-4">
              {tab === "sources" && (citations.isError
                ? <ErrorState error={citations.error} onRetry={() => void citations.refetch()} />
                : citations.data
                  ? <SourcesPanel citations={citations.data} order={order} active={active}
                                  onSelect={setActive} tasks={tasks.data} />
                  : <Skeleton className="h-40 w-full" />)}
              {tab === "review" && (review.isError
                ? <ErrorState error={review.error} onRetry={() => void review.refetch()} />
                : review.data
                  ? <CriticPanel review={review.data} claims={revision.data?.claims ?? []}
                                 citations={citations.data ?? []} onCite={openCitation} />
                  : <Skeleton className="h-40 w-full" />)}
              {tab === "revisions" && (
                <RevisionList revisions={revisions.data} current={r.current_version}
                              selected={version ?? r.current_version} onSelect={selectVersion} />
              )}
            </div>
          </div>
        </aside>
      </div>
      {!revision.data && !revision.isLoading && !revision.isError && (
        <EmptyState icon={<FileText className="size-5" />} title="No revision">
          This report has no readable revision.</EmptyState>
      )}
    </div>
  );
}
