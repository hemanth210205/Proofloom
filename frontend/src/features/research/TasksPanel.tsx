import { ChevronDown, ExternalLink, Globe } from "lucide-react";
import { useState } from "react";

import { Badge, EmptyState, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { useTasks } from "@/hooks/queries";
import { hostOf, humanize } from "@/lib/format";
import type { Tone } from "@/lib/status";
import type { TaskInfo, TaskSourceInfo, Uuid } from "@/types/api";
import { cx } from "@/lib/cx";

const TASK_TONE: Record<string, Tone> = { pending: "neutral", running: "accent",
                                          completed: "ok", failed: "bad", skipped: "neutral" };
const SOURCE_TONE: Record<string, Tone> = { fetched: "ok", cached: "ok", duplicate: "neutral",
                                            rejected: "warn", failed: "bad", pending: "neutral" };

function counts(sources: TaskSourceInfo[]) {
  const fetched = sources.filter((s) => s.status === "fetched" || s.status === "cached").length;
  const evidence = sources.reduce((n, s) => n + (s.evidence_count ?? 0), 0);
  return { found: sources.length, fetched, evidence };
}

const FAILURE_MESSAGES: Record<string, string> = {
  search_blocked_challenge: "Search provider blocked or challenged the request.",
  search_rate_limited: "Search provider rate-limited the request.",
  search_http_5xx: "Search provider returned a server error.",
  search_http_forbidden: "Search provider refused the request.",
  search_timeout: "Search timed out before results were returned.",
  no_search_results: "Search returned no results.",
  no_usable_sources: "No usable sources could be extracted.",
  task_deadline: "Task exceeded its time limit.",
};

function taskFailureMessage(reason: string | null | undefined): string {
  if (!reason) return "Task failed without recording sources.";
  return FAILURE_MESSAGES[reason] ?? `${humanize(reason)}.`;
}

function TaskRow({ task, index }: { task: TaskInfo; index: number }) {
  const [open, setOpen] = useState(false);
  const c = counts(task.sources);
  const problems = task.sources.filter((s) => s.status === "failed" || s.status === "rejected");
  return (
    <li className="rounded-md border border-line">
      <button type="button" onClick={() => setOpen((v) => !v)} aria-expanded={open}
              className="flex w-full items-start gap-3 px-3 py-2.5 text-left hover:bg-raised/40">
        <span className="mt-0.5 font-mono text-xs text-faint">Q{index + 1}</span>
        <span className="min-w-0 flex-1">
          <span className="block text-sm text-ink">{task.question}</span>
          <span className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted">
            <span>{c.found} sources found</span>
            <span>{c.fetched} fetched</span>
            <span>{c.evidence} evidence passages</span>
            {problems.length > 0 && <span className="text-warn">{problems.length} not usable</span>}
            {task.status === "failed" && task.error_reason && (
              <span className="text-bad">{humanize(task.error_reason)}</span>
            )}
          </span>
        </span>
        <Badge tone={TASK_TONE[task.status] ?? "neutral"} pulse={task.status === "running"}>
          {task.status}</Badge>
        <ChevronDown className={cx("mt-0.5 size-4 text-muted transition-transform",
                                   open && "rotate-180")} />
      </button>
      {open && (
        <ul className="border-t border-line">
          {task.sources.length === 0 && (
            <li className={cx("px-3 py-3 text-xs",
                              task.status === "failed" ? "text-bad" : "text-muted")}>
              {task.status === "failed"
                ? taskFailureMessage(task.error_reason)
                : "No sources recorded yet."}
            </li>
          )}
          {task.sources.map((s) => (
            <li key={`${s.url}-${s.search_rank}`} className="flex items-center gap-3 border-b
                                                              border-line/60 px-3 py-2 last:border-0">
              <Globe className="size-3.5 shrink-0 text-faint" aria-hidden />
              <div className="min-w-0 flex-1">
                <a href={s.url} target="_blank" rel="noopener noreferrer nofollow"
                   className="inline-flex max-w-full items-center gap-1 truncate text-sm text-ink-soft
                              hover:text-accent-strong">
                  <span className="truncate">{hostOf(s.url)}</span>
                  <ExternalLink className="size-3 shrink-0" aria-hidden />
                </a>
                <p className="truncate text-xs text-faint">{s.url}</p>
              </div>
              {s.search_rank !== null && <span className="text-xs text-faint">#{s.search_rank}</span>}
              {s.evidence_count !== null && s.evidence_count > 0 && (
                <span className="text-xs text-muted">{s.evidence_count} passages</span>
              )}
              <Badge tone={SOURCE_TONE[s.status] ?? "neutral"}>{s.status}</Badge>
              {s.reason && <span className="hidden text-xs text-muted md:inline">
                {humanize(s.reason)}</span>}
            </li>
          ))}
        </ul>
      )}
    </li>
  );
}

export function TasksPanel({ jobId }: { jobId: Uuid }) {
  const tasks = useTasks(jobId);
  return (
    <Panel title="Research tasks & sources">
      {tasks.isLoading && <div className="space-y-2">
        {[0, 1].map((i) => <Skeleton key={i} className="h-14 w-full" />)}</div>}
      {tasks.isError && <ErrorState error={tasks.error} onRetry={() => void tasks.refetch()} />}
      {tasks.data && tasks.data.length === 0 && (
        <EmptyState title="No research tasks yet">
          Tasks appear after the plan is approved, one per research question.
        </EmptyState>
      )}
      {tasks.data && tasks.data.length > 0 && (
        <ul className="space-y-2">
          {tasks.data.map((t, i) => <TaskRow key={t.id} task={t} index={i} />)}
        </ul>
      )}
    </Panel>
  );
}
