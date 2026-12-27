import { AlertTriangle, ArrowRight, Ban, FileText, Play } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { ConfirmDialog, useToast } from "@/components/ui/overlay";
import { MarkdownContent } from "@/components/ui/MarkdownContent";
import { Button, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { ApprovalBadge, JobStatusBadge } from "@/components/ui/status";
import { ActivityFeed, ConnectionIndicator } from "@/features/research/ActivityFeed";
import { AgentTimeline } from "@/features/research/AgentTimeline";
import { PlanApproval } from "@/features/research/PlanApproval";
import { TasksPanel } from "@/features/research/TasksPanel";
import { useCancelJob, useJob, useJobStatus, useResumeJob, useTasks } from "@/hooks/queries";
import { useJobEvents } from "@/hooks/useJobEvents";
import { ApiError, describeError } from "@/lib/api/client";
import { formatDate, humanize, relativeTime } from "@/lib/format";
import { jobActions, statusMeta } from "@/lib/status";
import { deriveStages } from "@/lib/workflow";

export default function ResearchPage() {
  const { jobId = "" } = useParams();
  const job = useJob(jobId);
  const status = useJobStatus(jobId);
  const tasks = useTasks(jobId, !!job.data);
  const stream = useJobEvents(job.data ? jobId : null);
  const resume = useResumeJob(jobId);
  const cancel = useCancelJob(jobId);
  const toast = useToast();
  const [confirmCancel, setConfirmCancel] = useState(false);

  usePageCrumbs([
    { label: "Research", to: "/research" },
    { label: job.data?.topic ?? "Research workspace" },
  ]);

  const stages = useMemo(
    () => deriveStages(stream.events, status.data?.status, status.data?.approval, tasks.data),
    [stream.events, status.data, tasks.data],
  );

  if (job.isLoading) {
    return (
      <div className="mx-auto max-w-6xl space-y-5 px-5 py-9 md:px-10">
        <Skeleton className="h-9 w-2/3" />
        <Skeleton className="h-4 w-1/3" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }
  if (job.isError || !job.data) {
    return (
      <ErrorState
        error={job.error}
        onRetry={() => void job.refetch()}
        title={job.error instanceof ApiError && job.error.status === 404 ? "Research not found" : undefined}
      />
    );
  }

  const d = job.data;
  const s = status.data;
  const running = s?.running ?? d.running;
  const current = s?.status ?? d.status;
  const actions = jobActions(current, running, (s?.error ?? d.error)?.code);
  const meta = statusMeta(current);
  const error = s?.error ?? d.error;
  const reportId = s?.report_id ?? d.report_id;

  function doResume() {
    resume.mutate(undefined, {
      onSuccess: () => {
        toast.push("ok", "Research resumed.");
        stream.reconnect();
      },
      onError: (e) => toast.push("bad", describeError(e)),
    });
  }

  function doCancel() {
    cancel.mutate(undefined, {
      onSuccess: () => {
        setConfirmCancel(false);
        toast.push("info", "Research cancelled.");
      },
      onError: (e) => {
        setConfirmCancel(false);
        toast.push(
          "bad",
          e instanceof ApiError && e.reason === "job_running"
            ? "A run is in progress; it cannot be cancelled until it stops."
            : describeError(e),
        );
      },
    });
  }

  return (
    <div className="mx-auto max-w-6xl px-5 py-8 md:px-10">
      {/* Editorial research header — long titles wrap naturally */}
      <header className="border-b border-line pb-7">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <JobStatusBadge status={current} running={running} />
            <span className="text-line-strong" aria-hidden>·</span>
            <ConnectionIndicator state={stream.connection} />
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            {actions.canResume && (
              <Button
                variant="primary"
                loading={resume.isPending}
                onClick={doResume}
                icon={<Play className="size-4" />}
              >
                {current === "queued" ? "Start research" : "Resume"}
              </Button>
            )}
            {actions.canCancel && (
              <Button variant="ghost" onClick={() => setConfirmCancel(true)} icon={<Ban className="size-4" />}>
                Cancel
              </Button>
            )}
            {reportId && (
              <Link to={`/reports/${reportId}`} className={buttonClass("primary")}>
                <FileText className="size-4" />
                Open report
              </Link>
            )}
          </div>
        </div>

        <h1 className="mt-4 max-w-4xl font-serif text-[26px] font-medium leading-[1.2] tracking-[-0.02em] text-ink md:text-[32px]">
          {d.topic}
        </h1>

        <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-2 font-mono text-[11px] uppercase tracking-[0.1em] text-muted">
          <div className="flex items-center gap-1.5">
            <dt className="text-faint">Stage</dt>
            <dd className="text-ink-soft">{meta.description}</dd>
          </div>
          <div className="flex items-center gap-1.5">
            <dt className="text-faint">Created</dt>
            <dd className="text-ink-soft">{formatDate(d.created_at)}</dd>
          </div>
          <div className="flex items-center gap-1.5">
            <dt className="text-faint">Updated</dt>
            <dd className="text-ink-soft">{relativeTime(d.updated_at)}</dd>
          </div>
        </dl>
      </header>

      {(current === "failed" || current === "interrupted") && (
        <div
          role="alert"
          className="mt-6 flex items-start gap-3 border-l-2 border-bad bg-bad-soft px-4 py-3 text-sm"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-bad" />
          <div>
            <p className="font-medium text-ink">
              {current === "interrupted"
                ? "This run was interrupted."
                : error?.code === "plan_rejected"
                  ? "The plan was rejected."
                  : "This run stopped with an error."}
            </p>
            <p className="mt-0.5 text-muted">
              {error?.code && error.code !== "plan_rejected" && <>Reason: {humanize(error.code)}. </>}
              {actions.canResume
                ? "Resume to continue from the last completed step."
                : "Start a new research job to try again."}
            </p>
          </div>
        </div>
      )}

      <div className="mt-8 grid gap-10 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 space-y-10">
          {/* Primary report banner when available */}
          {reportId && s?.report_approval && (
            <section className="flex flex-col gap-4 rounded-lg border border-line bg-surface px-6 py-5 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <p className="label">Generated report</p>
                <p className="mt-1.5 font-serif text-lg font-medium text-ink">
                  Revision {s.report_version} is ready to read
                </p>
                <div className="mt-2">
                  <ApprovalBadge state={s.report_approval} withDetail />
                </div>
              </div>
              <Link to={`/reports/${reportId}`} className={buttonClass("secondary")}>
                Read report
                <ArrowRight className="size-4" />
              </Link>
            </section>
          )}

          {/* Research question / brief — properly formatted Markdown */}
          {d.description && (
            <section aria-labelledby="brief-heading">
              <h2 id="brief-heading" className="label mb-3 border-b border-line pb-2.5">
                Research brief
              </h2>
              <MarkdownContent content={d.description} />
            </section>
          )}

          {(d.has_plan || current === "awaiting_approval") && (
            <PlanApproval
              jobId={jobId}
              approval={s?.approval ?? null}
              topic={d.topic}
              onDecided={() => stream.reconnect()}
            />
          )}
          {!d.has_plan && current !== "awaiting_approval" && (
            <Panel title="Research plan">
              <p className="text-[14px] text-muted">
                {meta.live
                  ? "The Planner is drafting research questions…"
                  : "No plan yet. Start the research to let the Planner draft one."}
              </p>
            </Panel>
          )}

          <TasksPanel jobId={jobId} />
        </div>

        <aside className="space-y-8">
          <section>
            <h2 className="label mb-4 border-b border-line pb-2.5">Workflow</h2>
            <AgentTimeline stages={stages} />
          </section>
          <section>
            <div className="mb-3 flex items-center justify-between border-b border-line pb-2.5">
              <h2 className="label">Live activity</h2>
              {(stream.connection === "error" || stream.connection === "ended") && (
                <button
                  type="button"
                  onClick={stream.reconnect}
                  className="text-xs text-accent transition-colors hover:text-accent-strong hover:underline"
                >
                  Reconnect
                </button>
              )}
            </div>
            {stream.error && stream.connection === "error" && (
              <p className="pb-2 text-xs text-bad">{stream.error}</p>
            )}
            <ActivityFeed events={stream.events} />
          </section>
        </aside>
      </div>

      <ConfirmDialog
        open={confirmCancel}
        title="Cancel this research?"
        busy={cancel.isPending}
        confirmLabel="Cancel research"
        onCancel={() => setConfirmCancel(false)}
        onConfirm={doCancel}
        body="A cancelled job cannot be resumed or approved. Its data stays readable."
      />
    </div>
  );
}
