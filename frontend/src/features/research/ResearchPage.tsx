import { AlertTriangle, ArrowRight, Ban, FileText, Play } from "lucide-react";
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { ConfirmDialog, useToast } from "@/components/ui/overlay";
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
  usePageCrumbs([{ label: "Research", to: "/research" },
                 { label: job.data?.topic ?? "Research workspace" }]);

  const stages = useMemo(() => deriveStages(stream.events, status.data?.status,
                                            status.data?.approval, tasks.data),
                         [stream.events, status.data, tasks.data]);

  if (job.isLoading) {
    return <div className="mx-auto max-w-7xl space-y-4 px-4 py-8 md:px-8">
      <Skeleton className="h-8 w-2/3" /><Skeleton className="h-4 w-1/3" />
      <Skeleton className="h-64 w-full" /></div>;
  }
  if (job.isError || !job.data) {
    return <ErrorState error={job.error} onRetry={() => void job.refetch()}
                       title={job.error instanceof ApiError && job.error.status === 404
                         ? "Research not found" : undefined} />;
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
        toast.push("bad", e instanceof ApiError && e.reason === "job_running"
          ? "A run is in progress; it cannot be cancelled until it stops." : describeError(e));
      },
    });
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 md:px-8">
      <header className="mb-6 flex flex-col gap-4 border-b border-line pb-5 lg:flex-row
                         lg:items-start lg:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <JobStatusBadge status={current} running={running} />
            <ConnectionIndicator state={stream.connection} />
          </div>
          <h1 className="mt-2 text-xl font-semibold tracking-tight text-ink md:text-2xl">
            {d.topic}</h1>
          {d.description && <p className="mt-1.5 max-w-3xl text-sm text-muted">{d.description}</p>}
          <p className="mt-2 text-xs text-faint">
            Created {formatDate(d.created_at)} · updated {relativeTime(d.updated_at)}
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {actions.canResume && (
            <Button variant="primary" loading={resume.isPending} onClick={doResume}
                    icon={<Play className="size-4" />}>
              {current === "queued" ? "Start research" : "Resume"}
            </Button>
          )}
          {actions.canCancel && (
            <Button variant="ghost" onClick={() => setConfirmCancel(true)}
                    icon={<Ban className="size-4" />}>Cancel</Button>
          )}
          {reportId && (
            <Link to={`/reports/${reportId}`} className={buttonClass("secondary")}>
              <FileText className="size-4" />Open report
            </Link>
          )}
        </div>
      </header>

      {(current === "failed" || current === "interrupted") && (
        <div role="alert" className="mb-5 flex items-start gap-3 rounded-lg border border-bad/30
                                     bg-bad-soft px-4 py-3 text-sm">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-bad" />
          <div>
            <p className="font-medium text-ink">
              {current === "interrupted" ? "This run was interrupted."
                : error?.code === "plan_rejected" ? "The plan was rejected."
                : "This run stopped with an error."}
            </p>
            <p className="mt-0.5 text-muted">
              {error?.code && error.code !== "plan_rejected" && <>Reason: {humanize(error.code)}. </>}
              {actions.canResume ? "Resume to continue from the last completed step."
                : "Start a new research job to try again."}
            </p>
          </div>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-6">
          {reportId && s?.report_approval && (
            <Panel title="Report">
              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <p className="text-sm text-ink">Revision {s.report_version} is available.</p>
                  <div className="mt-1.5"><ApprovalBadge state={s.report_approval} withDetail /></div>
                </div>
                <Link to={`/reports/${reportId}`} className={buttonClass("primary", "sm")}>
                  Read report<ArrowRight className="size-3.5" />
                </Link>
              </div>
            </Panel>
          )}
          {(d.has_plan || current === "awaiting_approval") && (
            <PlanApproval jobId={jobId} approval={s?.approval ?? null} topic={d.topic}
                          onDecided={() => stream.reconnect()} />
          )}
          {!d.has_plan && current !== "awaiting_approval" && (
            <Panel title="Research plan">
              <p className="text-sm text-muted">
                {meta.live ? "The Planner is drafting research questions…"
                           : "No plan yet. Start the research to let the Planner draft one."}
              </p>
            </Panel>
          )}
          <TasksPanel jobId={jobId} />
        </div>
        <aside className="space-y-6">
          <Panel title="Workflow"><AgentTimeline stages={stages} /></Panel>
          <Panel title="Live activity" bodyClassName="p-2"
                 actions={stream.connection === "error" || stream.connection === "ended"
                   ? <button type="button" onClick={stream.reconnect}
                             className="text-xs text-accent-strong hover:underline">Reconnect</button>
                   : null}>
            {stream.error && stream.connection === "error" && (
              <p className="px-2 pb-2 text-xs text-bad">{stream.error}</p>
            )}
            <ActivityFeed events={stream.events} />
          </Panel>
        </aside>
      </div>
      <ConfirmDialog open={confirmCancel} title="Cancel this research?" busy={cancel.isPending}
                     confirmLabel="Cancel research" onCancel={() => setConfirmCancel(false)}
                     onConfirm={doCancel}
                     body="A cancelled job cannot be resumed or approved. Its data stays readable." />
    </div>
  );
}
