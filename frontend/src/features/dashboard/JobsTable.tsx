import { ArrowUpRight, FileText, Play } from "lucide-react";
import { Link } from "react-router-dom";

import { useToast } from "@/components/ui/overlay";
import { Button } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { ApprovalBadge, JobStatusBadge } from "@/components/ui/status";
import { useResumeJob } from "@/hooks/queries";
import { describeError } from "@/lib/api/client";
import { relativeTime } from "@/lib/format";
import { jobActions, statusMeta } from "@/lib/status";
import type { ApprovalState, JobSummary } from "@/types/api";

function stage(job: JobSummary): string {
  if (job.status === "failed" && job.error?.code === "plan_rejected") return "Plan rejected";
  if (job.status === "failed") return `Stopped: ${job.error?.code ?? "error"}`;
  if (job.report_version) {
    return job.status === "completed" ? `Reviewed · revision ${job.report_version}`
                                      : `Revision ${job.report_version}`;
  }
  return statusMeta(job.status).description;
}

function ResumeButton({ job }: { job: JobSummary }) {
  const resume = useResumeJob(job.id);
  const toast = useToast();
  return (
    <Button size="sm" variant="ghost" loading={resume.isPending} icon={<Play className="size-3.5" />}
            onClick={() => resume.mutate(undefined, {
              onSuccess: () => toast.push("ok", "Research resumed."),
              onError: (e) => toast.push("bad", describeError(e)),
            })}>
      Resume
    </Button>
  );
}

export function JobsTable({ jobs, approvals }: {
  jobs: JobSummary[]; approvals: Map<string, ApprovalState>;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[720px] text-left text-sm">
        <thead>
          <tr className="border-b border-line text-2xs uppercase tracking-[0.08em] text-muted">
            <th scope="col" className="px-4 py-2.5 font-medium">Research topic</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Status</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Stage</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Report</th>
            <th scope="col" className="px-4 py-2.5 font-medium">Updated</th>
            <th scope="col" className="px-4 py-2.5"><span className="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((job) => {
            const actions = jobActions(job.status, false, job.error?.code);
            const approval = approvals.get(job.id);
            return (
              <tr key={job.id} className="group border-b border-line/60 last:border-0
                                          hover:bg-raised/40">
                <td className="max-w-[340px] px-4 py-3">
                  <Link to={`/research/${job.id}`}
                        className="line-clamp-2 font-medium text-ink hover:text-accent-strong">
                    {job.topic}
                  </Link>
                </td>
                <td className="px-4 py-3"><JobStatusBadge status={job.status} /></td>
                <td className="max-w-[220px] px-4 py-3 text-xs text-muted">{stage(job)}</td>
                <td className="px-4 py-3">
                  {job.report_id ? (approval ? <ApprovalBadge state={approval} />
                                             : <span className="text-xs text-muted">Available</span>)
                    : <span className="text-xs text-faint">—</span>}
                </td>
                <td className="whitespace-nowrap px-4 py-3 text-xs text-muted"
                    title={job.updated_at}>{relativeTime(job.updated_at)}</td>
                <td className="px-4 py-3">
                  <div className="flex items-center justify-end gap-1">
                    {actions.canResume && <ResumeButton job={job} />}
                    {job.status === "awaiting_approval" && (
                      <Link to={`/research/${job.id}`} className={buttonClass("secondary", "sm")}>
                        Review plan
                      </Link>
                    )}
                    {job.report_id && (
                      <Link to={`/reports/${job.report_id}`} aria-label="Open report"
                            className={buttonClass("ghost", "sm")}>
                        <FileText className="size-3.5" />Report
                      </Link>
                    )}
                    <Link to={`/research/${job.id}`} aria-label={`Open ${job.topic}`}
                          className={buttonClass("ghost", "sm", "px-2")}>
                      <ArrowUpRight className="size-4" />
                    </Link>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
