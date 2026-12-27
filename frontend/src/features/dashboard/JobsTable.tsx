import { ArrowUpRight, FileText, Play } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";

import { useToast } from "@/components/ui/overlay";
import { Button } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { ApprovalBadge, JobStatusBadge } from "@/components/ui/status";
import { useResumeJob } from "@/hooks/queries";
import { describeError } from "@/lib/api/client";
import { relativeTime, shortTopicTitle } from "@/lib/format";
import { jobActions, statusMeta } from "@/lib/status";
import type { ApprovalState, JobSummary } from "@/types/api";

function stage(job: JobSummary): string {
  if (job.status === "failed" && job.error?.code === "plan_rejected") return "Plan rejected";
  if (job.status === "failed") return `Stopped: ${job.error?.code ?? "error"}`;
  if (job.report_version) {
    return job.status === "completed"
      ? `Reviewed · rev. ${job.report_version}`
      : `Rev. ${job.report_version}`;
  }
  return statusMeta(job.status).description;
}

function ResumeButton({ job }: { job: JobSummary }) {
  const resume = useResumeJob(job.id);
  const toast = useToast();
  return (
    <Button
      size="sm"
      variant="ghost"
      loading={resume.isPending}
      icon={<Play className="size-3.5" />}
      onClick={(e) => {
        e.stopPropagation();
        resume.mutate(undefined, {
          onSuccess: () => toast.push("ok", "Research resumed."),
          onError: (err) => toast.push("bad", describeError(err)),
        });
      }}
    >
      Resume
    </Button>
  );
}

export function JobsTable({
  jobs,
  approvals,
}: {
  jobs: JobSummary[];
  approvals: Map<string, ApprovalState>;
}) {
  const navigate = useNavigate();

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[740px] text-left">
        <thead>
          <tr className="border-b border-line font-mono text-[10px] uppercase tracking-[0.14em] text-muted">
            <th scope="col" className="py-3 pr-4 font-medium">Research topic</th>
            <th scope="col" className="px-4 py-3 font-medium">Status</th>
            <th scope="col" className="px-4 py-3 font-medium">Stage</th>
            <th scope="col" className="px-4 py-3 font-medium">Approval</th>
            <th scope="col" className="px-4 py-3 font-medium">Updated</th>
            <th scope="col" className="py-3 pl-4 text-right font-medium">
              <span className="sr-only">Actions</span>
            </th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line/70">
          {jobs.map((job) => {
            const actions = jobActions(job.status, false, job.error?.code);
            const approval = approvals.get(job.id);
            return (
              <tr
                key={job.id}
                onClick={() => navigate(`/research/${job.id}`)}
                className="group cursor-pointer transition-colors hover:bg-surface"
              >
                <td className="max-w-[360px] py-4 pr-4">
                  <Link
                    to={`/research/${job.id}`}
                    title={job.topic}
                    onClick={(e) => e.stopPropagation()}
                    className="block truncate text-[14.5px] font-medium text-ink transition-colors group-hover:text-accent-strong"
                  >
                    {shortTopicTitle(job.topic)}
                  </Link>
                </td>
                <td className="px-4 py-4">
                  <JobStatusBadge status={job.status} />
                </td>
                <td className="max-w-[210px] px-4 py-4 text-[13px] text-muted">
                  {stage(job)}
                </td>
                <td className="px-4 py-4">
                  {job.report_id ? (
                    approval ? (
                      <ApprovalBadge state={approval} />
                    ) : (
                      <span className="text-[13px] text-muted">Available</span>
                    )
                  ) : (
                    <span className="text-[13px] text-faint">—</span>
                  )}
                </td>
                <td
                  className="whitespace-nowrap px-4 py-4 text-[13px] text-muted"
                  title={job.updated_at}
                >
                  {relativeTime(job.updated_at)}
                </td>
                <td className="py-4 pl-4" onClick={(e) => e.stopPropagation()}>
                  <div className="flex items-center justify-end gap-1">
                    {actions.canResume && <ResumeButton job={job} />}
                    {job.status === "awaiting_approval" && (
                      <Link
                        to={`/research/${job.id}`}
                        className={buttonClass("secondary", "sm")}
                      >
                        Review plan
                      </Link>
                    )}
                    {job.report_id && (
                      <Link
                        to={`/reports/${job.report_id}`}
                        aria-label="Open report"
                        className={buttonClass("ghost", "sm")}
                      >
                        <FileText className="size-3.5" />
                        Report
                      </Link>
                    )}
                    <Link
                      to={`/research/${job.id}`}
                      aria-label={`Open ${job.topic}`}
                      className={buttonClass("ghost", "sm", "px-2")}
                    >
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
