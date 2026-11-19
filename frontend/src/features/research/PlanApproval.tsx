import { useQueryClient } from "@tanstack/react-query";
import { Check, ListChecks, Search, X } from "lucide-react";
import { useRef, useState } from "react";

import { Dialog, useToast } from "@/components/ui/overlay";
import { Badge, Button, ErrorState, Field, Panel, Skeleton, Textarea } from "@/components/ui/primitives";
import { keys, useDecidePlan, usePlan } from "@/hooks/queries";
import { ApiError, describeError } from "@/lib/api/client";
import { formatDate } from "@/lib/format";
import type { ApprovalInfo, Uuid } from "@/types/api";

const CONFLICT_MESSAGES: Record<string, string> = {
  approval_already_decided: "This plan was already decided in another session.",
  stale_approval: "The plan changed since it was presented. Review the current plan.",
  approval_missing: "There is no pending approval any more.",
  job_cancelled: "This job was cancelled.",
};

export function PlanApproval({ jobId, approval, topic, onDecided }: {
  jobId: Uuid; approval: ApprovalInfo | null; topic: string; onDecided?: () => void;
}) {
  // once a decision succeeded the controls stay locked, even before the status refetch lands
  const [decided, setDecided] = useState(false);
  const pending = approval?.status === "pending" && !decided;
  const plan = usePlan(jobId, true);
  const decide = useDecidePlan(jobId);
  const toast = useToast();
  const qc = useQueryClient();
  const [rejecting, setRejecting] = useState(false);
  const [feedback, setFeedback] = useState("");
  // synchronous guard: a double click must never send two decisions (isPending is async)
  const inFlight = useRef(false);

  function submit(approve: boolean) {
    if (inFlight.current || decide.isPending) return;
    inFlight.current = true;
    decide.mutate({ approve, feedback: feedback.trim() || undefined }, {
      onSettled: () => { inFlight.current = false; },
      onSuccess: () => {
        setDecided(true);
        setRejecting(false);
        setFeedback("");
        toast.push("ok", approve ? "Plan approved. Research is starting."
                                 : "Plan rejected. The job has stopped.");
        onDecided?.();
      },
      onError: (e) => {
        const reason = e instanceof ApiError ? e.reason : null;
        toast.push("bad", (reason && CONFLICT_MESSAGES[reason]) || describeError(e));
        void qc.invalidateQueries({ queryKey: keys.job(jobId) });
      },
    });
  }

  if (plan.isLoading) {
    return <Panel title="Research plan"><div className="space-y-3">
      {[0, 1, 2].map((i) => <Skeleton key={i} className="h-14 w-full" />)}</div></Panel>;
  }
  if (plan.isError) {
    if (plan.error instanceof ApiError && plan.error.reason === "plan_not_ready") return null;
    return <Panel title="Research plan"><ErrorState error={plan.error}
                                                    onRetry={() => void plan.refetch()} /></Panel>;
  }
  const data = plan.data;
  if (!data) return null;

  return (
    <Panel id="plan" className={pending ? "border-warn/40" : undefined}
           title={<div className="flex items-center gap-2">
             <ListChecks className="size-4 text-muted" />
             <h2 className="label">Research plan · attempt {data.attempt}</h2>
             {approval && <Badge tone={approval.status === "pending" ? "warn"
               : approval.status === "approved" ? "ok" : approval.status === "rejected" ? "bad"
               : "neutral"}>{approval.status}</Badge>}
           </div>}>
      {pending && (
        <p className="mb-4 text-sm text-ink-soft">
          The Planner turned <span className="text-ink">“{topic}”</span> into the questions
          below. Nothing is searched or fetched until you approve.
        </p>
      )}
      <ol className="space-y-3">
        {data.questions.map((q, i) => (
          <li key={q.key} className="rounded-md border border-line bg-canvas/60 p-3">
            <div className="flex items-start gap-3">
              <span className="mt-0.5 grid size-6 shrink-0 place-items-center rounded-sm bg-raised
                               font-mono text-xs text-ink-soft">{i + 1}</span>
              <div className="min-w-0 flex-1">
                <p className="text-sm font-medium text-ink">{q.question}</p>
                <p className="mt-0.5 font-mono text-2xs text-faint">{q.key}</p>
                {q.queries.length > 0 && (
                  <ul className="mt-2 flex flex-wrap gap-1.5" aria-label="Search queries">
                    {q.queries.map((query) => (
                      <li key={query} className="inline-flex items-center gap-1 rounded-sm border
                                                 border-line px-1.5 py-0.5 text-xs text-muted">
                        <Search className="size-3" aria-hidden />{query}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </li>
        ))}
      </ol>
      {pending ? (
        <div className="mt-5 flex flex-wrap items-center gap-2 border-t border-line pt-4">
          <Button variant="primary" loading={decide.isPending && !rejecting}
                  disabled={decide.isPending} icon={<Check className="size-4" />}
                  onClick={() => submit(true)}>Approve plan</Button>
          <Button variant="danger" disabled={decide.isPending} icon={<X className="size-4" />}
                  onClick={() => setRejecting(true)}>Reject plan</Button>
          <span className="text-xs text-muted">Rejecting stops this job permanently.</span>
        </div>
      ) : approval?.decided_at ? (
        <p className="mt-4 text-xs text-muted">Decided {formatDate(approval.decided_at)}.</p>
      ) : null}
      <Dialog open={rejecting} onClose={() => !decide.isPending && setRejecting(false)}
              title="Reject this plan?" footer={<>
                <Button variant="ghost" onClick={() => setRejecting(false)}
                        disabled={decide.isPending}>Keep reviewing</Button>
                <Button variant="danger" loading={decide.isPending}
                        onClick={() => submit(false)}>Reject plan</Button>
              </>}>
        <p className="mb-3">The job fails with “plan rejected” and cannot be resumed. Start a new
          research job with a refined topic instead.</p>
        <Field label="Feedback (optional)" htmlFor="reject-feedback"
               hint="Stored with the approval record for your reference.">
          <Textarea id="reject-feedback" rows={3} maxLength={2000} value={feedback}
                    onChange={(e) => setFeedback(e.target.value)} />
        </Field>
      </Dialog>
    </Panel>
  );
}
