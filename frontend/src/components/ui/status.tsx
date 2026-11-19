import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";

import { Badge } from "@/components/ui/primitives";
import { approvalMeta, statusMeta } from "@/lib/status";
import type { ApprovalState, JobStatus } from "@/types/api";

export function JobStatusBadge({ status, running }: { status: JobStatus; running?: boolean }) {
  const meta = statusMeta(status);
  return <Badge tone={meta.tone} pulse={meta.live || running}>{meta.label}</Badge>;
}

/** Report approval as ``approval_state`` reports it (never the stored status column). */
export function ApprovalBadge({ state, withDetail = false }: {
  state: ApprovalState | null | undefined; withDetail?: boolean;
}) {
  const meta = approvalMeta(state);
  const Icon = meta.tone === "ok" ? ShieldCheck : meta.tone === "bad" ? ShieldAlert
                                                                      : ShieldQuestion;
  const color = meta.tone === "ok" ? "text-ok" : meta.tone === "bad" ? "text-bad"
    : meta.tone === "warn" ? "text-warn" : "text-muted";
  return (
    <span className="inline-flex items-start gap-1.5" title={meta.detail}>
      <Icon className={`mt-px size-4 shrink-0 ${color}`} aria-hidden />
      <span className="min-w-0">
        <span className={`text-sm font-medium ${color}`}>{meta.label}</span>
        {withDetail && <span className="block text-xs text-muted">{meta.detail}</span>}
      </span>
    </span>
  );
}
