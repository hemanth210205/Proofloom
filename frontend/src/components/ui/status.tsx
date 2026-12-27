import { ShieldAlert, ShieldCheck, ShieldQuestion } from "lucide-react";

import { cx } from "@/lib/cx";
import { approvalMeta, statusMeta, type Tone } from "@/lib/status";
import type { ApprovalState, JobStatus } from "@/types/api";

const DOT_COLOR: Record<Tone, string> = {
  neutral: "bg-faint",
  accent: "bg-accent",
  ok: "bg-ok",
  warn: "bg-warn",
  bad: "bg-bad",
  info: "bg-info",
};

const TEXT_COLOR: Record<Tone, string> = {
  neutral: "text-muted",
  accent: "text-accent-strong",
  ok: "text-ink-soft",
  warn: "text-warn",
  bad: "text-bad",
  info: "text-info",
};

/** Subtle dot + text status indicator (avoids noisy pill badges across tables). */
export function JobStatusBadge({ status, running }: { status: JobStatus; running?: boolean }) {
  const meta = statusMeta(status);
  return (
    <span className={cx("inline-flex items-center gap-2 whitespace-nowrap text-[13px] font-medium", TEXT_COLOR[meta.tone])}>
      <span
        className={cx("size-1.5 shrink-0 rounded-full", DOT_COLOR[meta.tone], (meta.live || running) && "animate-pulse-soft")}
        aria-hidden
      />
      {meta.label}
    </span>
  );
}

/** Report approval as ``approval_state`` reports it (never the stored status column). */
export function ApprovalBadge({ state, withDetail = false }: {
  state: ApprovalState | null | undefined; withDetail?: boolean;
}) {
  const meta = approvalMeta(state);
  const Icon = meta.tone === "ok" ? ShieldCheck : meta.tone === "bad" ? ShieldAlert : ShieldQuestion;
  const color = meta.tone === "ok" ? "text-ok" : meta.tone === "bad" ? "text-bad"
    : meta.tone === "warn" ? "text-warn" : "text-muted";
  return (
    <span className="inline-flex items-start gap-1.5" title={meta.detail}>
      <Icon className={`mt-0.5 size-3.5 shrink-0 ${color}`} aria-hidden />
      <span className="min-w-0">
        <span className={`whitespace-nowrap text-[13px] font-medium ${color}`}>{meta.label}</span>
        {withDetail && <span className="block text-xs text-muted">{meta.detail}</span>}
      </span>
    </span>
  );
}
