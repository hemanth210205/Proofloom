import { AlertCircle, CheckCircle2, Circle, CircleDot, Loader2 } from "lucide-react";

import { formatDuration } from "@/lib/format";
import type { Stage } from "@/lib/workflow";
import { cx } from "@/lib/cx";

const ICON = {
  waiting: <Circle className="size-4 text-faint" />,
  running: <Loader2 className="size-4 animate-spin text-accent-strong" />,
  done: <CheckCircle2 className="size-4 text-ok" />,
  failed: <AlertCircle className="size-4 text-bad" />,
  attention: <CircleDot className="size-4 text-warn animate-pulse-soft" />,
};

const STATE_LABEL = { waiting: "Waiting", running: "Running", done: "Completed",
                      failed: "Failed", attention: "Needs you" };

export function AgentTimeline({ stages }: { stages: Stage[] }) {
  return (
    <ol aria-label="Agent workflow" className="relative">
      {stages.map((s, i) => {
        const duration = formatDuration(s.durationMs);
        return (
          <li key={s.key} className="relative flex gap-3 pb-5 last:pb-0">
            {i < stages.length - 1 && (
              <span aria-hidden className={cx("absolute left-[7.5px] top-5 h-[calc(100%-12px)] w-px",
                                              s.state === "done" ? "bg-ok/40" : "bg-line")} />
            )}
            <span className="relative z-10 mt-0.5 bg-surface">{ICON[s.state]}</span>
            <div className="min-w-0 flex-1">
              <div className="flex items-baseline justify-between gap-2">
                <p className={cx("text-sm font-medium",
                                 s.state === "waiting" ? "text-muted" : "text-ink")}>{s.label}</p>
                <span className="text-2xs uppercase tracking-[0.06em] text-muted">
                  {STATE_LABEL[s.state]}
                </span>
              </div>
              {(s.detail || duration) && (
                <p className="mt-0.5 text-xs text-muted">
                  {s.detail}{s.detail && duration ? " · " : ""}{duration}
                </p>
              )}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
