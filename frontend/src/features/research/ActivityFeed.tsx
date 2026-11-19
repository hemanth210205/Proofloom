import { Radio, WifiOff } from "lucide-react";

import { EmptyState } from "@/components/ui/primitives";
import type { ConnectionState } from "@/hooks/useJobEvents";
import { cx } from "@/lib/cx";
import { formatTime } from "@/lib/format";
import { describeEvent, eventTone } from "@/lib/workflow";
import type { ResearchEvent } from "@/types/api";

const DOT = { ok: "bg-ok", bad: "bg-bad", warn: "bg-warn", accent: "bg-accent",
              neutral: "bg-faint" };

export function ConnectionIndicator({ state }: { state: ConnectionState }) {
  const meta = {
    idle: { label: "Not connected", cls: "text-faint" },
    connecting: { label: "Connecting…", cls: "text-muted" },
    connected: { label: "Live", cls: "text-ok" },
    reconnecting: { label: "Reconnecting…", cls: "text-warn" },
    ended: { label: "Stream closed", cls: "text-muted" },
    error: { label: "Disconnected", cls: "text-bad" },
  }[state];
  return (
    <span role="status" aria-live="polite" className={cx("inline-flex items-center gap-1.5 text-xs",
                                                         meta.cls)}>
      {state === "error" || state === "reconnecting" ? <WifiOff className="size-3.5" />
                                                      : <Radio className={cx("size-3.5",
                                                          state === "connected" && "animate-pulse-soft")} />}
      {meta.label}
    </span>
  );
}

/** Persisted events, newest first, ordered by event id (never by arrival). */
export function ActivityFeed({ events }: { events: ResearchEvent[] }) {
  if (events.length === 0) {
    return <EmptyState title="No activity yet">Events appear here as agents work.</EmptyState>;
  }
  const newestFirst = [...events].reverse();
  return (
    <ol aria-label="Activity" className="max-h-[440px] space-y-0.5 overflow-y-auto pr-1">
      {newestFirst.map((e) => (
        <li key={e.id} className="flex items-start gap-2.5 rounded-sm px-1.5 py-1.5 hover:bg-raised/40">
          <span className={cx("mt-1.5 size-1.5 shrink-0 rounded-full", DOT[eventTone(e)])}
                aria-hidden />
          <div className="min-w-0 flex-1">
            <p className="text-sm text-ink-soft">{describeEvent(e)}</p>
            <p className="font-mono text-2xs text-faint">
              {formatTime(e.created_at)} · {e.type} · #{e.id}
            </p>
          </div>
        </li>
      ))}
    </ol>
  );
}
