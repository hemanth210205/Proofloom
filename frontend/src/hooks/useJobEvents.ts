// One live SSE subscription per job view. Events are de-duplicated by id and kept ordered by
// id (arrival order is NOT the workflow order: late commits and replays happen). Each event
// schedules a debounced refetch of the authoritative job/status/tasks (and report) queries.
// ``reconnect()`` re-subscribes after the stream ended (e.g. after a resume), continuing from
// the highest id already received, so nothing is lost or shown twice.

import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";

import { keys } from "@/hooks/queries";
import { type StreamState, subscribeJobEvents } from "@/lib/sse/stream";
import { sortEvents } from "@/lib/workflow";
import type { ResearchEvent, Uuid } from "@/types/api";

export type ConnectionState = StreamState | "idle";

export interface JobEventsState {
  events: ResearchEvent[];
  connection: ConnectionState;
  endedStatus: string | null;
  error: string | null;
  reconnect: () => void;
}

const REFRESH_DEBOUNCE_MS = 400;

export function useJobEvents(jobId: Uuid | null): JobEventsState {
  const qc = useQueryClient();
  const [events, setEvents] = useState<ResearchEvent[]>([]);
  const [connection, setConnection] = useState<ConnectionState>("idle");
  const [endedStatus, setEndedStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [epoch, setEpoch] = useState(0);
  const byId = useRef(new Map<number, ResearchEvent>());
  const owner = useRef<Uuid | null>(null);
  const timer = useRef<number | null>(null);
  const reportTouched = useRef(false);

  useEffect(() => {
    if (!jobId) return undefined;
    if (owner.current !== jobId) {                 // a different job: start from scratch
      owner.current = jobId;
      byId.current = new Map();
      setEvents([]);
    }
    setEndedStatus(null);
    setError(null);
    const refresh = () => {
      timer.current = null;
      void qc.invalidateQueries({ queryKey: keys.job(jobId) });     // job, status, tasks, plan
      void qc.invalidateQueries({ queryKey: keys.jobsAll });
      if (reportTouched.current) {
        reportTouched.current = false;
        void qc.invalidateQueries({ queryKey: ["report"] });
      }
    };
    const schedule = () => {
      if (timer.current === null) timer.current = window.setTimeout(refresh, REFRESH_DEBOUNCE_MS);
    };
    const highest = Math.max(0, ...byId.current.keys());
    const sub = subscribeJobEvents(jobId, {
      onEvent: (e) => {
        if (byId.current.has(e.id)) return;
        byId.current.set(e.id, e);
        setEvents(sortEvents(byId.current.values()));
        if (e.agent === "writer" || e.agent === "critic" || e.type.startsWith("job.")
            || e.type === "report.approval_withdrawn") reportTouched.current = true;
        schedule();
      },
      onState: setConnection,
      onEnd: (status) => {
        setEndedStatus(status);
        reportTouched.current = true;
        schedule();
      },
      onError: (err) => setError(err.message),
    }, { lastEventId: highest });
    return () => {
      sub.close();
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = null;
    };
  }, [jobId, qc, epoch]);

  const reconnect = useCallback(() => setEpoch((n) => n + 1), []);
  return { events, connection, endedStatus, error, reconnect };
}
