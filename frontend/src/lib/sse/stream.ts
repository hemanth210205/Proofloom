// Fetch-based SSE subscription (a browser EventSource cannot send the Authorization header).
//
//   const sub = subscribeJobEvents(jobId, { onEvent, onState, onEnd });  …  sub.close();
//
// * Sends `Authorization: Bearer …` and, on every reconnect, `Last-Event-ID` = the highest id
//   received, so the server replays exactly what was missed.
// * De-duplicates by event id (the backend's late-commit window and reconnect replay can
//   deliver an id twice or out of order; consumers must order by id, not arrival).
// * Reconnects after network errors or an unexpected end of stream with exponential backoff
//   (1 s → 15 s, reset after a healthy connection). Stops on `stream.end`, on 401/403/404
//   (no retry), or on close().

import { API_BASE, ApiError, authHeader } from "@/lib/api/client";
import { createSseParser } from "@/lib/sse/parser";
import type { ResearchEvent } from "@/types/api";

export type StreamState = "connecting" | "connected" | "reconnecting" | "ended" | "error";

export interface StreamHandlers {
  onEvent: (event: ResearchEvent) => void;
  onState?: (state: StreamState) => void;
  onEnd?: (status: string | null) => void;
  onError?: (error: ApiError) => void;
  onHeartbeat?: () => void;
}

export interface StreamOptions {
  lastEventId?: number;
  fetchImpl?: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
  baseDelayMs?: number;
  maxDelayMs?: number;
}

export interface Subscription {
  close(): void;
  lastEventId(): number;
}

const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
const MAX_REMEMBERED = 5000;

export function subscribeJobEvents(jobId: string, handlers: StreamHandlers,
                                   options: StreamOptions = {}): Subscription {
  const fetchImpl = options.fetchImpl ?? fetch.bind(globalThis);
  const sleep = options.sleep ?? wait;
  const base = options.baseDelayMs ?? 1000;
  const max = options.maxDelayMs ?? 15000;
  const controller = new AbortController();
  const seen = new Set<number>();
  let highest = options.lastEventId ?? 0;
  let closed = false;

  const setState = (s: StreamState) => {
    if (!closed || s === "ended") handlers.onState?.(s);
  };

  function remember(id: number) {
    seen.add(id);
    if (seen.size > MAX_REMEMBERED) {
      const oldest = seen.values().next().value;
      if (oldest !== undefined) seen.delete(oldest);
    }
  }

  async function connectOnce(): Promise<"ended" | "retry" | "stop"> {
    const headers: Record<string, string> = { Accept: "text/event-stream", ...authHeader() };
    if (highest > 0) headers["Last-Event-ID"] = String(highest);
    const res = await fetchImpl(`${API_BASE}/jobs/${jobId}/events`, {
      headers, signal: controller.signal, cache: "no-store",
    });
    if (!res.ok || !res.body) {
      let code = "http_error";
      let message = `Event stream failed (${res.status})`;
      try {
        const body = (await res.json()) as { error?: { code?: string; message?: string } };
        code = body.error?.code ?? code;
        message = body.error?.message ?? message;
      } catch {
        /* not JSON */
      }
      const err = new ApiError(res.status, code, message, null, res.headers.get("x-request-id"));
      handlers.onError?.(err);
      return [401, 403, 404, 400].includes(res.status) ? "stop" : "retry";
    }
    setState("connected");
    const parser = createSseParser();
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return "retry";                 // closed without stream.end
        for (const msg of parser.push(decoder.decode(value, { stream: true }))) {
          if (msg.event === "stream.end") {
            let status: string | null = null;
            try {
              status = (JSON.parse(msg.data) as { status?: string }).status ?? null;
            } catch {
              status = null;
            }
            handlers.onEnd?.(status);
            return "ended";
          }
          if (msg.id === null) continue;
          const id = Number(msg.id);
          if (!Number.isSafeInteger(id) || seen.has(id)) continue;
          let event: ResearchEvent;
          try {
            event = JSON.parse(msg.data) as ResearchEvent;
          } catch {
            continue;                             // malformed frame: skip, keep streaming
          }
          remember(id);
          highest = Math.max(highest, id);
          handlers.onEvent(event);
        }
        if (parser.takeComments() > 0) handlers.onHeartbeat?.();
      }
    } finally {
      reader.releaseLock();
    }
  }

  (async () => {
    let attempt = 0;
    setState("connecting");
    while (!closed) {
      let outcome: "ended" | "retry" | "stop";
      try {
        outcome = await connectOnce();
        attempt = 0;
      } catch (exc) {
        if (closed || (exc instanceof DOMException && exc.name === "AbortError")) return;
        outcome = "retry";
        attempt += 1;
      }
      if (closed) return;
      if (outcome === "ended") {
        setState("ended");
        return;
      }
      if (outcome === "stop") {
        setState("error");
        return;
      }
      setState("reconnecting");
      await sleep(Math.min(max, base * 2 ** Math.min(attempt, 4)));
      attempt += 1;
    }
  })();

  return {
    close() {
      closed = true;
      controller.abort();
    },
    lastEventId: () => highest,
  };
}
