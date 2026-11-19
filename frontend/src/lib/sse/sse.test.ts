import { describe, expect, it, vi } from "vitest";

import { configureClient } from "@/lib/api/client";
import { createSseParser } from "@/lib/sse/parser";
import { subscribeJobEvents, type StreamState } from "@/lib/sse/stream";
import type { ResearchEvent } from "@/types/api";

describe("SSE parser", () => {
  it("parses id, event and multi-line data, and ignores comments", () => {
    const p = createSseParser();
    const out = p.push(": connected\n\nid: 7\nevent: agent.started\ndata: {\"a\":1,\ndata: \"b\":2}\n\n");
    expect(out).toEqual([{ id: "7", event: "agent.started", data: "{\"a\":1,\n\"b\":2}" }]);
    expect(p.takeComments()).toBe(1);
    expect(p.lastEventId()).toBe("7");
  });

  it("handles frames split across chunks and every line ending", () => {
    const p = createSseParser();
    expect(p.push("id: 1\r")).toEqual([]);                    // CR may be half of CRLF
    expect(p.push("\nevent: x\r\ndata: one\r\n")).toEqual([]);
    expect(p.push("\r\nid: 2\rdata: two\r\r\n")).toEqual([
      { id: "1", event: "x", data: "one" }, { id: "2", event: "message", data: "two" }]);
  });

  it("keeps the last id across messages without one and strips one leading space", () => {
    const p = createSseParser();
    const out = p.push("id: 5\ndata:  spaced\n\ndata: next\n\n");
    expect(out[0]!.data).toBe(" spaced");
    expect(out[1]).toEqual({ id: null, event: "message", data: "next" });
    expect(p.lastEventId()).toBe("5");
  });
});

function frame(e: Partial<ResearchEvent> & { id: number }): string {
  const data = { job_id: "j", type: "agent.started", agent: "planner",
                 created_at: "2026-01-01T00:00:00Z", payload: {}, ...e };
  return `id: ${e.id}\nevent: ${data.type}\ndata: ${JSON.stringify(data)}\n\n`;
}

function streamResponse(chunks: string[], { close = true } = {}): Response {
  const enc = new TextEncoder();
  const queue = [...chunks];
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {                       // deliver every chunk, then close or drop
      const next = queue.shift();
      if (next !== undefined) controller.enqueue(enc.encode(next));
      else if (close) controller.close();
      else controller.error(new TypeError("network down"));
    },
  });
  return new Response(body, { status: 200, headers: { "content-type": "text/event-stream" } });
}

async function settle(states: StreamState[], last: StreamState) {
  await vi.waitFor(() => expect(states[states.length - 1]).toBe(last));
}

describe("fetch-based SSE subscription", () => {
  it("sends the bearer token, de-duplicates by id and stops on stream.end", async () => {
    configureClient({ token: () => "tok", onUnauthorized: () => undefined });
    const fetchImpl = vi.fn(async () => streamResponse([
      ": connected\n\n", frame({ id: 1 }), frame({ id: 2, type: "agent.finished" }),
      frame({ id: 1 }), "event: stream.end\ndata: {\"status\":\"completed\"}\n\n"]));
    const events: number[] = [];
    const states: StreamState[] = [];
    let ended: string | null = null;
    subscribeJobEvents("job-1", { onEvent: (e) => events.push(e.id), onState: (s) => states.push(s),
                                  onEnd: (s) => { ended = s; } },
                       { fetchImpl: fetchImpl as unknown as typeof fetch });
    await settle(states, "ended");
    expect(events).toEqual([1, 2]);
    expect(ended).toBe("completed");
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/v1/jobs/job-1/events");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer tok");
    expect((init.headers as Record<string, string>)["Last-Event-ID"]).toBeUndefined();
  });

  it("reconnects after a dropped stream with Last-Event-ID and skips replayed ids", async () => {
    configureClient({ token: () => "tok", onUnauthorized: () => undefined });
    const responses = [
      streamResponse([frame({ id: 3 }), frame({ id: 4 })], { close: false }),   // network drop
      streamResponse([frame({ id: 4 }), frame({ id: 6 }), frame({ id: 5 }),        // replay + late
                      "event: stream.end\ndata: {\"status\":\"failed\"}\n\n"]),
    ];
    const fetchImpl = vi.fn(async () => responses.shift()!);
    const events: number[] = [];
    const states: StreamState[] = [];
    subscribeJobEvents("j", { onEvent: (e) => events.push(e.id), onState: (s) => states.push(s) },
                       { fetchImpl: fetchImpl as unknown as typeof fetch,
                         sleep: async () => undefined });
    await settle(states, "ended");
    expect(events).toEqual([3, 4, 6, 5]);                  // once each; arrival order kept
    expect(states).toContain("reconnecting");
    const second = fetchImpl.mock.calls[1] as unknown as [string, RequestInit];
    expect((second[1].headers as Record<string, string>)["Last-Event-ID"]).toBe("4");
  });

  it("resumes from a given id and does not retry a 404 or 401", async () => {
    for (const status of [404, 401]) {
      const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
        error: { code: status === 404 ? "not_found" : "unauthorized", message: "x", details: null } }),
        { status }));
      const states: StreamState[] = [];
      const errors: string[] = [];
      subscribeJobEvents("j", { onEvent: () => undefined, onState: (s) => states.push(s),
                                onError: (e) => errors.push(e.code) },
                         { fetchImpl: fetchImpl as unknown as typeof fetch, lastEventId: 9,
                           sleep: async () => undefined });
      await settle(states, "error");
      expect(fetchImpl).toHaveBeenCalledTimes(1);
      const init = (fetchImpl.mock.calls[0] as unknown as [string, RequestInit])[1];
      expect((init.headers as Record<string, string>)["Last-Event-ID"]).toBe("9");
      expect(errors).toEqual([status === 404 ? "not_found" : "unauthorized"]);
    }
  });

  it("close() aborts the request and emits nothing more", async () => {
    let signal: AbortSignal | undefined;
    const fetchImpl = vi.fn((_url: string, init: RequestInit) => {
      signal = init.signal ?? undefined;
      return new Promise<Response>(() => undefined);       // never resolves
    });
    const states: StreamState[] = [];
    const sub = subscribeJobEvents("j", { onEvent: () => undefined, onState: (s) => states.push(s) },
                                   { fetchImpl: fetchImpl as unknown as typeof fetch });
    await vi.waitFor(() => expect(fetchImpl).toHaveBeenCalled());
    sub.close();
    expect(signal?.aborted).toBe(true);
    expect(states).toEqual(["connecting"]);
  });
});
