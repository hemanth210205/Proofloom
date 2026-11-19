import { describe, expect, it, vi } from "vitest";

import { ApiError, configureClient, describeError, request } from "@/lib/api/client";
import { jobsApi } from "@/lib/api/endpoints";
import { mockApi } from "@/test/utils";

describe("API client", () => {
  it("adds the bearer token and JSON body, and returns parsed JSON", async () => {
    configureClient({ token: () => "abc", onUnauthorized: () => undefined });
    const api = mockApi({ "POST /jobs": () => ({ status: 201, body: { id: "j1" } }) });
    const job = await jobsApi.create({ topic: "Solar" }, "key-1");
    expect(job).toEqual({ id: "j1" });
    const call = api.calls[0]!;
    expect(call.headers.Authorization).toBe("Bearer abc");
    expect(call.headers["Idempotency-Key"]).toBe("key-1");
    expect(call.headers["Content-Type"]).toBe("application/json");
    expect(call.body).toEqual({ topic: "Solar" });
  });

  it("maps the error envelope, including details.reason", async () => {
    configureClient({ token: () => "abc", onUnauthorized: () => undefined });
    mockApi({ "POST /jobs/x/resume": () => ({ status: 409, headers: { "x-request-id": "rq" },
      body: { error: { code: "invalid_job_state", message: "A run is in progress.",
                       details: { reason: "job_running" } } } }) });
    const err = await jobsApi.resume("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 409, code: "invalid_job_state", reason: "job_running",
                                requestId: "rq", message: "A run is in progress." });
  });

  it("signals 401 once so the session can end, but not for login itself", async () => {
    const onUnauthorized = vi.fn();
    configureClient({ token: () => "expired", onUnauthorized });
    mockApi({
      "GET /auth/me": () => ({ status: 401, body: { error: { code: "unauthorized",
                                                              message: "Not authenticated", details: null } } }),
      "POST /auth/login": () => ({ status: 401, body: { error: { code: "unauthorized",
                                                                  message: "Bad credentials", details: null } } }),
    });
    await expect(request("GET", "/auth/me")).rejects.toMatchObject({ status: 401 });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
    await expect(request("POST", "/auth/login", { auth: false, body: {} }))
      .rejects.toMatchObject({ status: 401 });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it("turns a network failure into a friendly error and keeps aborts as aborts", async () => {
    configureClient({ token: () => null, onUnauthorized: () => undefined });
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const err = await request("GET", "/jobs").catch((e: unknown) => e) as ApiError;
    expect(err.isNetwork).toBe(true);
    expect(describeError(err)).toMatch(/could not be reached/);
    vi.stubGlobal("fetch", vi.fn(async () => { throw new DOMException("aborted", "AbortError"); }));
    await expect(request("GET", "/jobs")).rejects.toMatchObject({ name: "AbortError" });
  });

  it("never sends a token when none exists", async () => {
    configureClient({ token: () => null, onUnauthorized: () => undefined });
    const api = mockApi({ "GET /jobs": () => ({ body: { items: [], total: 0, limit: 20, offset: 0 } }) });
    await jobsApi.list();
    expect(api.calls[0]!.headers.Authorization).toBeUndefined();
  });
});
