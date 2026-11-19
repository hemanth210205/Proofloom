import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";

import { PageProvider } from "@/components/layout/pageContext";
import { ToastProvider } from "@/components/ui/overlay";
import { configureClient } from "@/lib/api/client";
import { sessionStore } from "@/stores/session";

export type Handler = (req: { method: string; url: string; body: unknown;
                              headers: Record<string, string> }) =>
  { status?: number; body?: unknown; headers?: Record<string, string> } | Response;

export interface FakeApi {
  calls: Array<{ method: string; url: string; body: unknown; headers: Record<string, string> }>;
}

/** Route fetch by "METHOD /path" (path relative to /api/v1, query string included). */
export function mockApi(routes: Record<string, Handler>): FakeApi {
  const api: FakeApi = { calls: [] };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = String(input).replace(/^\/api\/v1/, "");
    const method = (init.method ?? "GET").toUpperCase();
    const headers = Object.fromEntries(Object.entries((init.headers ?? {}) as Record<string, string>));
    const body = init.body ? JSON.parse(String(init.body)) : undefined;
    api.calls.push({ method, url, body, headers });
    const handler = routes[`${method} ${url}`] ?? routes[`${method} ${url.split("?")[0]}`];
    if (!handler) {
      return new Response(JSON.stringify({ error: { code: "not_found", message: "Not found",
                                                    details: null } }), { status: 404 });
    }
    const out = handler({ method, url, body, headers });
    if (out instanceof Response) return out;
    return new Response(out.body === undefined ? null : JSON.stringify(out.body),
                        { status: out.status ?? 200, headers: out.headers });
  }));
  return api;
}

export function signIn() {
  sessionStore.set({ token: "test-token", expiresAt: new Date(Date.now() + 3600_000).toISOString() });
  configureClient({ token: sessionStore.token, onUnauthorized: () => sessionStore.clear() });
}

export function renderApp(ui: ReactNode, { route = "/", path = "*" } = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 },
                                                 mutations: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ToastProvider>
        <PageProvider>
          <MemoryRouter initialEntries={[route]}>
            <Routes>
              <Route path={path} element={ui} />
              <Route path="*" element={<div data-testid="elsewhere" />} />
            </Routes>
          </MemoryRouter>
        </PageProvider>
      </ToastProvider>
    </QueryClientProvider>,
  );
}

export const now = () => new Date().toISOString();
