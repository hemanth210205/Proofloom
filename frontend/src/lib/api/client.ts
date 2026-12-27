// The one HTTP client of the app: base URL from the environment, bearer token, JSON in/out,
// the backend's error envelope mapped to ApiError, request cancellation (AbortSignal) and a
// central 401 hook (session expiry → logout). Components never call fetch directly.

import type { ApiErrorBody } from "@/types/api";

export const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly reason: string | null;
  readonly details: unknown;
  readonly requestId: string | null;

  constructor(status: number, code: string, message: string, details: unknown,
              requestId: string | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
    this.requestId = requestId;
    const reason = (details as { reason?: unknown } | null)?.reason;
    this.reason = typeof reason === "string" ? reason : null;
  }

  get isNetwork(): boolean {
    return this.status === 0;
  }
}

type TokenSource = () => string | null;

let tokenSource: TokenSource = () => null;
let onUnauthorized: () => void = () => undefined;

export function configureClient(options: { token: TokenSource; onUnauthorized: () => void }) {
  tokenSource = options.token;
  onUnauthorized = options.onUnauthorized;
}

export function authHeader(): Record<string, string> {
  const token = tokenSource();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export interface RequestOptions {
  body?: unknown;
  signal?: AbortSignal;
  headers?: Record<string, string>;
  auth?: boolean;
}

async function parseError(res: Response): Promise<ApiError> {
  const requestId = res.headers.get("x-request-id");
  let body: ApiErrorBody | null = null;
  try {
    body = (await res.json()) as ApiErrorBody;
  } catch {
    body = null;
  }
  const err = body?.error;
  if (err && typeof err.code === "string") {
    return new ApiError(res.status, err.code, err.message || "Request failed", err.details,
                        requestId);
  }
  return new ApiError(res.status, "http_error", `Request failed (${res.status})`, null,
                      requestId);
}

export async function request<T>(method: string, path: string,
                                 options: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json", ...options.headers };
  if (options.auth !== false) Object.assign(headers, authHeader());
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method, headers, signal: options.signal,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    });
  } catch (exc) {
    if (exc instanceof DOMException && exc.name === "AbortError") throw exc;
    throw new ApiError(0, "network_error",
                       "The server could not be reached. Check your connection.", null, null);
  }
  if (!res.ok) {
    const err = await parseError(res);
    if (res.status === 401 && options.auth !== false) onUnauthorized();
    throw err;
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string, options?: RequestOptions) => request<T>("GET", path, options),
  post: <T>(path: string, body?: unknown, options?: RequestOptions) =>
    request<T>("POST", path, { ...options, body: body ?? {} }),
  put: <T>(path: string, body?: unknown, options?: RequestOptions) =>
    request<T>("PUT", path, { ...options, body: body ?? {} }),
  del: <T>(path: string, options?: RequestOptions) => request<T>("DELETE", path, options),
};

/** A short, human message for any error (never a stack trace). */
export function describeError(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof Error && error.name === "AbortError") return "The request was cancelled.";
  return "Something went wrong. Please try again.";
}
