// Every backend endpoint the app uses, typed (docs/frontend-api-contract.md). Components and
// hooks call these, never raw paths.

import { api } from "@/lib/api/client";
import type {
  ApprovalInfo,
  ApprovalState,
  AuthProvidersResponse,
  Citation,
  JobDetail,
  JobStatus,
  JobStatusResponse,
  JobSummary,
  LlmKeyStatus,
  Page,
  PlanDecisionResponse,
  PlanResponse,
  ReportDetail,
  ReportSummary,
  Review,
  RevisionDetail,
  RevisionSummary,
  TaskInfo,
  TokenResponse,
  User,
  Uuid,
} from "@/types/api";

type Signal = { signal?: AbortSignal };

function query(params: Record<string, string | number | undefined>): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined) q.set(k, String(v));
  const s = q.toString();
  return s ? `?${s}` : "";
}

export const authApi = {
  register: (email: string, password: string, displayName?: string) =>
    api.post<User>("/auth/register",
                   { email, password, display_name: displayName || null }, { auth: false }),
  login: (email: string, password: string) =>
    api.post<TokenResponse>("/auth/login", { email, password }, { auth: false }),
  providers: (o: Signal = {}) =>
    api.get<AuthProvidersResponse>("/auth/providers", { ...o, auth: false }),
  googleLogin: (credential: string) =>
    api.post<TokenResponse>("/auth/google", { credential }, { auth: false }),
  getLlmKey: (o: Signal = {}) => api.get<LlmKeyStatus>("/auth/llm-key", o),
  saveLlmKey: (apiKey: string, model: string) =>
    api.put<LlmKeyStatus>("/auth/llm-key", { api_key: apiKey, model }),
  deleteLlmKey: () => api.del<void>("/auth/llm-key"),
  me: (o: Signal = {}) => api.get<User>("/auth/me", o),
};

export const jobsApi = {
  list: (params: { limit?: number; offset?: number; status?: JobStatus } = {}, o: Signal = {}) =>
    api.get<Page<JobSummary>>(`/jobs${query(params)}`, o),
  create: (body: { topic: string; description?: string | null; start?: boolean },
           idempotencyKey: string) =>
    api.post<JobDetail>("/jobs", body, { headers: { "Idempotency-Key": idempotencyKey } }),
  get: (id: Uuid, o: Signal = {}) => api.get<JobDetail>(`/jobs/${id}`, o),
  status: (id: Uuid, o: Signal = {}) => api.get<JobStatusResponse>(`/jobs/${id}/status`, o),
  tasks: (id: Uuid, o: Signal = {}) => api.get<TaskInfo[]>(`/jobs/${id}/tasks`, o),
  plan: (id: Uuid, o: Signal = {}) => api.get<PlanResponse>(`/jobs/${id}/plan`, o),
  approval: (id: Uuid, o: Signal = {}) => api.get<ApprovalInfo>(`/jobs/${id}/approval`, o),
  approve: (id: Uuid, feedback?: string) =>
    api.post<PlanDecisionResponse>(`/jobs/${id}/plan/approve`, { feedback: feedback || null }),
  reject: (id: Uuid, feedback?: string) =>
    api.post<PlanDecisionResponse>(`/jobs/${id}/plan/reject`, { feedback: feedback || null }),
  resume: (id: Uuid) => api.post<JobDetail>(`/jobs/${id}/resume`),
  cancel: (id: Uuid) => api.post<JobDetail>(`/jobs/${id}/cancel`),
  report: (id: Uuid, o: Signal = {}) => api.get<ReportDetail>(`/jobs/${id}/report`, o),
};

export const reportsApi = {
  list: (params: { limit?: number; offset?: number } = {}, o: Signal = {}) =>
    api.get<Page<ReportSummary>>(`/reports${query(params)}`, o),
  get: (id: Uuid, o: Signal = {}) => api.get<ReportDetail>(`/reports/${id}`, o),
  approval: (id: Uuid, o: Signal = {}) => api.get<ApprovalState>(`/reports/${id}/approval`, o),
  revisions: (id: Uuid, o: Signal = {}) =>
    api.get<RevisionSummary[]>(`/reports/${id}/revisions`, o),
  revision: (id: Uuid, version: number, o: Signal = {}) =>
    api.get<RevisionDetail>(`/reports/${id}/revisions/${version}`, o),
  citations: (id: Uuid, version: number, o: Signal = {}) =>
    api.get<Citation[]>(`/reports/${id}/revisions/${version}/citations`, o),
  review: (id: Uuid, version: number, o: Signal = {}) =>
    api.get<Review>(`/reports/${id}/revisions/${version}/review`, o),
};
