// Server state (TanStack Query). The job detail/status endpoints are the authoritative
// current state; SSE events only trigger refetches (useJobEvents). Polling is a slow fallback
// while a run is live, so the UI never depends on the stream alone.

import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError } from "@/lib/api/client";
import { authApi, jobsApi, reportsApi } from "@/lib/api/endpoints";
import { statusMeta } from "@/lib/status";
import type { JobStatus, Uuid } from "@/types/api";

export const keys = {
  me: ["me"] as const,
  jobs: (params: object) => ["jobs", params] as const,
  jobsAll: ["jobs"] as const,
  job: (id: Uuid) => ["job", id] as const,
  status: (id: Uuid) => ["job", id, "status"] as const,
  tasks: (id: Uuid) => ["job", id, "tasks"] as const,
  plan: (id: Uuid) => ["job", id, "plan"] as const,
  jobReport: (id: Uuid) => ["job", id, "report"] as const,
  reports: (params: object) => ["reports", params] as const,
  report: (id: Uuid) => ["report", id] as const,
  revisions: (id: Uuid) => ["report", id, "revisions"] as const,
  revision: (id: Uuid, v: number) => ["report", id, "revision", v] as const,
  citations: (id: Uuid, v: number) => ["report", id, "citations", v] as const,
  review: (id: Uuid, v: number) => ["report", id, "review", v] as const,
  approval: (id: Uuid) => ["report", id, "approval"] as const,
};

const LIVE_POLL_MS = 8000;

function retry(count: number, error: unknown): boolean {
  if (error instanceof ApiError && error.status >= 400 && error.status < 500) return false;
  return count < 2;
}

export function useMe(enabled: boolean) {
  return useQuery({ queryKey: keys.me, queryFn: ({ signal }) => authApi.me({ signal }),
                    enabled, retry, staleTime: 60_000 });
}

export function useJobs(params: { limit?: number; offset?: number; status?: JobStatus } = {}) {
  return useQuery({
    queryKey: keys.jobs(params), queryFn: ({ signal }) => jobsApi.list(params, { signal }),
    retry, placeholderData: keepPreviousData,
    refetchInterval: (q) => (q.state.data?.items.some((j) => statusMeta(j.status).live)
      ? LIVE_POLL_MS : false),
  });
}

export function useJob(id: Uuid) {
  return useQuery({
    queryKey: keys.job(id), queryFn: ({ signal }) => jobsApi.get(id, { signal }), retry,
    refetchInterval: (q) => (q.state.data && (q.state.data.running
      || statusMeta(q.state.data.status).live) ? LIVE_POLL_MS : false),
  });
}

export function useJobStatus(id: Uuid) {
  return useQuery({
    queryKey: keys.status(id), queryFn: ({ signal }) => jobsApi.status(id, { signal }), retry,
    refetchInterval: (q) => (q.state.data && (q.state.data.running
      || statusMeta(q.state.data.status).live) ? LIVE_POLL_MS : false),
  });
}

export function useTasks(id: Uuid, enabled = true) {
  return useQuery({ queryKey: keys.tasks(id), queryFn: ({ signal }) => jobsApi.tasks(id, { signal }),
                    retry, enabled });
}

export function usePlan(id: Uuid, enabled: boolean) {
  return useQuery({ queryKey: keys.plan(id), queryFn: ({ signal }) => jobsApi.plan(id, { signal }),
                    retry, enabled });
}

export function useJobReport(id: Uuid, enabled: boolean) {
  return useQuery({ queryKey: keys.jobReport(id),
                    queryFn: ({ signal }) => jobsApi.report(id, { signal }), retry, enabled });
}

export function useReports(params: { limit?: number; offset?: number } = {}) {
  return useQuery({ queryKey: keys.reports(params),
                    queryFn: ({ signal }) => reportsApi.list(params, { signal }), retry,
                    placeholderData: keepPreviousData });
}

export function useReport(id: Uuid) {
  return useQuery({ queryKey: keys.report(id), queryFn: ({ signal }) => reportsApi.get(id, { signal }),
                    retry });
}

export function useRevisions(id: Uuid) {
  return useQuery({ queryKey: keys.revisions(id),
                    queryFn: ({ signal }) => reportsApi.revisions(id, { signal }), retry });
}

export function useRevision(id: Uuid, version: number | null) {
  return useQuery({ queryKey: keys.revision(id, version ?? 0),
                    queryFn: ({ signal }) => reportsApi.revision(id, version as number, { signal }),
                    retry, enabled: version !== null, staleTime: Infinity });
}

export function useCitations(id: Uuid, version: number | null) {
  return useQuery({ queryKey: keys.citations(id, version ?? 0),
                    queryFn: ({ signal }) => reportsApi.citations(id, version as number, { signal }),
                    retry, enabled: version !== null, staleTime: Infinity });
}

export function useReview(id: Uuid, version: number | null) {
  return useQuery({ queryKey: keys.review(id, version ?? 0),
                    queryFn: ({ signal }) => reportsApi.review(id, version as number, { signal }),
                    retry, enabled: version !== null });
}

export function useApproval(id: Uuid) {
  return useQuery({ queryKey: keys.approval(id),
                    queryFn: ({ signal }) => reportsApi.approval(id, { signal }), retry });
}

// ---------------------------------------------------------------- mutations

function useJobInvalidation() {
  const qc = useQueryClient();
  return (id: Uuid) => Promise.all([
    qc.invalidateQueries({ queryKey: keys.job(id) }),
    qc.invalidateQueries({ queryKey: keys.jobsAll }),
  ]);
}

export function useDecidePlan(id: Uuid) {
  const invalidate = useJobInvalidation();
  return useMutation({
    mutationFn: ({ approve, feedback }: { approve: boolean; feedback?: string }) =>
      (approve ? jobsApi.approve(id, feedback) : jobsApi.reject(id, feedback)),
    onSettled: () => invalidate(id),
  });
}

export function useResumeJob(id: Uuid) {
  const invalidate = useJobInvalidation();
  return useMutation({ mutationFn: () => jobsApi.resume(id), onSettled: () => invalidate(id) });
}

export function useCancelJob(id: Uuid) {
  const invalidate = useJobInvalidation();
  return useMutation({ mutationFn: () => jobsApi.cancel(id), onSettled: () => invalidate(id) });
}
