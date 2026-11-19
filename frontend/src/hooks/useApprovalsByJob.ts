import { useMemo } from "react";

import { useReports } from "@/hooks/queries";
import type { ApprovalState } from "@/types/api";

/** job id → the authoritative approval state of its report (from GET /reports). */
export function useApprovalsByJob(): Map<string, ApprovalState> {
  const reports = useReports({ limit: 100 });
  return useMemo(() => new Map((reports.data?.items ?? []).map((r) => [r.job_id, r.approval])),
                 [reports.data]);
}
