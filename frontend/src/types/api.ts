// Types mirroring the backend contract (backend/proofloom/schemas/research.py, auth.py and
// docs/frontend-api-contract.md). Keep them in sync with the server; never add fields the
// server does not send.

export type Uuid = string;
export type IsoDate = string;

export interface ApiErrorBody {
  error: { code: string; message: string; details: unknown };
}

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

// ---------------------------------------------------------------- auth

export interface User {
  id: Uuid;
  email: string;
  display_name: string | null;
  is_active: boolean;
  created_at: IsoDate;
  last_login_at: IsoDate | null;
}

export interface TokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_at: IsoDate;
}

export interface AuthProvidersResponse {
  google_client_id: string | null;
}

export interface LlmKeyStatus {
  configured: boolean;
  provider: "gemini" | null;
  model: string | null;
  key_hint: string | null;
}

// ---------------------------------------------------------------- jobs

export type JobStatus =
  | "queued"
  | "planning"
  | "awaiting_approval"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

export interface JobError {
  code: string;
  retryable: boolean | null;
}

export interface JobSummary {
  id: Uuid;
  topic: string;
  status: JobStatus;
  created_at: IsoDate;
  updated_at: IsoDate;
  started_at: IsoDate | null;
  completed_at: IsoDate | null;
  error: JobError | null;
  report_id: Uuid | null;
  report_version: number | null;
}

export interface JobDetail extends JobSummary {
  description: string | null;
  plan_attempts: number;
  has_plan: boolean;
  running: boolean;
}

export interface TaskProgress {
  pending: number;
  running: number;
  completed: number;
  failed: number;
  skipped: number;
}

export type ApprovalStatus = "pending" | "approved" | "rejected" | "superseded";

export interface ApprovalInfo {
  id: Uuid;
  status: ApprovalStatus;
  plan_attempt: number | null;
  created_at: IsoDate;
  decided_at: IsoDate | null;
}

export interface ApprovalState {
  approved: boolean;
  reason: string | null;
  current_version: number | null;
  approved_version: number | null;
}

export interface JobStatusResponse {
  job_id: Uuid;
  status: JobStatus;
  running: boolean;
  error: JobError | null;
  plan_attempts: number;
  approval: ApprovalInfo | null;
  tasks: TaskProgress;
  report_id: Uuid | null;
  report_version: number | null;
  report_approval: ApprovalState | null;
  last_event_id: number | null;
}

export interface TaskSourceInfo {
  url: string;
  status: string;
  reason: string | null;
  search_rank: number | null;
  evidence_count: number | null;
}

export interface TaskInfo {
  id: Uuid;
  question_key: string;
  question: string;
  iteration: number;
  status: string;
  error_reason?: string | null;
  sources: TaskSourceInfo[];
}

export interface PlanQuestion {
  key: string;
  question: string;
  queries: string[];
}

export interface PlanResponse {
  job_id: Uuid;
  attempt: number;
  prompt_version: string | null;
  questions: PlanQuestion[];
}

export interface PlanDecisionResponse {
  approval: ApprovalInfo;
  job: JobDetail;
}

// ---------------------------------------------------------------- reports

export interface Sentence {
  text: string;
  refs: string[];
}

export interface ReportSection {
  heading: string;
  paragraphs: Sentence[][];
}

export interface Claim {
  id: Uuid;
  section: string | null;
  text: string;
  verification_status: string;
  confidence: number | null;
  evidence_ids: Uuid[];
}

export interface RevisionDetail {
  report_id: Uuid;
  version: number;
  created_at: IsoDate;
  title: string;
  summary: Sentence[][];
  sections: ReportSection[];
  limitations: string[];
  open_questions: string[];
  markdown: string | null;
  claims: Claim[];
  critic_score: number | null;
}

export interface ReportSummary {
  id: Uuid;
  job_id: Uuid;
  title: string;
  topic: string;
  current_version: number;
  created_at: IsoDate;
  updated_at: IsoDate;
  approval: ApprovalState;
}

export interface ReportDetail extends ReportSummary {
  revisions: number;
  current_revision: RevisionDetail;
}

export interface RevisionSummary {
  version: number;
  created_at: IsoDate;
  critic_score: number | null;
  decision: string | null;
  final: boolean | null;
  issue_counts: Record<string, number>;
}

export interface Citation {
  ref: string;
  evidence_id: Uuid;
  task_id: Uuid;
  source_id: Uuid;
  url: string;
  title: string | null;
  domain: string;
  publication_date: string | null;
  retrieved_at: string | null;
  provenance: string;
  passage: string | null;
  passage_hash: string;
  integrity: "ok" | "mismatch" | "missing";
}

export interface Issue {
  id: string;
  code: string;
  severity: "critical" | "major" | "minor" | string;
  target: string;
  first_seen_version: number;
  infrastructure: boolean;
}

export interface FeedbackSide {
  evidence_id: Uuid;
  task_id: Uuid;
  ref: string | null;
  domain: string;
  value: string;
  unit: string | null;
  stat: string[];
  stage: string[];
  entity: string | null;
  descriptor: string[];
  subjects: string[];
  period: string[] | null;
  state: "stated" | "unknown" | "absent" | string;
  claim_ids: Uuid[];
  sections: string[];
}

export interface FeedbackItem {
  code: string;
  severity: string;
  target: string;
  action: string;
  sides: FeedbackSide[];
}

export interface Review {
  version: number;
  reviewed: boolean;
  decision: string | null;
  reason: string | null;
  final: boolean | null;
  critic_attempt: number | null;
  score: number | null;
  metrics: Record<string, unknown> | null;
  issues: Issue[];
  conflict_coverage: Record<string, number>;
  coverage_status: string | null;
  feedback: FeedbackItem[];
  verdicts: Record<string, string>;
}

// ---------------------------------------------------------------- events

export interface ResearchEvent {
  id: number;
  job_id: Uuid;
  type: string;
  agent: string | null;
  created_at: IsoDate;
  payload: Record<string, unknown>;
}
