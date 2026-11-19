import { AlertOctagon, AlertTriangle, ArrowLeftRight, CheckCircle2, Info, Scale } from "lucide-react";

import { Badge, EmptyState } from "@/components/ui/primitives";
import { cx } from "@/lib/cx";
import { humanize } from "@/lib/format";
import { CONFLICT_CODES, SEVERITY_ORDER, severityTone } from "@/lib/status";
import type { Citation, Claim, FeedbackItem, FeedbackSide, Issue, Review } from "@/types/api";


const DISCLOSURE: Record<string, { label: string; text: string }> = {
  one_sided_conflict: {
    label: "One-sided",
    text: "The report states only one of the conflicting figures. This is major even if the "
      + "limitations mention it.",
  },
  undisclosed_conflict: {
    label: "Undisclosed",
    text: "Both figures are stated, but the report does not disclose that the sources disagree.",
  },
  acknowledged_conflict: {
    label: "Disclosed",
    text: "Both figures are stated and the disagreement is disclosed in the limitations.",
  },
};

const DECISION: Record<string, { label: string; tone: "ok" | "warn" | "bad" | "neutral" }> = {
  approve: { label: "Approve", tone: "ok" },
  revise: { label: "Revise", tone: "warn" },
  unresolved: { label: "Unresolved", tone: "bad" },
  retry_verification: { label: "Verification pending", tone: "neutral" },
};

const VERDICT_TONE: Record<string, "ok" | "warn" | "bad" | "neutral"> = {
  supported: "ok", partially_supported: "warn", conflicting: "bad", unsupported: "bad",
  unverified: "neutral",
};

function issueLabel(issue: Issue, claims: Map<string, Claim>): string {
  const claim = claims.get(issue.target);
  if (claim) return `“${claim.text}”`;
  if (issue.target.startsWith("RQ-")) return `Research question ${issue.target}`;
  if (issue.target.startsWith("binding")) return "Report inputs";
  if (issue.target.startsWith("section:")) return `Report ${issue.target.replace(/:/g, " ")}`;
  if (issue.target.startsWith("conflict:")) return "Between cited sources";
  if (issue.target.startsWith("evidence:")) return "A cited evidence record";
  return issue.target === "report" ? "Whole report" : issue.target;
}

function Side({ side, citations, onCite }: {
  side: FeedbackSide; citations: Map<string, Citation>; onCite: (ref: string) => void;
}) {
  const citation = side.ref ? citations.get(side.ref) : undefined;
  const period = side.period?.map((p) => p.replace(/^y/, "")).join(", ");
  const metric = [...side.stage, side.entity].filter(Boolean).join(" · ");
  return (
    <div className="min-w-0 flex-1 rounded-md border border-line bg-canvas/60 p-3">
      <p className="font-mono text-xl font-semibold text-ink">
        {side.value}{side.unit ? <span className="ml-1 text-sm text-muted">{side.unit}</span> : null}
      </p>
      <p className="mt-1 text-xs text-muted">
        {metric ? humanize(metric) : "Measured value"}
        {side.subjects.length > 0 && <> · {side.subjects.map(humanize).join(", ")}</>}
        {period && <> · {period}</>}
      </p>
      <div className="mt-2 flex items-center justify-between gap-2">
        {citation ? (
          <button type="button" onClick={() => onCite(citation.ref)}
                  className="truncate text-xs text-accent-strong hover:underline">
            {citation.title || citation.domain}
          </button>
        ) : <span className="truncate text-xs text-muted">{side.domain}</span>}
        <Badge tone={side.state === "stated" ? "ok" : side.state === "unknown" ? "warn" : "neutral"}>
          {side.state === "stated" ? "in report" : side.state === "unknown" ? "unclear" : "not stated"}
        </Badge>
      </div>
    </div>
  );
}

export function ConflictCard({ issue, feedback, citations, onCite }: {
  issue: Issue; feedback: FeedbackItem | undefined; citations: Map<string, Citation>;
  onCite: (ref: string) => void;
}) {
  const disclosure = DISCLOSURE[issue.code];
  const tone = severityTone(issue.severity);
  return (
    <article className={cx("rounded-md border p-3",
                           tone === "warn" ? "border-warn/30 bg-warn-soft"
                           : tone === "bad" ? "border-bad/30 bg-bad-soft" : "border-line bg-raised")}
             aria-label={`${disclosure?.label ?? humanize(issue.code)} conflict`}>
      <div className="flex items-center justify-between gap-2">
        <p className="flex items-center gap-1.5 text-sm font-medium text-ink">
          <Scale className="size-4 text-muted" />Conflicting measurements
        </p>
        <div className="flex gap-1.5">
          <Badge tone={tone}>{issue.severity}</Badge>
          {disclosure && <Badge tone={issue.code === "acknowledged_conflict" ? "ok" : "warn"}>
            {disclosure.label}</Badge>}
        </div>
      </div>
      {feedback && feedback.sides.length === 2 ? (
        <div className="mt-3 flex flex-col items-stretch gap-2 sm:flex-row sm:items-center">
          <Side side={feedback.sides[0]!} citations={citations} onCite={onCite} />
          <ArrowLeftRight className="mx-auto size-4 shrink-0 text-muted" aria-label="versus" />
          <Side side={feedback.sides[1]!} citations={citations} onCite={onCite} />
        </div>
      ) : (
        <p className="mt-2 text-xs text-muted">
          The Critic found sources that disagree on a figure; this review does not list the
          individual values for this conflict.
        </p>
      )}
      {disclosure && <p className="mt-2 text-xs text-ink-soft">{disclosure.text}</p>}
      {feedback?.action === "disclose_in_limitations" && (
        <p className="mt-1 text-xs text-muted">Next revision: disclose both figures in the limitations.</p>
      )}
      {(feedback?.action === "human_review" || feedback?.action === "state_both_sides_or_human_review") && (
        <p className="mt-1 text-xs text-muted">Needs a person to decide which figure the report should state.</p>
      )}
    </article>
  );
}

const SEV_ICON = { critical: AlertOctagon, major: AlertTriangle, minor: Info };

export function CriticPanel({ review, claims, citations, onCite }: {
  review: Review | undefined; claims: Claim[]; citations: Citation[];
  onCite: (ref: string) => void;
}) {
  if (!review || !review.reviewed) {
    return <EmptyState title="Not reviewed yet">The Critic has not reviewed this revision.</EmptyState>;
  }
  const byRef = new Map(citations.map((c) => [c.ref, c]));
  const refOfEvidence = new Map(citations.map((c) => [c.evidence_id, c.ref]));
  const claimMap = new Map(claims.map((c) => [c.id, c]));
  const conflicts = review.issues.filter((i) => (CONFLICT_CODES as readonly string[]).includes(i.code));
  const others = review.issues.filter((i) => !(CONFLICT_CODES as readonly string[]).includes(i.code));
  const feedbackByTarget = new Map(review.feedback.map((f) => [f.target, f]));
  const decision = DECISION[review.decision ?? ""] ?? { label: humanize(review.decision), tone: "neutral" as const };
  const flagged = claims.filter((c) => (review.verdicts[c.id] ?? c.verification_status) !== "supported");

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-md border border-line bg-raised p-3">
          <p className="label">Decision</p>
          <p className="mt-1"><Badge tone={decision.tone}>{decision.label}</Badge></p>
          {review.reason && <p className="mt-1.5 text-xs text-muted">{humanize(review.reason)}</p>}
        </div>
        <div className="rounded-md border border-line bg-raised p-3">
          <p className="label">Score</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-ink">{review.score ?? "—"}
            <span className="text-sm text-muted">/100</span></p>
        </div>
      </div>
      {review.coverage_status && (
        <p className={cx("rounded-md border px-3 py-2 text-xs",
                         review.coverage_status === "partial" ? "border-warn/30 bg-warn-soft text-warn"
                                                              : "border-line text-muted")}>
          {review.coverage_status === "complete" && "Conflict check: every stated figure could be compared."}
          {review.coverage_status === "partial" && "Conflict check was partial: some figures could not be "
            + "compared, so no conflict found is not proof that the sources agree."}
          {review.coverage_status === "not_applicable" && "Conflict check: no comparable figures in this report."}
        </p>
      )}

      <section aria-labelledby="h-conflicts">
        <h3 id="h-conflicts" className="label mb-2">Conflicts ({conflicts.length})</h3>
        {conflicts.length === 0 ? (
          <p className="flex items-center gap-1.5 text-xs text-muted">
            <CheckCircle2 className="size-3.5 text-ok" />No conflicting figures detected.</p>
        ) : (
          <div className="space-y-2">
            {conflicts.map((i) => <ConflictCard key={i.id} issue={i}
                                                feedback={feedbackByTarget.get(i.target)}
                                                citations={byRef} onCite={onCite} />)}
          </div>
        )}
      </section>

      <section aria-labelledby="h-issues">
        <h3 id="h-issues" className="label mb-2">Issues ({others.length})</h3>
        {others.length === 0 && <p className="text-xs text-muted">No other issues.</p>}
        {SEVERITY_ORDER.map((sev) => {
          const group = others.filter((i) => i.severity === sev);
          if (group.length === 0) return null;
          const Icon = SEV_ICON[sev];
          return (
            <div key={sev} className="mb-3">
              <p className={cx("mb-1.5 flex items-center gap-1.5 text-xs font-medium",
                               sev === "critical" ? "text-bad" : sev === "major" ? "text-warn" : "text-info")}>
                <Icon className="size-3.5" />{humanize(sev)} ({group.length})
              </p>
              <ul className="space-y-1.5">
                {group.map((i) => (
                  <li key={i.id} className="rounded-md border border-line px-3 py-2">
                    <p className="text-sm text-ink">{humanize(i.code)}</p>
                    <p className="mt-0.5 line-clamp-2 text-xs text-muted">{issueLabel(i, claimMap)}</p>
                    {i.infrastructure && <p className="mt-0.5 text-xs text-warn">
                      Caused by an unavailable model, not by the content.</p>}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </section>

      <section aria-labelledby="h-claims">
        <h3 id="h-claims" className="label mb-2">Claim findings</h3>
        {flagged.length === 0 ? (
          <p className="text-xs text-muted">Every claim is supported by its cited evidence.</p>
        ) : (
          <ul className="space-y-1.5">
            {flagged.map((c) => {
              const verdict = review.verdicts[c.id] ?? c.verification_status;
              return (
                <li key={c.id} className="rounded-md border border-line px-3 py-2">
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-sm text-ink-soft">{c.text}</p>
                    <Badge tone={VERDICT_TONE[verdict] ?? "neutral"}>{humanize(verdict)}</Badge>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-1">
                    {c.evidence_ids.map((e) => {
                      const ref = refOfEvidence.get(e);
                      return ref ? (
                        <button key={e} type="button" onClick={() => onCite(ref)}
                                className="rounded-xs border border-accent/40 px-1 font-mono text-2xs
                                           text-accent-strong hover:border-accent">{ref}</button>
                      ) : null;
                    })}
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}
