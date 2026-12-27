import { ExternalLink } from "lucide-react";
import { Fragment } from "react";

import { cx } from "@/lib/cx";
import { chapterTitle, citationOrder, isQuestionHeading, reportStats } from "@/lib/report";
import type { Citation, RevisionDetail, Sentence } from "@/types/api";

/** A citation token. Resolves ONLY against the revision's immutable citation snapshot. */
function CitationRef({ token, index, citation, active, onOpen }: {
  token: string; index: number | null; citation: Citation | undefined; active: boolean;
  onOpen: (ref: string) => void;
}) {
  if (!citation) {
    return (
      <sup className="ml-0.5 font-mono text-2xs text-bad" title="Citation not in snapshot">
        [?{token}]
      </sup>
    );
  }
  return (
    <button
      type="button"
      onClick={() => onOpen(token)}
      aria-pressed={active}
      aria-label={`Citation ${index ?? token}: ${citation.title ?? citation.domain}`}
      className={cx(
        "mx-0.5 inline-flex -translate-y-1 items-center rounded-xs border px-1 font-mono text-2xs leading-4 transition-colors",
        active
          ? "border-accent bg-accent text-canvas"
          : "border-accent/40 bg-accent-soft text-accent-strong hover:border-accent",
      )}
    >
      {index ?? token}
    </button>
  );
}

function Paragraphs({ paragraphs, citations, order, active, onCite }: {
  paragraphs: Sentence[][]; citations: Map<string, Citation>; order: Map<string, number>;
  active: string | null; onCite: (ref: string) => void;
}) {
  return (
    <>
      {paragraphs.map((p, i) => (
        <p key={i} className="mb-4">
          {p.map((s, j) => (
            <Fragment key={j}>
              {s.text}
              {s.refs.map((r) => (
                <CitationRef
                  key={r}
                  token={r}
                  index={order.get(r) ?? null}
                  citation={citations.get(r)}
                  active={active === r}
                  onOpen={onCite}
                />
              ))}
              {j < p.length - 1 ? " " : ""}
            </Fragment>
          ))}
        </p>
      ))}
    </>
  );
}

export function ReportContent({ revision, citations, active, onCite }: {
  revision: RevisionDetail; citations: Citation[]; active: string | null;
  onCite: (ref: string) => void;
}) {
  const byRef = new Map(citations.map((c) => [c.ref, c]));
  const byEvidence = new Map(citations.map((c) => [c.evidence_id, c]));
  const order = citationOrder(revision);
  const stats = reportStats(revision, citations);

  return (
    <article className="prose-report mx-auto max-w-[74ch] space-y-10 pb-12">
      {/* Executive Summary */}
      {revision.summary.length > 0 && (
        <section id="summary" aria-labelledby="h-summary" className="scroll-mt-20">
          <p className="label mb-1">Section I</p>
          <h2 id="h-summary" className="!mt-0 border-b border-line pb-2">Executive summary</h2>
          <Paragraphs
            paragraphs={revision.summary}
            citations={byRef}
            order={order}
            active={active}
            onCite={onCite}
          />
        </section>
      )}

      {/* Research Methodology (strictly derived from real snapshot metrics) */}
      <section id="methodology" aria-labelledby="h-method" className="scroll-mt-20">
        <p className="label mb-1">Section II</p>
        <h2 id="h-method" className="!mt-0 border-b border-line pb-2">Research methodology</h2>
        <p className="font-sans text-[14.5px] leading-relaxed text-ink-soft">
          Findings were synthesized from immutable web source snapshots collected against the approved
          research plan. Passages were hash-verified prior to drafting, and each factual statement was
          checked by the Critic against its cited evidence.
        </p>
        <div className="mt-4 grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line font-sans sm:grid-cols-4">
          {[
            { label: "Sources frozen", value: stats.uniqueSources },
            { label: "Domains", value: stats.uniqueDomains },
            { label: "Passages intact", value: stats.hashVerified },
            { label: "Claims verified", value: `${stats.supported}/${stats.totalClaims}` },
          ].map((m) => (
            <div key={m.label} className="bg-surface px-4 py-3">
              <span className="block font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                {m.label}
              </span>
              <span className="mt-1 block font-serif text-xl font-medium text-ink">{m.value}</span>
            </div>
          ))}
        </div>
      </section>

      {/* Main Thematic Chapters */}
      <div className="space-y-8">
        {revision.sections.map((section, i) => {
          const num = i + 1;
          const displayHeading = chapterTitle(section.heading, num);
          const derivedFromQuestion = isQuestionHeading(section.heading);
          return (
            <section
              key={section.heading}
              id={`section-${num}`}
              aria-labelledby={`h-s${num}`}
              className="scroll-mt-20"
            >
              <h2 id={`h-s${num}`} className="!mt-0 border-b border-line pb-2">
                <span className="mr-2 font-mono text-sm text-accent">{num}.</span>
                {displayHeading}
              </h2>
              {derivedFromQuestion && (
                <p className="mb-3 font-sans text-xs italic text-faint">
                  Research objective: {section.heading}
                </p>
              )}
              {section.paragraphs.length === 0 ? (
                <p className="font-sans text-sm italic text-muted">
                  The evidence gathered did not answer this question; it is listed under open questions.
                </p>
              ) : (
                <Paragraphs
                  paragraphs={section.paragraphs}
                  citations={byRef}
                  order={order}
                  active={active}
                  onCite={onCite}
                />
              )}
            </section>
          );
        })}
      </div>

      {/* Evidence Matrix & Visual Verification Chart */}
      {revision.claims.length > 0 && (
        <section id="evidence-matrix" aria-labelledby="h-matrix" className="scroll-mt-20 font-sans">
          <p className="label mb-1">Analysis</p>
          <h2 id="h-matrix" className="!mt-0 border-b border-line pb-2">Comparative evidence matrix</h2>

          {/* Real proportional verification chart (Figure 1) */}
          <figure className="my-5 rounded-[16px] border border-line bg-surface p-5 shadow-panel">
            <svg viewBox="0 0 520 120" className="h-auto w-full max-w-xl" role="img" aria-label="Claim verification distribution">
              {[
                { label: "Supported", count: stats.supported, color: "#1f6e4c" },
                { label: "Partial", count: stats.partial, color: "#b58428" },
                { label: "Conflicting", count: stats.conflicting, color: "#b43c37" },
                { label: "Unverified", count: stats.unverified + stats.unsupported, color: "#969086" },
              ].map((b, idx) => {
                const y = 8 + idx * 28;
                const w = Math.round((b.count / Math.max(1, stats.totalClaims)) * 310);
                return (
                  <g key={b.label}>
                    <text x="0" y={y + 12} fontSize="11" fill="#444039">{b.label}</text>
                    <rect x="92" y={y} width="310" height="14" rx="3" fill="#ece9e1" />
                    <rect x="92" y={y} width={w} height="14" rx="3" fill={b.color} />
                    <text x="414" y={y + 12} fontSize="11" fill="#181613" fontFamily="JetBrains Mono, monospace">
                      {b.count} ({Math.round((b.count / Math.max(1, stats.totalClaims)) * 100)}%)
                    </text>
                  </g>
                );
              })}
            </svg>
            <figcaption className="mt-2 text-xs text-muted">
              <strong className="text-ink-soft">Figure 1.</strong> Verification breakdown across {stats.totalClaims} extracted claims.
            </figcaption>
          </figure>

          <div className="overflow-x-auto rounded-lg border border-line">
            <table className="w-full min-w-[540px] text-left text-[13px]">
              <thead>
                <tr className="border-b border-line bg-surface font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                  <th className="px-3.5 py-2.5 font-medium">Claim</th>
                  <th className="px-3.5 py-2.5 font-medium">Status</th>
                  <th className="px-3.5 py-2.5 font-medium">Sources</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/60">
                {revision.claims.map((cl) => {
                  const domains = [
                    ...new Set(
                      cl.evidence_ids
                        .map((eid) => byEvidence.get(eid)?.domain)
                        .filter((d): d is string => Boolean(d)),
                    ),
                  ].join(", ");
                  const color =
                    cl.verification_status === "supported"
                      ? "text-ok"
                      : cl.verification_status === "partially_supported"
                        ? "text-warn"
                        : cl.verification_status === "conflicting" || cl.verification_status === "unsupported"
                          ? "text-bad"
                          : "text-muted";
                  return (
                    <tr key={cl.id} className="align-top hover:bg-surface/60">
                      <td className="px-3.5 py-2.5 text-ink-soft">{cl.text}</td>
                      <td className={cx("whitespace-nowrap px-3.5 py-2.5 text-xs font-medium capitalize", color)}>
                        {cl.verification_status.replace(/_/g, " ")}
                      </td>
                      <td className="px-3.5 py-2.5 font-mono text-xs text-muted">{domains || "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {revision.limitations.length > 0 && (
        <section id="limitations" aria-labelledby="h-lim" className="scroll-mt-20">
          <h2 id="h-lim" className="!mt-0 border-b border-line pb-2">Limitations</h2>
          <ul className="list-disc space-y-2 pl-5">
            {revision.limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </section>
      )}

      {revision.open_questions.length > 0 && (
        <section id="open-questions" aria-labelledby="h-oq" className="scroll-mt-20">
          <h2 id="h-oq" className="!mt-0 border-b border-line pb-2">Open questions</h2>
          <ul className="list-disc space-y-2 pl-5">
            {revision.open_questions.map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Complete Bibliography */}
      {citations.length > 0 && (
        <section id="references" aria-labelledby="h-refs" className="scroll-mt-20 font-sans">
          <p className="label mb-1">Sources</p>
          <h2 id="h-refs" className="!mt-0 border-b border-line pb-2">References &amp; bibliography</h2>
          <ol className="space-y-3 pl-5 text-[13.5px] leading-relaxed text-ink-soft list-decimal marker:font-mono marker:text-xs marker:text-accent">
            {[...order.entries()].map(([ref, num]) => {
              const c = byRef.get(ref);
              if (!c) return null;
              return (
                <li key={ref} id={`bib-${num}`} className="pl-1">
                  <button
                    type="button"
                    onClick={() => onCite(ref)}
                    className="text-left font-medium text-ink transition-colors hover:text-accent-strong"
                  >
                    {c.title || c.domain}
                  </button>
                  <span className="text-muted"> — {c.domain}</span>
                  <div className="mt-0.5 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[11px] text-faint">
                    <a
                      href={c.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex items-center gap-1 text-accent transition-colors hover:text-accent-strong"
                    >
                      Open source
                      <ExternalLink className="size-3" />
                    </a>
                    {c.retrieved_at && <span>Accessed {c.retrieved_at.slice(0, 10)}</span>}
                    <span>Integrity: {c.integrity}</span>
                  </div>
                </li>
              );
            })}
          </ol>
        </section>
      )}
    </article>
  );
}
