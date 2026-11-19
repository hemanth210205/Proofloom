import { Fragment } from "react";

import { cx } from "@/lib/cx";
import { citationOrder } from "@/lib/report";
import type { Citation, RevisionDetail, Sentence } from "@/types/api";

/** A citation token. It resolves ONLY against the revision's citation snapshot: an unknown
 *  ref is shown as unresolved and is never linked to a guessed source. */
function CitationRef({ token, index, citation, active, onOpen }: {
  token: string; index: number | null; citation: Citation | undefined; active: boolean;
  onOpen: (ref: string) => void;
}) {
  if (!citation) {
    return <sup className="ml-0.5 font-sans text-2xs text-bad" title="Citation not in snapshot">
      [?{token}]</sup>;
  }
  return (
    <button type="button" onClick={() => onOpen(token)} aria-pressed={active}
            aria-label={`Citation ${index ?? token}: ${citation.title ?? citation.domain}`}
            className={cx("mx-0.5 inline-flex -translate-y-1 items-center rounded-xs border px-1",
                          "font-sans text-2xs leading-4 transition-colors",
                          active ? "border-accent bg-accent text-canvas"
                                 : "border-accent/40 bg-accent-soft text-accent-strong hover:border-accent")}>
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
                <CitationRef key={r} token={r} index={order.get(r) ?? null}
                             citation={citations.get(r)} active={active === r} onOpen={onCite} />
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
  const order = citationOrder(revision);
  return (
    <article className="prose-report mx-auto max-w-[72ch]">
      {revision.summary.length > 0 && (
        <section id="summary" aria-labelledby="h-summary" className="scroll-mt-20">
          <h2 id="h-summary">Executive summary</h2>
          <Paragraphs paragraphs={revision.summary} citations={byRef} order={order}
                      active={active} onCite={onCite} />
        </section>
      )}
      {revision.sections.map((section, i) => (
        <section key={section.heading} id={`section-${i + 1}`} aria-labelledby={`h-s${i + 1}`}
                 className="scroll-mt-20">
          <h2 id={`h-s${i + 1}`}>{section.heading}</h2>
          {section.paragraphs.length === 0
            ? <p className="font-sans text-sm italic text-muted">The evidence gathered did not
                answer this question; it is listed under open questions.</p>
            : <Paragraphs paragraphs={section.paragraphs} citations={byRef} order={order}
                          active={active} onCite={onCite} />}
        </section>
      ))}
      {revision.limitations.length > 0 && (
        <section id="limitations" aria-labelledby="h-lim" className="scroll-mt-20">
          <h2 id="h-lim">Limitations</h2>
          <ul className="list-disc space-y-2 pl-5">
            {revision.limitations.map((l) => <li key={l}>{l}</li>)}
          </ul>
        </section>
      )}
      {revision.open_questions.length > 0 && (
        <section id="open-questions" aria-labelledby="h-oq" className="scroll-mt-20">
          <h2 id="h-oq">Open questions</h2>
          <ul className="list-disc space-y-2 pl-5">
            {revision.open_questions.map((q) => <li key={q}>{q}</li>)}
          </ul>
        </section>
      )}
    </article>
  );
}
