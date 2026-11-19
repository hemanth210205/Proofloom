import { ExternalLink, ShieldAlert } from "lucide-react";

import { Badge, EmptyState } from "@/components/ui/primitives";
import { cx } from "@/lib/cx";
import { formatDate, humanize } from "@/lib/format";
import type { Citation, TaskInfo } from "@/types/api";

const PROVENANCE: Record<string, string> = {
  same_text: "The source text was unchanged when the passage was extracted.",
  source_changed: "The source changed after the passage was extracted.",
  unknown: "It is unknown whether the source changed after extraction.",
};

export function CitationDetail({ citation, number, question }: {
  citation: Citation; number: number | null; question: string | null;
}) {
  return (
    <div className="space-y-3 animate-fade-in">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="label">Citation {number ?? citation.ref}</p>
          <h3 className="mt-1 text-sm font-semibold text-ink">{citation.title || citation.domain}</h3>
          <a href={citation.url} target="_blank" rel="noopener noreferrer nofollow"
             className="mt-0.5 inline-flex max-w-full items-center gap-1 text-xs text-accent-strong
                        hover:underline">
            <span className="truncate">{citation.url}</span>
            <ExternalLink className="size-3 shrink-0" aria-hidden />
          </a>
        </div>
        <Badge tone={citation.integrity === "ok" ? "ok" : "bad"}>
          {citation.integrity === "ok" ? "verified" : citation.integrity}</Badge>
      </div>
      {citation.passage ? (
        <blockquote className="border-l-2 border-accent/60 bg-canvas/60 py-2 pl-3 pr-2 font-serif
                               text-sm leading-relaxed text-ink-soft">
          {citation.passage}
        </blockquote>
      ) : (
        <p className="flex items-start gap-2 rounded-md border border-bad/30 bg-bad-soft p-2 text-xs
                      text-bad">
          <ShieldAlert className="mt-px size-3.5 shrink-0" />
          The cited passage no longer matches the citation snapshot, so it is not shown.
        </p>
      )}
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-xs">
        <dt className="text-muted">Domain</dt><dd className="text-ink-soft">{citation.domain}</dd>
        {question && <><dt className="text-muted">Question</dt>
          <dd className="text-ink-soft">{question}</dd></>}
        <dt className="text-muted">Published</dt>
        <dd className="text-ink-soft">{citation.publication_date ? formatDate(citation.publication_date) : "Unknown"}</dd>
        <dt className="text-muted">Retrieved</dt>
        <dd className="text-ink-soft">{formatDate(citation.retrieved_at)}</dd>
        <dt className="text-muted">Provenance</dt>
        <dd className="text-ink-soft" title={PROVENANCE[citation.provenance]}>
          {humanize(citation.provenance)}</dd>
        <dt className="text-muted">Reference</dt>
        <dd className="font-mono text-ink-soft">{citation.ref}</dd>
      </dl>
    </div>
  );
}

export function SourcesPanel({ citations, order, active, onSelect, tasks }: {
  citations: Citation[]; order: Map<string, number>; active: string | null;
  onSelect: (ref: string) => void; tasks: TaskInfo[] | undefined;
}) {
  if (citations.length === 0) {
    return <EmptyState title="No citations">This revision cites no sources.</EmptyState>;
  }
  const questionOf = new Map((tasks ?? []).map((t) => [t.id, t.question]));
  const sorted = [...citations].sort((a, b) => (order.get(a.ref) ?? 999) - (order.get(b.ref) ?? 999));
  const selected = citations.find((c) => c.ref === active);
  return (
    <div className="space-y-4">
      {selected && (
        <div className="rounded-md border border-accent/40 bg-raised p-3">
          <CitationDetail citation={selected} number={order.get(selected.ref) ?? null}
                          question={questionOf.get(selected.task_id) ?? null} />
        </div>
      )}
      <ul aria-label="Sources" className="space-y-1">
        {sorted.map((c) => (
          <li key={c.ref}>
            <button type="button" onClick={() => onSelect(c.ref)} aria-current={c.ref === active}
                    className={cx("flex w-full items-start gap-2.5 rounded-md px-2 py-2 text-left",
                                  c.ref === active ? "bg-accent-soft" : "hover:bg-raised")}>
              <span className="mt-0.5 grid size-5 shrink-0 place-items-center rounded-xs border
                               border-accent/40 font-mono text-2xs text-accent-strong">
                {order.get(c.ref) ?? "·"}</span>
              <span className="min-w-0">
                <span className="block truncate text-sm text-ink">{c.title || c.domain}</span>
                <span className="block truncate text-xs text-muted">{c.domain}</span>
              </span>
              {c.integrity !== "ok" && <ShieldAlert className="ml-auto size-3.5 shrink-0 text-bad"
                                                    aria-label="Integrity problem" />}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
