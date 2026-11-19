import type { RevisionDetail, Sentence } from "@/types/api";

export interface ReportOutlineItem {
  id: string;
  label: string;
}

export function outline(rev: RevisionDetail): ReportOutlineItem[] {
  const items: ReportOutlineItem[] = [];
  if (rev.summary.length) items.push({ id: "summary", label: "Executive summary" });
  rev.sections.forEach((s, i) => items.push({ id: `section-${i + 1}`, label: s.heading }));
  if (rev.limitations.length) items.push({ id: "limitations", label: "Limitations" });
  if (rev.open_questions.length) items.push({ id: "open-questions", label: "Open questions" });
  return items;
}

/** Citation numbers in order of first appearance in the document. */
export function citationOrder(rev: RevisionDetail): Map<string, number> {
  const order = new Map<string, number>();
  const visit = (ps: Sentence[][]) => ps.forEach((p) => p.forEach((s) => s.refs.forEach((r) => {
    if (!order.has(r)) order.set(r, order.size + 1);
  })));
  visit(rev.summary);
  rev.sections.forEach((s) => visit(s.paragraphs));
  return order;
}

