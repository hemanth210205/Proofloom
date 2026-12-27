import type { Citation, RevisionDetail, Sentence } from "@/types/api";

export interface ReportOutlineItem {
  id: string;
  label: string;
}

const INTERROGATIVE_START =
  /^(?:what|how|why|when|where|which|who|whom|whose|are|is|do|does|did|can|could|should|will)\b/i;

export function isQuestionHeading(heading: string): boolean {
  const text = heading.trim();
  if (!text) return false;
  return text.endsWith("?") || INTERROGATIVE_START.test(text);
}

/** Convert an internal research planning question into a declarative chapter heading. */
export function chapterTitle(heading: string, position: number): string {
  const raw = heading.trim();
  if (!isQuestionHeading(raw)) return raw;
  let cleaned = raw.replace(/[?.!]+$/, "").trim();
  const rules: Array<[RegExp, string]> = [
    [/^what\s+(?:are|were)\s+the\s+/i, ""],
    [/^what\s+(?:is|was)\s+the\s+/i, ""],
    [/^what\s+(?:is|are)\s+/i, ""],
    [/^how\s+(?:has|have|did|does|do)\s+/i, ""],
    [/^why\s+(?:has|have|did|does|do|is|are)\s+/i, ""],
    [/^which\s+/i, ""],
    [/^when\s+(?:did|was|were)\s+/i, ""],
  ];
  for (const [pattern, repl] of rules) {
    const next = cleaned.replace(pattern, repl).trim();
    if (next !== cleaned && next.length >= 8) {
      cleaned = next;
      break;
    }
  }
  if (!cleaned) return `Chapter ${position}`;
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

export interface ReportStats {
  totalClaims: number;
  supported: number;
  partial: number;
  conflicting: number;
  unsupported: number;
  unverified: number;
  uniqueSources: number;
  uniqueDomains: number;
  hashVerified: number;
  answeredSections: number;
  totalSections: number;
  bodySentences: number;
}

export function reportStats(rev: RevisionDetail, citations: Citation[]): ReportStats {
  const byStatus = { supported: 0, partially_supported: 0, conflicting: 0, unsupported: 0, unverified: 0 };
  for (const cl of rev.claims) {
    const s = cl.verification_status;
    if (s in byStatus) byStatus[s as keyof typeof byStatus] += 1;
    else byStatus.unverified += 1;
  }
  const sourceIds = new Set(citations.map((c) => c.source_id));
  const domains = new Set(citations.map((c) => c.domain));
  const hashVerified = citations.filter((c) => c.integrity === "ok").length;
  let answeredSections = 0;
  let bodySentences = 0;
  for (const sec of rev.sections) {
    const count = sec.paragraphs.reduce((acc, p) => acc + p.length, 0);
    bodySentences += count;
    if (count > 0) answeredSections += 1;
  }
  return {
    totalClaims: rev.claims.length,
    supported: byStatus.supported,
    partial: byStatus.partially_supported,
    conflicting: byStatus.conflicting,
    unsupported: byStatus.unsupported,
    unverified: byStatus.unverified,
    uniqueSources: sourceIds.size,
    uniqueDomains: domains.size,
    hashVerified,
    answeredSections,
    totalSections: rev.sections.length,
    bodySentences,
  };
}

export function outline(rev: RevisionDetail): ReportOutlineItem[] {
  const items: ReportOutlineItem[] = [];
  if (rev.summary.length) items.push({ id: "summary", label: "Executive summary" });
  items.push({ id: "methodology", label: "Research methodology" });
  rev.sections.forEach((s, i) => items.push({ id: `section-${i + 1}`, label: `${i + 1}. ${chapterTitle(s.heading, i + 1)}` }));
  if (rev.claims.length) items.push({ id: "evidence-matrix", label: "Evidence matrix" });
  if (rev.limitations.length) items.push({ id: "limitations", label: "Limitations" });
  if (rev.open_questions.length) items.push({ id: "open-questions", label: "Open questions" });
  items.push({ id: "references", label: "References" });
  return items;
}

/** Citation numbers in order of first appearance in the document. */
export function citationOrder(rev: RevisionDetail): Map<string, number> {
  const order = new Map<string, number>();
  const visit = (ps: Sentence[][]) =>
    ps.forEach((p) =>
      p.forEach((s) =>
        s.refs.forEach((r) => {
          if (!order.has(r)) order.set(r, order.size + 1);
        }),
      ),
    );
  visit(rev.summary);
  rev.sections.forEach((s) => visit(s.paragraphs));
  return order;
}
