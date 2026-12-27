const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
const dtf = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" });
const tf = new Intl.DateTimeFormat("en", { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return "—";
  const t = Date.parse(iso);
  return Number.isNaN(t) ? "—" : dtf.format(t);
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const t = Date.parse(iso);
  return Number.isNaN(t) ? "—" : tf.format(t);
}

export function relativeTime(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return "—";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "—";
  const seconds = Math.round((t - now) / 1000);
  const abs = Math.abs(seconds);
  if (abs < 45) return "just now";
  if (abs < 3600) return rtf.format(Math.round(seconds / 60), "minute");
  if (abs < 86400) return rtf.format(Math.round(seconds / 3600), "hour");
  if (abs < 86400 * 30) return rtf.format(Math.round(seconds / 86400), "day");
  return formatDate(iso);
}

export function formatDuration(ms: number | null): string | null {
  if (ms === null || !Number.isFinite(ms) || ms < 0) return null;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(s < 10 ? 1 : 0)} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${Math.round(s % 60)} s`;
}

export function hostOf(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

/** "snake_case_code" → "Snake case code" for codes shown to people. */
export function humanize(code: string | null | undefined): string {
  if (!code) return "";
  const text = code.replace(/[_.]+/g, " ").trim();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Whitespace-collapsed topic, as the backend normalises it. */
export function normaliseTopic(topic: string): string {
  return topic.replace(/\s+/g, " ").trim();
}

const TRAILING_FILLER = /\b(?:a|an|and|as|at|by|for|from|in|into|of|on|or|the|to|with)$/i;

/** Derive a concise, single-line title from a verbose research topic for table/list views. */
export function shortTopicTitle(topic: string, maxLength = 48): string {
  const clean = normaliseTopic(topic);
  if (clean.length <= maxLength) return clean;

  // Prefer the title before a colon, spaced dash, or sentence boundary.
  const titleMatch = clean.match(/^(.+?)(?::|\s+[—–-]\s+|[.?!;]\s+)/);
  const beforeDelimiter = titleMatch?.[1]?.trim();
  if (beforeDelimiter && beforeDelimiter.length >= 6 && beforeDelimiter.length <= maxLength) {
    return beforeDelimiter;
  }

  // Otherwise break cleanly before a descriptive trailing clause.
  const clauseRegex = /,\s+|\s+(?:for|in|on|about|regarding|including|covering|focusing|with|across|that|which)\s+/gi;
  let bestClauseEnd = -1;
  for (const match of clean.matchAll(clauseRegex)) {
    const idx = match.index ?? -1;
    if (idx >= 18 && idx <= maxLength) bestClauseEnd = idx;
  }
  if (bestClauseEnd !== -1) {
    return clean.slice(0, bestClauseEnd).replace(/[,:;—–-]+$/, "").trim();
  }

  // Fallback: cut on a word boundary and strip dangling punctuation/connectors.
  const window = clean.slice(0, maxLength);
  const lastSpace = window.lastIndexOf(" ");
  let cut = (lastSpace >= 16 ? window.slice(0, lastSpace) : window).replace(/[,:;—–-]+$/, "").trim();
  while (TRAILING_FILLER.test(cut)) {
    const prev = cut.replace(/\s+\S+$/, "").replace(/[,:;—–-]+$/, "").trim();
    if (prev.length < 12) break;
    cut = prev;
  }
  return `${cut}…`;
}
