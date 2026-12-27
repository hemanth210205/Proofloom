import Markdown from "react-markdown";

import { cx } from "@/lib/cx";

/**
 * Safe Markdown renderer for research briefs, descriptions, and formatted text.
 * Uses react-markdown (no dangerouslySetInnerHTML) with editorial typography.
 * Also normalises inline numbered lists (e.g. "...aspects: 1. **A:** ... 2. **B:** ...")
 * into proper Markdown list blocks so dense pasted briefs become readable.
 */
function normaliseInlineLists(source: string): string {
  // Put a blank line before inline "1. **..." or " 2. **..." transitions when they aren't
  // already at the start of a line.
  return source
    .replace(/([^\n])\s+(\d+\.\s+\*\*)/g, "$1\n\n$2")
    .replace(/([^\n])\s+(\d+\.\s+[A-Z][^.\n]{2,40}:)/g, "$1\n\n$2");
}

export function MarkdownContent({
  content,
  className,
}: {
  content: string;
  className?: string;
}) {
  const prepared = normaliseInlineLists(content.trim());
  return (
    <div className={cx("max-w-3xl text-[15px] leading-[1.75] text-ink-soft", className)}>
      <Markdown
        components={{
          h1: ({ children }) => (
            <h2 className="mt-6 mb-2 font-serif text-xl font-medium text-ink first:mt-0">
              {children}
            </h2>
          ),
          h2: ({ children }) => (
            <h3 className="mt-5 mb-2 font-serif text-lg font-medium text-ink first:mt-0">
              {children}
            </h3>
          ),
          h3: ({ children }) => (
            <h4 className="mt-4 mb-1.5 text-[15px] font-semibold text-ink first:mt-0">
              {children}
            </h4>
          ),
          p: ({ children }) => <p className="mb-3.5 last:mb-0">{children}</p>,
          strong: ({ children }) => (
            <strong className="font-semibold text-ink">{children}</strong>
          ),
          em: ({ children }) => <em className="italic text-ink-soft">{children}</em>,
          ul: ({ children }) => (
            <ul className="my-3 ml-5 list-disc space-y-2 marker:text-accent">{children}</ul>
          ),
          ol: ({ children }) => (
            <ol className="my-3 ml-5 list-decimal space-y-2.5 marker:font-mono marker:text-xs marker:text-accent">
              {children}
            </ol>
          ),
          li: ({ children }) => <li className="pl-1 leading-[1.68]">{children}</li>,
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-accent underline decoration-accent/40 underline-offset-2 transition-colors hover:text-accent-strong"
            >
              {children}
            </a>
          ),
          code: ({ children }) => (
            <code className="rounded-xs border border-line bg-raised px-1.5 py-0.5 font-mono text-[13px] text-ink">
              {children}
            </code>
          ),
          pre: ({ children }) => (
            <pre className="my-4 overflow-x-auto rounded-md border border-line bg-surface p-4 font-mono text-[13px] leading-relaxed text-ink">
              {children}
            </pre>
          ),
          blockquote: ({ children }) => (
            <blockquote className="my-4 border-l-2 border-accent/60 pl-4 italic text-muted">
              {children}
            </blockquote>
          ),
        }}
      >
        {prepared}
      </Markdown>
    </div>
  );
}
