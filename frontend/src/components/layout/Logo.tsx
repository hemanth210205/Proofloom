export function LogoMark({ className = "size-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect width="32" height="32" rx="7" fill="var(--color-raised)" stroke="var(--color-line-strong)" />
      <path d="M10 23V9h6.5a5 5 0 0 1 0 10H10" fill="none" stroke="var(--color-accent-strong)"
            strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M19.5 23h3" stroke="var(--color-ink-soft)" strokeWidth="2.2" strokeLinecap="round" />
    </svg>
  );
}

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark />
      {!compact && (
        <span className="leading-none">
          <span className="block text-sm font-semibold tracking-tight text-ink">Proof-Loom</span>
          <span className="mt-0.5 block text-2xs uppercase tracking-[0.14em] text-muted">Studio</span>
        </span>
      )}
    </span>
  );
}
