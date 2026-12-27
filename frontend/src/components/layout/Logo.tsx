export function LogoMark({ className = "size-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <rect width="32" height="32" rx="8" fill="var(--color-ink)" />
      <path
        d="M10.5 22.5V9.5h6a4.5 4.5 0 0 1 0 9h-6"
        fill="none"
        stroke="var(--color-surface)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="21" cy="22" r="1.6" fill="var(--color-surface)" />
    </svg>
  );
}

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <LogoMark />
      {!compact && (
        <span className="leading-none">
          <span className="block font-serif text-[18px] font-medium tracking-[-0.02em] text-ink">
            proof-loom
          </span>
          <span className="mt-0.5 block text-[10px] tracking-[0.04em] text-muted">
            research workspace
          </span>
        </span>
      )}
    </span>
  );
}
