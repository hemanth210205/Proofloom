import { cx } from "@/lib/cx";

export type Variant = "primary" | "secondary" | "ghost" | "danger";
export type Size = "sm" | "md";

const VARIANT: Record<Variant, string> = {
  primary: "bg-ink text-surface hover:bg-[#2c2924] font-medium border border-transparent shadow-[0_1px_2px_rgba(24,22,19,0.12)]",
  secondary: "bg-overlay text-ink border border-line hover:border-line-strong hover:bg-surface",
  ghost: "text-ink-soft hover:text-ink hover:bg-raised/70",
  danger: "bg-bad-soft text-bad border border-bad/25 hover:bg-bad/15",
};

/** Pill-inspired button styling matching the warm editorial research aesthetic. */
export function buttonClass(variant: Variant = "secondary", size: Size = "md", extra?: string) {
  return cx(
    "inline-flex items-center justify-center gap-2 rounded-full transition-colors",
    "whitespace-nowrap select-none tracking-[0.005em]",
    size === "sm" ? "h-8 px-3.5 text-[13px]" : "h-10 px-5 text-[13.5px]",
    VARIANT[variant],
    extra,
  );
}
