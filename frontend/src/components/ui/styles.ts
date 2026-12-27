import { cx } from "@/lib/cx";

export type Variant = "primary" | "secondary" | "ghost" | "danger";
export type Size = "sm" | "md";

const VARIANT: Record<Variant, string> = {
  primary: "bg-ink text-canvas hover:bg-white font-medium border border-transparent",
  secondary: "bg-raised text-ink border border-line hover:border-line-strong hover:bg-overlay",
  ghost: "text-ink-soft hover:text-ink hover:bg-raised/80",
  danger: "bg-bad-soft text-bad border border-bad/25 hover:bg-bad/15",
};

/** Button styling for elements that are not <button> (e.g. router links). */
export function buttonClass(variant: Variant = "secondary", size: Size = "md", extra?: string) {
  return cx(
    "inline-flex items-center justify-center gap-2 rounded-md transition-colors",
    "whitespace-nowrap select-none tracking-[0.005em]",
    size === "sm" ? "h-8 px-3 text-[13px]" : "h-9 px-4 text-[13px]",
    VARIANT[variant],
    extra,
  );
}
