import { cx } from "@/lib/cx";

export type Variant = "primary" | "secondary" | "ghost" | "danger";
export type Size = "sm" | "md";

const VARIANT: Record<Variant, string> = {
  primary: "bg-accent text-canvas hover:bg-accent-strong font-semibold shadow-panel",
  secondary: "bg-raised text-ink border border-line hover:border-line-strong hover:bg-overlay",
  ghost: "text-ink-soft hover:text-ink hover:bg-raised",
  danger: "bg-bad-soft text-bad border border-bad/30 hover:bg-bad/20",
};

/** Button styling for elements that are not <button> (e.g. router links). */
export function buttonClass(variant: Variant = "secondary", size: Size = "md", extra?: string) {
  return cx("inline-flex items-center justify-center gap-2 rounded-md transition-colors",
            "whitespace-nowrap select-none", size === "sm" ? "h-8 px-3 text-sm" : "h-9 px-4 text-sm",
            VARIANT[variant], extra);
}

