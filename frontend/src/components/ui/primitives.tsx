import { AlertTriangle, Loader2, RefreshCw, WifiOff } from "lucide-react";
import {
  type ButtonHTMLAttributes,
  forwardRef,
  type InputHTMLAttributes,
  type ReactNode,
  type TextareaHTMLAttributes,
} from "react";

import { ApiError, describeError } from "@/lib/api/client";
import type { Tone } from "@/lib/status";
import { buttonClass, type Size, type Variant } from "@/components/ui/styles";
import { cx } from "@/lib/cx";

// ---------------------------------------------------------------- buttons

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
  loading?: boolean;
  icon?: ReactNode;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  { variant = "secondary", size = "md", loading = false, icon, className, children, disabled,
    type = "button", ...rest }, ref) {
  return (
    <button
      ref={ref}
      type={type}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      className={buttonClass(variant, size,
                             cx("disabled:opacity-50 disabled:pointer-events-none", className))}
      {...rest}
    >
      {loading ? <Loader2 className="size-4 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  );
});

// ---------------------------------------------------------------- badges

const TONE: Record<Tone, string> = {
  neutral: "bg-raised text-ink-soft border-line",
  accent: "bg-accent-soft text-accent-strong border-accent/30",
  ok: "bg-ok-soft text-ok border-ok/30",
  warn: "bg-warn-soft text-warn border-warn/30",
  bad: "bg-bad-soft text-bad border-bad/30",
  info: "bg-info-soft text-info border-info/30",
};

export function Badge({ tone = "neutral", children, pulse = false, className }: {
  tone?: Tone; children: ReactNode; pulse?: boolean; className?: string;
}) {
  return (
    <span className={cx(
      "inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5 text-2xs font-medium",
      "uppercase tracking-[0.06em]", TONE[tone], className)}>
      <span className={cx("size-1.5 rounded-full bg-current", pulse && "animate-pulse-soft")}
            aria-hidden />
      {children}
    </span>
  );
}

// ---------------------------------------------------------------- layout

export function Panel({ title, actions, children, className, bodyClassName, id }: {
  title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
  bodyClassName?: string; id?: string;
}) {
  return (
    <section id={id} className={cx("rounded-[20px] border border-line bg-surface shadow-panel",
                                   className)}>
      {(title || actions) && (
        <header className="flex items-center justify-between gap-3 border-b border-line/80 px-5 py-3.5">
          {typeof title === "string" ? <h2 className="label">{title}</h2> : title}
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cx("p-5", bodyClassName)}>{children}</div>
    </section>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse-soft rounded-sm bg-raised", className)} aria-hidden />;
}

export function Spinner({ label = "Loading" }: { label?: string }) {
  return (
    <div role="status" className="flex items-center gap-2 text-sm text-muted">
      <Loader2 className="size-4 animate-spin" aria-hidden /> {label}
    </div>
  );
}

export function EmptyState({ icon, title, children, action }: {
  icon?: ReactNode; title: string; children?: ReactNode; action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 px-6 py-12 text-center">
      {icon && <div className="grid size-11 place-items-center rounded-lg border border-line
                               bg-raised text-muted">{icon}</div>}
      <div>
        <p className="text-sm font-medium text-ink">{title}</p>
        {children && <p className="mt-1 max-w-md text-sm text-muted">{children}</p>}
      </div>
      {action}
    </div>
  );
}

export function ErrorState({ error, onRetry, title }: {
  error: unknown; onRetry?: () => void; title?: string;
}) {
  const network = error instanceof ApiError && error.isNetwork;
  const notFound = error instanceof ApiError && error.status === 404;
  return (
    <div role="alert" className="flex flex-col items-center gap-3 px-6 py-10 text-center">
      <div className="grid size-11 place-items-center rounded-lg border border-bad/30 bg-bad-soft
                      text-bad">
        {network ? <WifiOff className="size-5" /> : <AlertTriangle className="size-5" />}
      </div>
      <div>
        <p className="text-sm font-medium text-ink">
          {title ?? (network ? "You appear to be offline" : notFound ? "Not found"
                                                                      : "Could not load this")}
        </p>
        <p className="mt-1 max-w-md text-sm text-muted">
          {notFound ? "It does not exist, or it belongs to another account." : describeError(error)}
        </p>
      </div>
      {onRetry && !notFound && (
        <Button size="sm" onClick={onRetry} icon={<RefreshCw className="size-3.5" />}>
          Try again
        </Button>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- forms

export function Field({ label, hint, error, htmlFor, children, counter }: {
  label: string; hint?: ReactNode; error?: string | null; htmlFor: string; children: ReactNode;
  counter?: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={htmlFor} className="text-sm font-medium text-ink">{label}</label>
        {counter}
      </div>
      {children}
      {error ? <p id={`${htmlFor}-error`} className="text-xs text-bad">{error}</p>
             : hint ? <p className="text-xs text-muted">{hint}</p> : null}
    </div>
  );
}

const inputClass = cx(
  "w-full rounded-xl border border-line bg-overlay px-3.5 text-sm text-ink placeholder:text-faint",
  "transition-colors focus:border-ink/50 focus:outline-none focus-visible:outline-none",
  "aria-[invalid=true]:border-bad");

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(
  function Input({ className, ...rest }, ref) {
    return <input ref={ref} className={cx(inputClass, "h-9", className)} {...rest} />;
  });

export const Textarea = forwardRef<HTMLTextAreaElement,
                                   TextareaHTMLAttributes<HTMLTextAreaElement>>(
  function Textarea({ className, ...rest }, ref) {
    return <textarea ref={ref} className={cx(inputClass, "py-2 leading-relaxed", className)}
                     {...rest} />;
  });

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded-xs border border-line bg-raised px-1 font-mono text-2xs
                         text-muted">{children}</kbd>;
}
