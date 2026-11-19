import { CheckCircle2, Info, X, XCircle } from "lucide-react";
import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";

import { Button } from "@/components/ui/primitives";
import { cx } from "@/lib/cx";

// ---------------------------------------------------------------- dialog

export function Dialog({ open, onClose, title, children, footer, labelledBy }: {
  open: boolean; onClose: () => void; title: string; children: ReactNode; footer?: ReactNode;
  labelledBy?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const autoId = useId();
  const titleId = labelledBy ?? `${autoId}-title`;
  // the latest onClose, without re-running the open effect (which would steal focus on
  // every re-render of the parent)
  const closeRef = useRef(onClose);
  useEffect(() => {
    closeRef.current = onClose;
  }, [onClose]);
  useEffect(() => {
    if (!open) return;
    const previous = document.activeElement as HTMLElement | null;
    const node = ref.current;
    const focusables = () => Array.from(node?.querySelectorAll<HTMLElement>(
      "button, [href], input, textarea, select, [tabindex]:not([tabindex='-1'])") ?? [])
      .filter((el) => !el.hasAttribute("disabled"));
    focusables()[0]?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeRef.current();
      } else if (e.key === "Tab") {
        const items = focusables();
        if (items.length === 0) return;
        const first = items[0]!;
        const last = items[items.length - 1]!;
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus?.();
    };
  }, [open]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4 animate-fade-in"
         onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={ref} role="dialog" aria-modal="true" aria-labelledby={titleId}
           className="w-full max-w-md rounded-lg border border-line bg-surface shadow-pop">
        <header className="flex items-center justify-between border-b border-line px-5 py-3">
          <h2 id={titleId} className="text-sm font-semibold text-ink">{title}</h2>
          <button type="button" onClick={onClose} aria-label="Close"
                  className="rounded-sm p-1 text-muted hover:bg-raised hover:text-ink">
            <X className="size-4" />
          </button>
        </header>
        <div className="px-5 py-4 text-sm text-ink-soft">{children}</div>
        {footer && <footer className="flex justify-end gap-2 border-t border-line px-5 py-3">
          {footer}</footer>}
      </div>
    </div>
  );
}

export function ConfirmDialog({ open, title, body, confirmLabel, tone = "danger", busy,
                                onConfirm, onCancel }: {
  open: boolean; title: string; body: ReactNode; confirmLabel: string;
  tone?: "danger" | "primary"; busy?: boolean; onConfirm: () => void; onCancel: () => void;
}) {
  return (
    <Dialog open={open} onClose={onCancel} title={title} footer={<>
      <Button variant="ghost" onClick={onCancel} disabled={busy}>Keep</Button>
      <Button variant={tone} onClick={onConfirm} loading={busy}>{confirmLabel}</Button>
    </>}>{body}</Dialog>
  );
}

// ---------------------------------------------------------------- toasts

type ToastTone = "ok" | "bad" | "info";
interface Toast { id: number; tone: ToastTone; message: string }
interface ToastApi { push: (tone: ToastTone, message: string) => void }

const ToastContext = createContext<ToastApi>({ push: () => undefined });

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(1);
  const dismiss = useCallback((id: number) => setToasts((t) => t.filter((x) => x.id !== id)), []);
  const push = useCallback((tone: ToastTone, message: string) => {
    const id = next.current++;
    setToasts((t) => [...t.slice(-3), { id, tone, message }]);
    window.setTimeout(() => dismiss(id), 5000);
  }, [dismiss]);
  const value = useMemo(() => ({ push }), [push]);
  return (
    <ToastContext.Provider value={value}>
      {children}
      <div aria-live="polite" className="pointer-events-none fixed bottom-4 right-4 z-50 flex
                                         w-80 flex-col gap-2">
        {toasts.map((t) => (
          <div key={t.id} role="status" className={cx(
            "pointer-events-auto flex items-start gap-2 rounded-md border bg-overlay px-3 py-2.5",
            "text-sm text-ink shadow-pop animate-slide-in",
            t.tone === "ok" ? "border-ok/40" : t.tone === "bad" ? "border-bad/40" : "border-line")}>
            {t.tone === "ok" ? <CheckCircle2 className="mt-0.5 size-4 shrink-0 text-ok" />
              : t.tone === "bad" ? <XCircle className="mt-0.5 size-4 shrink-0 text-bad" />
              : <Info className="mt-0.5 size-4 shrink-0 text-info" />}
            <span className="flex-1">{t.message}</span>
            <button type="button" aria-label="Dismiss" onClick={() => dismiss(t.id)}
                    className="text-muted hover:text-ink"><X className="size-3.5" /></button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useToast(): ToastApi {
  return useContext(ToastContext);
}
