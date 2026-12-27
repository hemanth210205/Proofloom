import gsap from "gsap";
import { ArrowLeft, ArrowRight, X } from "lucide-react";
import { type FormEvent, type ReactNode, useCallback, useEffect, useRef, useState } from "react";

import { GoogleSignInButton } from "@/features/auth/GoogleSignInButton";
import { ApiError, describeError } from "@/lib/api/client";
import { authApi } from "@/lib/api/endpoints";
import { cx } from "@/lib/cx";
import { sessionStore } from "@/stores/session";

export type AuthMode = "login" | "register" | "forgot";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const INPUT_CLASS =
  "h-10 w-full rounded-[6px] border border-white/[0.11] bg-[#09090b] px-3 text-sm text-[#f0ece4] " +
  "placeholder:text-[#66615a] transition-colors " +
  "focus:border-[#c8b48c]/70 focus:outline-none aria-[invalid=true]:border-[#e0605a]/70";

const PRIMARY_BTN_CLASS =
  "inline-flex h-10 w-full items-center justify-center gap-2 rounded-[6px] bg-[#f0ece4] px-4 " +
  "text-[13px] font-medium tracking-[0.01em] text-[#0b0b0e] transition-colors " +
  "hover:bg-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#c8b48c]/60 " +
  "focus-visible:ring-offset-2 focus-visible:ring-offset-[#0e0e11] disabled:cursor-not-allowed disabled:opacity-60";

async function signIn(email: string, password: string) {
  const token = await authApi.login(email, password);
  sessionStore.set({ token: token.access_token, expiresAt: token.expires_at });
}

function ModalField({
  label,
  htmlFor,
  error,
  hint,
  children,
}: {
  label: string;
  htmlFor: string;
  error?: string | null;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1.5">
      <label htmlFor={htmlFor} className="block text-[12px] font-medium tracking-[0.01em] text-[#d6d0c6]">
        {label}
      </label>
      {children}
      {error ? (
        <p id={`${htmlFor}-error`} className="text-xs text-[#e58e8a]">
          {error}
        </p>
      ) : (
        hint && <p className="text-[11px] text-[#7f7a72]">{hint}</p>
      )}
    </div>
  );
}

function FormError({ message }: { message: string | null }) {
  if (!message) return null;
  return (
    <p
      role="alert"
      className="rounded-[6px] border border-[#e0605a]/30 bg-[#e0605a]/[0.08] px-3 py-2 text-sm text-[#e89a96]"
    >
      {message}
    </p>
  );
}

interface AuthModalProps {
  open: boolean;
  mode: AuthMode;
  onModeChange: (mode: AuthMode) => void;
  onClose: () => void;
  onAuthenticated: () => void;
}

export function AuthModal({
  open,
  mode,
  onModeChange,
  onClose,
  onAuthenticated,
}: AuthModalProps) {
  const backdropRef = useRef<HTMLDivElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const closingRef = useRef(false);

  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [touched, setTouched] = useState(false);

  const switchMode = useCallback(
    (next: AuthMode) => {
      if (next === mode) return;
      setError(null);
      setNotice(null);
      setTouched(false);
      onModeChange(next);
    },
    [mode, onModeChange],
  );

  const requestClose = useCallback(() => {
    if (closingRef.current) return;
    closingRef.current = true;
    const prefersReduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced || !backdropRef.current || !cardRef.current) {
      closingRef.current = false;
      onClose();
      return;
    }
    const tl = gsap.timeline({
      onComplete: () => {
        closingRef.current = false;
        onClose();
      },
    });
    tl.to(cardRef.current, { opacity: 0, scale: 0.96, y: 10, duration: 0.18, ease: "power2.in" }, 0);
    tl.to(backdropRef.current, { opacity: 0, duration: 0.18, ease: "power2.in" }, 0);
  }, [onClose]);

  useEffect(() => {
    if (!open) return;
    closingRef.current = false;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const prefersReduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!prefersReduced && backdropRef.current && cardRef.current) {
      gsap.fromTo(backdropRef.current, { opacity: 0 }, { opacity: 1, duration: 0.22, ease: "power2.out" });
      gsap.fromTo(
        cardRef.current,
        { opacity: 0, scale: 0.95, y: 14 },
        { opacity: 1, scale: 1, y: 0, duration: 0.28, ease: "power3.out" },
      );
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") requestClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = prevOverflow;
    };
  }, [open, requestClose]);

  useEffect(() => {
    if (!open || !contentRef.current) return;
    const prefersReduced =
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) return;
    gsap.fromTo(
      contentRef.current,
      { opacity: 0, y: 6 },
      { opacity: 1, y: 0, duration: 0.2, ease: "power2.out" },
    );
  }, [mode, open]);

  if (!open) return null;

  async function submitLogin(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (!EMAIL.test(email) || !password) return;
    setBusy(true);
    setError(null);
    try {
      await signIn(email.trim(), password);
      onAuthenticated();
    } catch (exc) {
      setError(
        exc instanceof ApiError && exc.status === 401
          ? "Incorrect email or password."
          : describeError(exc),
      );
    } finally {
      setBusy(false);
    }
  }

  async function submitRegister(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    const valid =
      EMAIL.test(email) &&
      password.length >= 8 &&
      password.length <= 128 &&
      confirm === password &&
      name.length <= 120;
    if (!valid) return;
    setBusy(true);
    setError(null);
    try {
      await authApi.register(email.trim(), password, name.trim() || undefined);
      await signIn(email.trim(), password);
      onAuthenticated();
    } catch (exc) {
      setError(
        exc instanceof ApiError && exc.status === 409
          ? "An account with this email already exists."
          : describeError(exc),
      );
    } finally {
      setBusy(false);
    }
  }

  function submitForgot(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (!EMAIL.test(email)) return;
    setError(null);
    setNotice(
      "Password reset email delivery is not configured on this local server. Contact your workspace administrator to reset your password.",
    );
  }

  const emailError = touched && !EMAIL.test(email) ? "Enter a valid email address." : null;
  const loginPasswordError = touched && !password ? "Enter your password." : null;
  const regPasswordError =
    touched && (password.length < 8 || password.length > 128) ? "Use 8 to 128 characters." : null;
  const confirmError = touched && confirm !== password ? "The passwords do not match." : null;
  const nameError = touched && name.length > 120 ? "Use at most 120 characters." : null;

  const heading =
    mode === "login"
      ? "Sign in"
      : mode === "register"
        ? "Create your account"
        : "Reset password";
  const subtitle =
    mode === "login"
      ? "Continue to your research workspace."
      : mode === "register"
        ? "Start a research workspace in a minute."
        : "Enter the email associated with your account.";

  return (
    <div
      ref={backdropRef}
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === backdropRef.current) requestClose();
      }}
      className="fixed inset-0 z-50 flex items-center justify-center overflow-y-auto bg-black/72 p-4 backdrop-blur-md"
    >
      <div
        ref={cardRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="auth-modal-title"
        className="relative my-auto w-full max-w-[420px] rounded-xl border border-white/[0.11] border-t-[#c8b48c]/35 bg-[#0e0e11]/95 p-7 shadow-[0_28px_90px_-16px_rgba(0,0,0,0.9)] backdrop-blur-xl sm:p-8"
      >
        <button
          type="button"
          onClick={requestClose}
          aria-label="Close authentication modal"
          className="absolute right-4 top-4 rounded-[6px] p-1.5 text-[#7f7a72] transition-colors hover:bg-white/[0.06] hover:text-[#f0ece4] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-[#c8b48c]/60"
        >
          <X className="size-4" />
        </button>

        <div ref={contentRef}>
          <p className="font-mono text-[10px] uppercase tracking-[0.22em] text-[#c8b48c]">
            Proof-Loom Studio
          </p>
          <h2
            id="auth-modal-title"
            className="mt-2 pr-8 font-serif text-[28px] font-medium leading-[1.12] tracking-[-0.02em] text-[#f0ece4]"
          >
            {heading}
          </h2>
          <p className="mt-1.5 text-[13px] leading-relaxed text-[#9a948a]">{subtitle}</p>

          {mode === "login" && (
            <div className="mt-6">
              <form onSubmit={submitLogin} noValidate className="space-y-4">
                <FormError message={error} />
                <ModalField label="Email" htmlFor="auth-email" error={emailError}>
                  <input
                    id="auth-email"
                    type="email"
                    autoComplete="email"
                    autoFocus
                    value={email}
                    aria-invalid={!!emailError}
                    className={INPUT_CLASS}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </ModalField>
                <div className="space-y-1.5">
                  <ModalField label="Password" htmlFor="auth-password" error={loginPasswordError}>
                    <input
                      id="auth-password"
                      type="password"
                      autoComplete="current-password"
                      value={password}
                      aria-invalid={!!loginPasswordError}
                      className={INPUT_CLASS}
                      onChange={(e) => setPassword(e.target.value)}
                    />
                  </ModalField>
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => switchMode("forgot")}
                      className="text-xs text-[#9a948a] transition-colors hover:text-[#f0ece4]"
                    >
                      Forgot password?
                    </button>
                  </div>
                </div>
                <button type="submit" disabled={busy} className={PRIMARY_BTN_CLASS}>
                  <span>{busy ? "Signing in…" : "Sign in"}</span>
                  {!busy && <ArrowRight className="size-4" />}
                </button>
              </form>
              <GoogleSignInButton onSuccess={onAuthenticated} onError={setError} />
              <p className="mt-6 border-t border-white/[0.07] pt-5 text-center text-[13px] text-[#9a948a]">
                Don&apos;t have an account?{" "}
                <button
                  type="button"
                  onClick={() => switchMode("register")}
                  className="font-medium text-[#c8b48c] transition-colors hover:text-[#e3d2af]"
                >
                  Create one
                </button>
              </p>
            </div>
          )}

          {mode === "register" && (
            <div className="mt-6">
              <form onSubmit={submitRegister} noValidate className="space-y-4">
                <FormError message={error} />
                <ModalField label="Name (optional)" htmlFor="auth-name" error={nameError}>
                  <input
                    id="auth-name"
                    autoComplete="name"
                    autoFocus
                    value={name}
                    className={INPUT_CLASS}
                    onChange={(e) => setName(e.target.value)}
                  />
                </ModalField>
                <ModalField label="Email" htmlFor="auth-reg-email" error={emailError}>
                  <input
                    id="auth-reg-email"
                    type="email"
                    autoComplete="email"
                    value={email}
                    aria-invalid={!!emailError}
                    className={INPUT_CLASS}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </ModalField>
                <ModalField
                  label="Password"
                  htmlFor="auth-reg-password"
                  error={regPasswordError}
                  hint="At least 8 characters."
                >
                  <input
                    id="auth-reg-password"
                    type="password"
                    autoComplete="new-password"
                    value={password}
                    aria-invalid={!!regPasswordError}
                    className={INPUT_CLASS}
                    onChange={(e) => setPassword(e.target.value)}
                  />
                </ModalField>
                <ModalField label="Confirm password" htmlFor="auth-confirm" error={confirmError}>
                  <input
                    id="auth-confirm"
                    type="password"
                    autoComplete="new-password"
                    value={confirm}
                    aria-invalid={!!confirmError}
                    className={INPUT_CLASS}
                    onChange={(e) => setConfirm(e.target.value)}
                  />
                </ModalField>
                <button type="submit" disabled={busy} className={cx(PRIMARY_BTN_CLASS, "mt-1")}>
                  {busy ? "Creating account…" : "Create account"}
                </button>
              </form>
              <GoogleSignInButton onSuccess={onAuthenticated} onError={setError} />
              <p className="mt-6 border-t border-white/[0.07] pt-5 text-center text-[13px] text-[#9a948a]">
                Already registered?{" "}
                <button
                  type="button"
                  onClick={() => switchMode("login")}
                  className="font-medium text-[#c8b48c] transition-colors hover:text-[#e3d2af]"
                >
                  Sign in
                </button>
              </p>
            </div>
          )}

          {mode === "forgot" && (
            <div className="mt-6">
              <form onSubmit={submitForgot} noValidate className="space-y-4">
                <FormError message={error} />
                {notice && (
                  <p className="rounded-[6px] border border-[#c8b48c]/25 bg-[#c8b48c]/[0.06] px-3 py-2.5 text-sm leading-relaxed text-[#d9d2c7]">
                    {notice}
                  </p>
                )}
                <ModalField label="Email" htmlFor="auth-forgot-email" error={emailError}>
                  <input
                    id="auth-forgot-email"
                    type="email"
                    autoComplete="email"
                    autoFocus
                    value={email}
                    aria-invalid={!!emailError}
                    className={INPUT_CLASS}
                    onChange={(e) => setEmail(e.target.value)}
                  />
                </ModalField>
                <button type="submit" className={PRIMARY_BTN_CLASS}>
                  Send reset instructions
                </button>
              </form>
              <button
                type="button"
                onClick={() => switchMode("login")}
                className="mt-6 inline-flex w-full items-center justify-center gap-1.5 border-t border-white/[0.07] pt-5 text-[13px] text-[#9a948a] transition-colors hover:text-[#f0ece4]"
              >
                <ArrowLeft className="size-3.5" />
                Back to sign in
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
