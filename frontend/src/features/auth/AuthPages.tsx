import { ArrowRight } from "lucide-react";
import { type FormEvent, type ReactNode, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";

import { Logo } from "@/components/layout/Logo";
import { Button, Field, Input } from "@/components/ui/primitives";
import { ApiError, describeError } from "@/lib/api/client";
import { authApi } from "@/lib/api/endpoints";
import { sessionStore, useSession } from "@/stores/session";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

function AuthFrame({ title, subtitle, children, footer }: {
  title: string; subtitle: string; children: ReactNode; footer: ReactNode;
}) {
  return (
    <div className="grid min-h-full lg:grid-cols-[1fr_minmax(420px,520px)]">
      <aside className="relative hidden flex-col justify-between overflow-hidden border-r
                        border-line bg-surface p-10 lg:flex">
        <Logo />
        <div className="max-w-md">
          <p className="label mb-4">Research workstation</p>
          <h1 className="text-2xl font-semibold leading-snug tracking-tight text-ink">
            Plans you approve. Sources you can open. Claims a critic has checked.
          </h1>
          <ul className="mt-6 space-y-2.5 text-sm text-muted">
            <li>Every report sentence cites the passage it rests on.</li>
            <li>Conflicting figures across sources are surfaced, not smoothed over.</li>
            <li>Approval is re-validated whenever the underlying evidence changes.</li>
          </ul>
        </div>
        <p className="text-xs text-faint">Proof-Loom Studio</p>
        <div aria-hidden className="pointer-events-none absolute -right-24 top-1/3 size-72
                                    rounded-full bg-accent/10 blur-3xl" />
      </aside>
      <main className="flex items-center justify-center p-6">
        <div className="w-full max-w-sm">
          <div className="mb-8 lg:hidden"><Logo /></div>
          <h2 className="text-xl font-semibold tracking-tight text-ink">{title}</h2>
          <p className="mt-1 text-sm text-muted">{subtitle}</p>
          <div className="mt-7">{children}</div>
          <p className="mt-6 text-sm text-muted">{footer}</p>
        </div>
      </main>
    </div>
  );
}

function FormError({ message }: { message: string | null }) {
  if (!message) return null;
  return <p role="alert" className="rounded-md border border-bad/30 bg-bad-soft px-3 py-2
                                    text-sm text-bad">{message}</p>;
}

async function signIn(email: string, password: string) {
  const token = await authApi.login(email, password);
  sessionStore.set({ token: token.access_token, expiresAt: token.expires_at });
}

export function LoginPage() {
  const session = useSession();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: string } | null)?.from ?? "/";
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [touched, setTouched] = useState(false);
  if (session) return <Navigate to={from} replace />;
  const emailError = touched && !EMAIL.test(email) ? "Enter a valid email address." : null;
  const passwordError = touched && !password ? "Enter your password." : null;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (!EMAIL.test(email) || !password) return;
    setBusy(true);
    setError(null);
    try {
      await signIn(email.trim(), password);
      navigate(from, { replace: true });
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 401
        ? "Incorrect email or password." : describeError(exc));
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthFrame title="Sign in" subtitle="Continue to your research workspace."
               footer={<>No account yet? <Link to="/register" className="text-accent-strong
                        hover:underline">Create one</Link></>}>
      <form onSubmit={submit} noValidate className="space-y-4">
        <FormError message={error} />
        <Field label="Email" htmlFor="email" error={emailError}>
          <Input id="email" type="email" autoComplete="email" value={email}
                 aria-invalid={!!emailError} onChange={(e) => setEmail(e.target.value)} />
        </Field>
        <Field label="Password" htmlFor="password" error={passwordError}>
          <Input id="password" type="password" autoComplete="current-password" value={password}
                 aria-invalid={!!passwordError} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Button type="submit" variant="primary" loading={busy} className="w-full"
                icon={<ArrowRight className="size-4" />}>Sign in</Button>
      </form>
    </AuthFrame>
  );
}

export function RegisterPage() {
  const session = useSession();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [touched, setTouched] = useState(false);
  if (session) return <Navigate to="/" replace />;
  const errors = {
    email: touched && !EMAIL.test(email) ? "Enter a valid email address." : null,
    password: touched && (password.length < 8 || password.length > 128)
      ? "Use 8 to 128 characters." : null,
    confirm: touched && confirm !== password ? "The passwords do not match." : null,
    name: touched && name.length > 120 ? "Use at most 120 characters." : null,
  };
  const valid = !Object.values({
    email: !EMAIL.test(email), password: password.length < 8 || password.length > 128,
    confirm: confirm !== password, name: name.length > 120 }).some(Boolean);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (!valid) return;
    setBusy(true);
    setError(null);
    try {
      await authApi.register(email.trim(), password, name.trim() || undefined);
      await signIn(email.trim(), password);
      navigate("/", { replace: true });
    } catch (exc) {
      setError(exc instanceof ApiError && exc.status === 409
        ? "An account with this email already exists." : describeError(exc));
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthFrame title="Create your account" subtitle="Start a research workspace in a minute."
               footer={<>Already registered? <Link to="/login" className="text-accent-strong
                        hover:underline">Sign in</Link></>}>
      <form onSubmit={submit} noValidate className="space-y-4">
        <FormError message={error} />
        <Field label="Name (optional)" htmlFor="name" error={errors.name}>
          <Input id="name" autoComplete="name" value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label="Email" htmlFor="email" error={errors.email}>
          <Input id="email" type="email" autoComplete="email" value={email}
                 aria-invalid={!!errors.email} onChange={(e) => setEmail(e.target.value)} />
        </Field>
        <Field label="Password" htmlFor="password" error={errors.password}
               hint="At least 8 characters.">
          <Input id="password" type="password" autoComplete="new-password" value={password}
                 aria-invalid={!!errors.password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Field label="Confirm password" htmlFor="confirm" error={errors.confirm}>
          <Input id="confirm" type="password" autoComplete="new-password" value={confirm}
                 aria-invalid={!!errors.confirm} onChange={(e) => setConfirm(e.target.value)} />
        </Field>
        <Button type="submit" variant="primary" loading={busy} className="w-full">
          Create account
        </Button>
      </form>
    </AuthFrame>
  );
}
