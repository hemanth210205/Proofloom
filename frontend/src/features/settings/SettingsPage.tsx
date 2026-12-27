import { useQueryClient } from "@tanstack/react-query";
import { LogOut } from "lucide-react";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, ErrorState, Skeleton } from "@/components/ui/primitives";
import { useMe } from "@/hooks/queries";
import { API_BASE } from "@/lib/api/client";
import { formatDate, relativeTime } from "@/lib/format";
import { sessionStore, useSession } from "@/stores/session";

export default function SettingsPage() {
  usePageCrumbs([{ label: "Settings" }]);
  const me = useMe(true);
  const session = useSession();
  const qc = useQueryClient();

  return (
    <div className="mx-auto max-w-3xl space-y-10 px-5 py-9 md:px-10">
      <header className="border-b border-line pb-6">
        <p className="label">Preferences</p>
        <h1 className="mt-2 font-serif text-[28px] font-medium tracking-[-0.02em] text-ink md:text-[32px]">
          Settings
        </h1>
      </header>

      <section className="space-y-4">
        <h2 className="label border-b border-line pb-2.5">Account</h2>
        {me.isLoading && <Skeleton className="h-20 w-full" />}
        {me.isError && <ErrorState error={me.error} onRetry={() => void me.refetch()} />}
        {me.data && (
          <dl className="grid grid-cols-[140px_1fr] gap-y-3 text-[14px]">
            <dt className="text-muted">Name</dt>
            <dd className="text-ink">{me.data.display_name || "—"}</dd>
            <dt className="text-muted">Email</dt>
            <dd className="text-ink">{me.data.email}</dd>
            <dt className="text-muted">Member since</dt>
            <dd className="text-ink-soft">{formatDate(me.data.created_at)}</dd>
            <dt className="text-muted">Last sign-in</dt>
            <dd className="text-ink-soft">{formatDate(me.data.last_login_at)}</dd>
          </dl>
        )}
      </section>

      <section className="space-y-4">
        <h2 className="label border-b border-line pb-2.5">Session</h2>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[14px] leading-relaxed text-ink-soft">
            Signed in on this device. The session expires {session ? relativeTime(session.expiresAt) : "—"}.
            <span className="mt-0.5 block text-[13px] text-muted">
              Signing out discards the token on this device; tokens are not revoked server-side.
            </span>
          </p>
          <Button
            variant="danger"
            icon={<LogOut className="size-4" />}
            onClick={() => {
              sessionStore.clear();
              qc.clear();
            }}
          >
            Sign out
          </Button>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="label border-b border-line pb-2.5">Connection</h2>
        <dl className="grid grid-cols-[140px_1fr] gap-y-3 text-[14px]">
          <dt className="text-muted">API</dt>
          <dd className="font-mono text-xs text-ink-soft">{API_BASE}</dd>
          <dt className="text-muted">Live events</dt>
          <dd className="text-ink-soft">
            Server-Sent Events, resumed with the last event id after a reconnect.
          </dd>
        </dl>
      </section>
    </div>
  );
}
