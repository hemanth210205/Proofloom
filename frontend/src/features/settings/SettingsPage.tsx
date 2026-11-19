import { useQueryClient } from "@tanstack/react-query";
import { LogOut } from "lucide-react";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { Button, ErrorState, Panel, Skeleton } from "@/components/ui/primitives";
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
    <div className="mx-auto max-w-3xl space-y-5 px-4 py-8 md:px-8">
      <h1 className="text-xl font-semibold tracking-tight text-ink">Settings</h1>
      <Panel title="Account">
        {me.isLoading && <Skeleton className="h-16 w-full" />}
        {me.isError && <ErrorState error={me.error} onRetry={() => void me.refetch()} />}
        {me.data && (
          <dl className="grid grid-cols-[140px_1fr] gap-y-2.5 text-sm">
            <dt className="text-muted">Name</dt><dd className="text-ink">{me.data.display_name || "—"}</dd>
            <dt className="text-muted">Email</dt><dd className="text-ink">{me.data.email}</dd>
            <dt className="text-muted">Member since</dt><dd className="text-ink">{formatDate(me.data.created_at)}</dd>
            <dt className="text-muted">Last sign-in</dt><dd className="text-ink">{formatDate(me.data.last_login_at)}</dd>
          </dl>
        )}
      </Panel>
      <Panel title="Session">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-ink-soft">
            Signed in on this device. The session expires {session ? relativeTime(session.expiresAt)
                                                                    : "—"}.
            <span className="block text-xs text-muted">Signing out discards the token on this
              device; tokens are not revoked server-side.</span>
          </p>
          <Button variant="danger" icon={<LogOut className="size-4" />}
                  onClick={() => { sessionStore.clear(); qc.clear(); }}>Sign out</Button>
        </div>
      </Panel>
      <Panel title="Connection">
        <dl className="grid grid-cols-[140px_1fr] gap-y-2.5 text-sm">
          <dt className="text-muted">API</dt><dd className="font-mono text-xs text-ink-soft">{API_BASE}</dd>
          <dt className="text-muted">Live events</dt>
          <dd className="text-ink-soft">Server-Sent Events, resumed with the last event id after
            a reconnect.</dd>
        </dl>
      </Panel>
    </div>
  );
}
