import { useQueryClient } from "@tanstack/react-query";
import {
  ChevronRight,
  FileText,
  History,
  Home,
  KeyRound,
  LogOut,
  Menu,
  Plus,
  Settings,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";

import { Logo } from "@/components/layout/Logo";
import { PageProvider, useCrumbs } from "@/components/layout/pageContext";
import { buttonClass } from "@/components/ui/styles";
import { useMe } from "@/hooks/queries";
import { cx } from "@/lib/cx";
import { shortTopicTitle } from "@/lib/format";
import { sessionStore } from "@/stores/session";

function useLogout() {
  const qc = useQueryClient();
  return () => {
    sessionStore.clear();
    qc.clear();
  };
}

const NAV = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/reports", label: "Reports", icon: FileText, end: false },
  { to: "/research", label: "History", icon: History, end: true },
  { to: "/api-key", label: "API Key", icon: KeyRound, end: true },
  { to: "/settings", label: "Settings", icon: Settings, end: true },
];

function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const me = useMe(true);
  const logout = useLogout();
  const displayName = me.data?.display_name || me.data?.email?.split("@")[0] || "Account";

  return (
    <div className="flex h-full flex-col px-4 py-6">
      <Link to="/" onClick={onNavigate} aria-label="Proof-Loom home" className="px-2">
        <Logo />
      </Link>

      <div className="mt-6">
        <Link
          to="/research/new"
          onClick={onNavigate}
          className={buttonClass("primary", "md", "w-full justify-center")}
        >
          <Plus className="size-4" />
          New research
        </Link>
      </div>

      <nav aria-label="Main" className="mt-6 flex-1 space-y-1">
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={onNavigate}
            className={({ isActive }) =>
              cx(
                "flex h-10 items-center gap-3 rounded-xl px-3 text-[14px] transition-colors",
                isActive
                  ? "bg-raised font-medium text-ink"
                  : "text-muted hover:bg-raised/60 hover:text-ink",
              )
            }
          >
            <Icon className="size-4 shrink-0" />
            {label}
          </NavLink>
        ))}
      </nav>

      <div className="mt-auto border-t border-line pt-4">
        <div className="flex items-center gap-2.5 px-2">
          <div className="grid size-8 shrink-0 place-items-center rounded-full bg-raised text-xs font-medium text-ink">
            {displayName.slice(0, 1).toUpperCase()}
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[13.5px] font-medium text-ink">{displayName}</p>
            <p className="truncate text-[11.5px] text-muted">{me.data?.email ?? "…"}</p>
          </div>
          <button
            type="button"
            onClick={logout}
            aria-label="Sign out"
            title="Sign out"
            className="rounded-full p-2 text-muted transition-colors hover:bg-raised hover:text-ink"
          >
            <LogOut className="size-4" />
          </button>
        </div>
      </div>
    </div>
  );
}

function BreadcrumbStrip() {
  const crumbs = useCrumbs();
  if (crumbs.length <= 1) return null;
  return (
    <div className="mx-auto max-w-6xl px-5 pt-6 md:px-10">
      <nav aria-label="Breadcrumb">
        <ol className="flex items-center gap-1.5 text-[13px]">
          {crumbs.map((c, i) => (
            <li key={`${c.label}-${i}`} className="flex min-w-0 items-center gap-1.5">
              {i > 0 && <ChevronRight className="size-3.5 shrink-0 text-faint" aria-hidden />}
              {c.to && i < crumbs.length - 1 ? (
                <Link to={c.to} className="truncate text-muted transition-colors hover:text-ink">
                  {c.label}
                </Link>
              ) : (
                <span
                  aria-current={i === crumbs.length - 1 ? "page" : undefined}
                  className="truncate font-medium text-ink"
                  title={c.label}
                >
                  {shortTopicTitle(c.label, 68)}
                </span>
              )}
            </li>
          ))}
        </ol>
      </nav>
    </div>
  );
}

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setMobileOpen(false), [location.pathname]);

  return (
    <PageProvider>
      <div className="flex h-full bg-canvas text-ink">
        {/* Clean warm-parchment left sidebar */}
        <aside className="hidden w-[240px] shrink-0 border-r border-line bg-surface md:block">
          <SidebarContent />
        </aside>

        {/* Mobile navigation drawer */}
        {mobileOpen && (
          <div
            className="fixed inset-0 z-40 md:hidden"
            role="dialog"
            aria-modal="true"
            aria-label="Navigation"
          >
            <div
              className="absolute inset-0 bg-ink/30 backdrop-blur-[2px]"
              onClick={() => setMobileOpen(false)}
            />
            <aside className="absolute inset-y-0 left-0 w-[260px] border-r border-line bg-surface shadow-pop animate-fade-in">
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                aria-label="Close navigation"
                className="absolute right-3 top-5 rounded-full p-2 text-muted hover:bg-raised hover:text-ink"
              >
                <X className="size-4" />
              </button>
              <SidebarContent onNavigate={() => setMobileOpen(false)} />
            </aside>
          </div>
        )}

        <div className="flex min-w-0 flex-1 flex-col">
          {/* Mobile-only compact header */}
          <header className="flex h-14 shrink-0 items-center justify-between border-b border-line bg-surface px-4 md:hidden">
            <Link to="/" aria-label="Proof-Loom home">
              <Logo />
            </Link>
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
              className="rounded-full p-2 text-muted hover:bg-raised hover:text-ink"
            >
              <Menu className="size-5" />
            </button>
          </header>

          <main className="min-h-0 flex-1 overflow-y-auto">
            <BreadcrumbStrip />
            <Outlet />
          </main>
        </div>
      </div>
    </PageProvider>
  );
}
