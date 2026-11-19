import { useQueryClient } from "@tanstack/react-query";
import {
  ChevronRight,
  FileText,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Settings,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";

import { Logo, LogoMark } from "@/components/layout/Logo";
import { PageProvider, useCrumbs } from "@/components/layout/pageContext";
import { Skeleton } from "@/components/ui/primitives";
import { buttonClass } from "@/components/ui/styles";
import { useJobs, useMe } from "@/hooks/queries";
import { cx } from "@/lib/cx";
import { statusMeta } from "@/lib/status";
import { sessionStore } from "@/stores/session";

const COLLAPSE_KEY = "proofloom.sidebar.collapsed";

function useCollapsed(): [boolean, (v: boolean) => void] {
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem(COLLAPSE_KEY) === "1";
    } catch {
      return false;
    }
  });
  return [collapsed, (v: boolean) => {
    setCollapsed(v);
    try {
      localStorage.setItem(COLLAPSE_KEY, v ? "1" : "0");
    } catch {
      /* ignore */
    }
  }];
}

function useLogout() {
  const qc = useQueryClient();
  return () => {
    sessionStore.clear();            // stateless JWT: discarding it is the logout
    qc.clear();
  };
}

const NAV = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/research", label: "Research history", icon: History, end: true },
  { to: "/reports", label: "Reports", icon: FileText, end: false },
  { to: "/settings", label: "Settings", icon: Settings, end: true },
];

function Sidebar({ collapsed, onCollapse, onNavigate }: {
  collapsed: boolean; onCollapse: (v: boolean) => void; onNavigate?: () => void;
}) {
  const recent = useJobs({ limit: 8 });
  const me = useMe(true);
  const logout = useLogout();
  return (
    <div className="flex h-full flex-col">
      <div className={cx("flex h-14 items-center border-b border-line",
                         collapsed ? "justify-center" : "justify-between px-4")}>
        <Link to="/" onClick={onNavigate} aria-label="Proof-Loom home">
          {collapsed ? <LogoMark /> : <Logo />}
        </Link>
        {!collapsed && (
          <button type="button" onClick={() => onCollapse(true)} aria-label="Collapse sidebar"
                  className="hidden rounded-sm p-1 text-muted hover:bg-raised hover:text-ink md:block">
            <PanelLeftClose className="size-4" />
          </button>
        )}
      </div>
      <div className={cx("p-3", collapsed && "px-2")}>
        <Link to="/research/new" onClick={onNavigate}
              className={cx("flex h-9 items-center justify-center gap-2 rounded-md bg-accent",
                            "text-sm font-semibold text-canvas hover:bg-accent-strong")}
              aria-label="New research">
          <Plus className="size-4" />{!collapsed && "New research"}
        </Link>
      </div>
      <nav aria-label="Main" className={cx("space-y-0.5", collapsed ? "px-2" : "px-3")}>
        {NAV.map(({ to, label, icon: Icon, end }) => (
          <NavLink key={to} to={to} end={end} onClick={onNavigate} title={collapsed ? label : undefined}
                   className={({ isActive }) => cx(
                     "flex h-8 items-center gap-2.5 rounded-md px-2.5 text-sm transition-colors",
                     collapsed && "justify-center px-0",
                     isActive ? "bg-raised text-ink" : "text-ink-soft hover:bg-raised/60 hover:text-ink")}>
            <Icon className="size-4 shrink-0" />{!collapsed && label}
          </NavLink>
        ))}
      </nav>
      {!collapsed && (
        <div className="mt-6 min-h-0 flex-1 overflow-y-auto px-3">
          <p className="label px-2.5 pb-2">Recent research</p>
          {recent.isLoading && <div className="space-y-2 px-2.5">
            {[0, 1, 2].map((i) => <Skeleton key={i} className="h-4 w-full" />)}</div>}
          {recent.data?.items.length === 0 && (
            <p className="px-2.5 text-xs text-faint">No research yet.</p>
          )}
          <ul className="space-y-0.5">
            {recent.data?.items.map((job) => {
              const meta = statusMeta(job.status);
              return (
                <li key={job.id}>
                  <NavLink to={`/research/${job.id}`} onClick={onNavigate}
                           className={({ isActive }) => cx(
                             "group flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm",
                             isActive ? "bg-raised text-ink" : "text-ink-soft hover:bg-raised/60")}>
                    <span className={cx("size-1.5 shrink-0 rounded-full",
                      meta.tone === "ok" ? "bg-ok" : meta.tone === "bad" ? "bg-bad"
                      : meta.tone === "warn" ? "bg-warn" : meta.tone === "accent"
                      ? "bg-accent animate-pulse-soft" : "bg-faint")} aria-hidden />
                    <span className="truncate">{job.topic}</span>
                    <span className="sr-only">({meta.label})</span>
                  </NavLink>
                </li>
              );
            })}
          </ul>
        </div>
      )}
      {collapsed && <div className="flex-1" />}
      <div className={cx("border-t border-line p-3", collapsed && "px-2")}>
        {collapsed ? (
          <div className="flex flex-col items-center gap-1">
            <button type="button" onClick={() => onCollapse(false)} aria-label="Expand sidebar"
                    className="rounded-sm p-1.5 text-muted hover:bg-raised hover:text-ink">
              <PanelLeftOpen className="size-4" />
            </button>
            <button type="button" onClick={logout} aria-label="Sign out"
                    className="rounded-sm p-1.5 text-muted hover:bg-raised hover:text-ink">
              <LogOut className="size-4" />
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-2.5">
            <div className="grid size-8 shrink-0 place-items-center rounded-md border border-line
                            bg-raised text-xs font-semibold text-ink-soft">
              {(me.data?.display_name || me.data?.email || "?").slice(0, 1).toUpperCase()}
            </div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm text-ink">{me.data?.display_name || "Account"}</p>
              <p className="truncate text-xs text-muted">{me.data?.email ?? "…"}</p>
            </div>
            <button type="button" onClick={logout} aria-label="Sign out" title="Sign out"
                    className="rounded-sm p-1.5 text-muted hover:bg-raised hover:text-ink">
              <LogOut className="size-4" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function TopBar({ onMenu }: { onMenu: () => void }) {
  const crumbs = useCrumbs();
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-line bg-canvas/80
                       px-4 backdrop-blur md:px-6">
      <button type="button" onClick={onMenu} aria-label="Open navigation"
              className="rounded-sm p-1.5 text-muted hover:bg-raised hover:text-ink md:hidden">
        <Menu className="size-5" />
      </button>
      <nav aria-label="Breadcrumb" className="min-w-0 flex-1">
        <ol className="flex items-center gap-1.5 text-sm">
          {crumbs.map((c, i) => (
            <li key={`${c.label}-${i}`} className="flex min-w-0 items-center gap-1.5">
              {i > 0 && <ChevronRight className="size-3.5 shrink-0 text-faint" aria-hidden />}
              {c.to && i < crumbs.length - 1
                ? <Link to={c.to} className="truncate text-muted hover:text-ink">{c.label}</Link>
                : <span aria-current={i === crumbs.length - 1 ? "page" : undefined}
                        className="truncate text-ink">{c.label}</span>}
            </li>
          ))}
        </ol>
      </nav>
      <Link to="/research/new" className={buttonClass("secondary", "sm", "hidden sm:inline-flex")}>
        <Plus className="size-3.5" />New research
      </Link>
    </header>
  );
}

export function AppShell() {
  const [collapsed, setCollapsed] = useCollapsed();
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setMobileOpen(false), [location.pathname]);
  return (
    <PageProvider>
      <div className="flex h-full">
        <aside className={cx("hidden shrink-0 border-r border-line bg-surface transition-[width]",
                             "duration-200 md:block", collapsed ? "w-16" : "w-64")}>
          <Sidebar collapsed={collapsed} onCollapse={setCollapsed} />
        </aside>
        {mobileOpen && (
          <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true"
               aria-label="Navigation">
            <div className="absolute inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
            <aside className="absolute inset-y-0 left-0 w-72 border-r border-line bg-surface
                              animate-fade-in">
              <Sidebar collapsed={false} onCollapse={() => setMobileOpen(false)}
                       onNavigate={() => setMobileOpen(false)} />
            </aside>
          </div>
        )}
        <div className="flex min-w-0 flex-1 flex-col">
          <TopBar onMenu={() => setMobileOpen(true)} />
          <main className="min-h-0 flex-1 overflow-y-auto">
            <Outlet />
          </main>
        </div>
      </div>
    </PageProvider>
  );
}
