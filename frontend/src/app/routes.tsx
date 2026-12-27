import { lazy, Suspense } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";

import { AppShell } from "@/components/layout/AppShell";
import { Spinner } from "@/components/ui/primitives";
import { LoginPage, RegisterPage } from "@/features/auth/AuthPages";
import { RequireAuth } from "@/features/auth/RequireAuth";
import { useSession } from "@/stores/session";

const LandingPage = lazy(() => import("@/features/landing/LandingPage"));
const DashboardPage = lazy(() => import("@/features/dashboard/DashboardPage"));
const HistoryPage = lazy(() => import("@/features/dashboard/HistoryPage"));
const NewResearchPage = lazy(() => import("@/features/research/NewResearchPage"));
const ResearchPage = lazy(() => import("@/features/research/ResearchPage"));
const ReportsPage = lazy(() => import("@/features/reports/ReportsPage"));
const ReportPage = lazy(() => import("@/features/reports/ReportPage"));
const ApiKeyPage = lazy(() => import("@/features/settings/ApiKeyPage"));
const SettingsPage = lazy(() => import("@/features/settings/SettingsPage"));

function page(node: React.ReactNode) {
  return <Suspense fallback={<div className="p-8"><Spinner /></div>}>{node}</Suspense>;
}

/** Public landing page when signed out; research dashboard inside AppShell when signed in. */
function HomeLayout() {
  const session = useSession();
  if (!session) {
    return (
      <Suspense fallback={<div className="min-h-screen bg-[#08080a]" />}>
        <LandingPage />
      </Suspense>
    );
  }
  return <AppShell />;
}

export function makeRouter() {
  return createBrowserRouter([
    {
      path: "/",
      element: <HomeLayout />,
      children: [
        { index: true, element: page(<DashboardPage />) },
      ],
    },
    {
      path: "/explore",
      element: (
        <Suspense fallback={<div className="min-h-screen bg-[#08080a]" />}>
          <LandingPage />
        </Suspense>
      ),
    },
    { path: "/login", element: <LoginPage /> },
    { path: "/register", element: <RegisterPage /> },
    {
      element: <RequireAuth><AppShell /></RequireAuth>,
      children: [
        { path: "/research", element: page(<HistoryPage />) },
        { path: "/research/new", element: page(<NewResearchPage />) },
        { path: "/research/:jobId", element: page(<ResearchPage />) },
        { path: "/reports", element: page(<ReportsPage />) },
        { path: "/reports/:reportId", element: page(<ReportPage />) },
        { path: "/api-key", element: page(<ApiKeyPage />) },
        { path: "/settings", element: page(<SettingsPage />) },
        { path: "*", element: <Navigate to="/" replace /> },
      ],
    },
  ]);
}

