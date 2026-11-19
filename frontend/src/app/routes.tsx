import { lazy, Suspense } from "react";
import { createBrowserRouter, Navigate } from "react-router-dom";

import { AppShell } from "@/components/layout/AppShell";
import { Spinner } from "@/components/ui/primitives";
import { LoginPage, RegisterPage } from "@/features/auth/AuthPages";
import { RequireAuth } from "@/features/auth/RequireAuth";

const DashboardPage = lazy(() => import("@/features/dashboard/DashboardPage"));
const HistoryPage = lazy(() => import("@/features/dashboard/HistoryPage"));
const NewResearchPage = lazy(() => import("@/features/research/NewResearchPage"));
const ResearchPage = lazy(() => import("@/features/research/ResearchPage"));
const ReportsPage = lazy(() => import("@/features/reports/ReportsPage"));
const ReportPage = lazy(() => import("@/features/reports/ReportPage"));
const SettingsPage = lazy(() => import("@/features/settings/SettingsPage"));

function page(node: React.ReactNode) {
  return <Suspense fallback={<div className="p-8"><Spinner /></div>}>{node}</Suspense>;
}

export function makeRouter() {
  return createBrowserRouter([
    { path: "/login", element: <LoginPage /> },
    { path: "/register", element: <RegisterPage /> },
    {
      element: <RequireAuth><AppShell /></RequireAuth>,
      children: [
        { path: "/", element: page(<DashboardPage />) },
        { path: "/research", element: page(<HistoryPage />) },
        { path: "/research/new", element: page(<NewResearchPage />) },
        { path: "/research/:jobId", element: page(<ResearchPage />) },
        { path: "/reports", element: page(<ReportsPage />) },
        { path: "/reports/:reportId", element: page(<ReportPage />) },
        { path: "/settings", element: page(<SettingsPage />) },
        { path: "*", element: <Navigate to="/" replace /> },
      ],
    },
  ]);
}

