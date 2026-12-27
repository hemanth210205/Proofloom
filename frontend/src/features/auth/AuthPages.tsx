import { Suspense, lazy, useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";

import { AuthModal, type AuthMode } from "@/features/auth/AuthModal";
import { useSession } from "@/stores/session";

const LandingPage = lazy(() => import("@/features/landing/LandingPage"));

function AuthModalRoute({ initialMode }: { initialMode: "login" | "register" }) {
  const session = useSession();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: string } | null)?.from ?? "/";
  const [mode, setMode] = useState<AuthMode>(initialMode);

  if (session) return <Navigate to={from} replace />;

  return (
    <>
      <Suspense fallback={<div className="min-h-screen bg-[#08080a]" />}>
        <LandingPage suppressAuthModal />
      </Suspense>
      <AuthModal
        open
        mode={mode}
        onModeChange={(next) => {
          setMode(next);
          if (next === "login" || next === "register") {
            navigate(next === "login" ? "/login" : "/register", { replace: true, state: location.state });
          }
        }}
        onClose={() => navigate("/", { replace: true })}
        onAuthenticated={() => navigate(from, { replace: true })}
      />
    </>
  );
}

export function LoginPage() {
  return <AuthModalRoute initialMode="login" />;
}

export function RegisterPage() {
  return <AuthModalRoute initialMode="register" />;
}
