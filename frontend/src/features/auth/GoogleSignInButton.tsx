import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { describeError } from "@/lib/api/client";
import { authApi } from "@/lib/api/endpoints";
import { sessionStore } from "@/stores/session";

interface GoogleCredentialResponse {
  credential?: string;
}

interface GoogleAccountsId {
  initialize: (config: {
    client_id: string;
    callback: (response: GoogleCredentialResponse) => void;
  }) => void;
  renderButton: (
    parent: HTMLElement,
    options: { theme?: string; size?: string; width?: number; text?: string },
  ) => void;
}

declare global {
  interface Window {
    google?: { accounts?: { id?: GoogleAccountsId } };
  }
}

const GSI_SRC = "https://accounts.google.com/gsi/client";

function loadGoogleScript(): Promise<void> {
  if (window.google?.accounts?.id) return Promise.resolve();
  const existing = document.querySelector<HTMLScriptElement>(`script[src="${GSI_SRC}"]`);
  if (existing) {
    return new Promise((resolve, reject) => {
      existing.addEventListener("load", () => resolve(), { once: true });
      existing.addEventListener("error", () => reject(new Error("Failed to load Google Sign-In")), { once: true });
    });
  }
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = GSI_SRC;
    script.async = true;
    script.defer = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error("Failed to load Google Sign-In"));
    document.head.appendChild(script);
  });
}

export function GoogleSignInButton({ onSuccess, onError }: {
  onSuccess: () => void;
  onError: (message: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const providers = useQuery({
    queryKey: ["auth", "providers"],
    queryFn: ({ signal }) => authApi.providers({ signal }),
    staleTime: Infinity,
    retry: false,
  });
  const clientId = providers.data?.google_client_id ?? null;

  useEffect(() => {
    if (!clientId || !containerRef.current) return;
    let cancelled = false;
    const el = containerRef.current;

    loadGoogleScript()
      .then(() => {
        if (cancelled || !window.google?.accounts?.id) return;
        el.innerHTML = "";
        window.google.accounts.id.initialize({
          client_id: clientId,
          callback: async (response) => {
            if (!response.credential) {
              onError("Google sign-in did not return a credential.");
              return;
            }
            try {
              const token = await authApi.googleLogin(response.credential);
              sessionStore.set({ token: token.access_token, expiresAt: token.expires_at });
              onSuccess();
            } catch (exc) {
              onError(describeError(exc));
            }
          },
        });
        window.google.accounts.id.renderButton(el, {
          theme: "outline",
          size: "large",
          width: el.offsetWidth || 360,
          text: "continue_with",
        });
      })
      .catch((exc) => {
        if (!cancelled) onError(describeError(exc));
      });

    return () => {
      cancelled = true;
    };
  }, [clientId, onError, onSuccess]);

  if (!clientId) return null;

  return (
    <div className="mt-5">
      <div className="relative mb-4 flex items-center">
        <div className="grow border-t border-line" />
        <span className="mx-3 text-xs uppercase tracking-wider text-faint">or</span>
        <div className="grow border-t border-line" />
      </div>
      <div ref={containerRef} className="flex justify-center" data-testid="google-signin-button" />
    </div>
  );
}
