// The client-side session: the access token and its expiry. Stored in localStorage so a reload
// keeps the user signed in until the token expires; never logged, never put in a URL. The
// backend uses stateless JWTs without revocation, so "logout" discards the token here.

import { useSyncExternalStore } from "react";

const KEY = "proofloom.session";

export interface Session {
  token: string;
  expiresAt: string;
}

type Listener = () => void;
const listeners = new Set<Listener>();
let current: Session | null = read();

function read(): Session | null {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Session;
    if (!parsed.token || !parsed.expiresAt) return null;
    if (Date.parse(parsed.expiresAt) <= Date.now()) {
      localStorage.removeItem(KEY);
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function emit() {
  for (const l of listeners) l();
}

export const sessionStore = {
  get: (): Session | null => {
    if (current && Date.parse(current.expiresAt) <= Date.now()) {
      sessionStore.clear();
    }
    return current;
  },
  token: (): string | null => sessionStore.get()?.token ?? null,
  set(session: Session) {
    current = session;
    try {
      localStorage.setItem(KEY, JSON.stringify(session));
    } catch {
      /* storage unavailable: the session lives in memory only */
    }
    emit();
  },
  clear() {
    if (current === null) return;
    current = null;
    try {
      localStorage.removeItem(KEY);
    } catch {
      /* ignore */
    }
    emit();
  },
  subscribe(listener: Listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
  /** test helper */
  reload() {
    current = read();
    emit();
  },
};

export function useSession(): Session | null {
  return useSyncExternalStore(sessionStore.subscribe, sessionStore.get, sessionStore.get);
}
