import { createContext, type ReactNode, useContext, useEffect, useMemo, useState } from "react";

export interface Crumb {
  label: string;
  to?: string;
}

interface PageContextValue {
  crumbs: Crumb[];
  setCrumbs: (crumbs: Crumb[]) => void;
}

const PageContext = createContext<PageContextValue>({ crumbs: [], setCrumbs: () => undefined });

export function PageProvider({ children }: { children: ReactNode }) {
  const [crumbs, setCrumbs] = useState<Crumb[]>([]);
  const value = useMemo(() => ({ crumbs, setCrumbs }), [crumbs]);
  return <PageContext.Provider value={value}>{children}</PageContext.Provider>;
}

// eslint-disable-next-line react-refresh/only-export-components
export function useCrumbs(): Crumb[] {
  return useContext(PageContext).crumbs;
}

/** Set the top bar breadcrumbs (and the document title) for the current page. */
// eslint-disable-next-line react-refresh/only-export-components
export function usePageCrumbs(crumbs: Crumb[]) {
  const { setCrumbs } = useContext(PageContext);
  const signature = JSON.stringify(crumbs);
  useEffect(() => {
    const parsed = JSON.parse(signature) as Crumb[];
    setCrumbs(parsed);
    const last = parsed[parsed.length - 1];
    document.title = last ? `${last.label} · Proof-Loom Studio` : "Proof-Loom Studio";
  }, [signature, setCrumbs]);
}
