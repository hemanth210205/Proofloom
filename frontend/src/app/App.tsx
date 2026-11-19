import { QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { RouterProvider } from "react-router-dom";

import { makeQueryClient } from "@/app/queryClient";
import { makeRouter } from "@/app/routes";
import { ToastProvider } from "@/components/ui/overlay";
import { configureClient } from "@/lib/api/client";
import { sessionStore } from "@/stores/session";

export function App() {
  const [queryClient] = useState(() => {
    const qc = makeQueryClient();
    configureClient({
      token: sessionStore.token,
      onUnauthorized: () => {           // expired or invalid token: sign out everywhere
        sessionStore.clear();
        qc.clear();
      },
    });
    return qc;
  });
  const [router] = useState(makeRouter);
  return (
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <RouterProvider router={router} />
      </ToastProvider>
    </QueryClientProvider>
  );
}
