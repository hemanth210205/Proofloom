import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { LoginPage, RegisterPage } from "@/features/auth/AuthPages";
import { RequireAuth } from "@/features/auth/RequireAuth";
import { configureClient } from "@/lib/api/client";
import { sessionStore } from "@/stores/session";
import { mockApi, renderApp } from "@/test/utils";

const TOKEN = { access_token: "jwt-123", token_type: "bearer",
                expires_at: new Date(Date.now() + 3600_000).toISOString() };

describe("authentication", () => {
  it("logs in, stores the session and leaves the login page", async () => {
    sessionStore.clear();
    configureClient({ token: sessionStore.token, onUnauthorized: () => sessionStore.clear() });
    const api = mockApi({ "POST /auth/login": () => ({ body: TOKEN }) });
    renderApp(<LoginPage />, { route: "/login", path: "/login" });
    await userEvent.type(screen.getByLabelText("Email"), "ada@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "correct horse");
    await userEvent.click(screen.getByRole("button", { name: /sign in/i }));
    expect(await screen.findByTestId("elsewhere")).toBeInTheDocument();
    expect(sessionStore.token()).toBe("jwt-123");
    const loginCall = api.calls.find((c) => c.url === "/auth/login")!;
    expect(loginCall.body).toEqual({ email: "ada@example.com", password: "correct horse" });
    expect(loginCall.headers.Authorization).toBeUndefined();
    expect(JSON.stringify(api.calls)).not.toContain("jwt-123");   // never sent back in a URL
  });

  it("shows a clear message for wrong credentials and validates input", async () => {
    sessionStore.clear();
    mockApi({ "POST /auth/login": () => ({ status: 401, body: { error: {
      code: "unauthorized", message: "Invalid credentials", details: null } } }) });
    renderApp(<LoginPage />, { route: "/login", path: "/login" });
    await userEvent.click(screen.getByRole("button", { name: /sign in/i }));
    expect(screen.getByText("Enter a valid email address.")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Email"), "ada@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "wrong");
    await userEvent.click(screen.getByRole("button", { name: /sign in/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect email or password.");
    expect(sessionStore.token()).toBeNull();
  });

  it("registers, then signs in automatically", async () => {
    sessionStore.clear();
    const api = mockApi({
      "POST /auth/register": () => ({ status: 201, body: { id: "u1" } }),
      "POST /auth/login": () => ({ body: TOKEN }),
    });
    renderApp(<RegisterPage />, { route: "/register", path: "/register" });
    await userEvent.type(screen.getByLabelText("Email"), "ada@example.com");
    await userEvent.type(screen.getByLabelText("Password"), "short");
    await userEvent.type(screen.getByLabelText("Confirm password"), "short");
    await userEvent.click(screen.getByRole("button", { name: /create account/i }));
    expect(screen.getByText("Use 8 to 128 characters.")).toBeInTheDocument();
    expect(api.calls.filter((c) => c.url !== "/auth/providers")).toHaveLength(0);
    await userEvent.clear(screen.getByLabelText("Password"));
    await userEvent.type(screen.getByLabelText("Password"), "correct horse");
    await userEvent.clear(screen.getByLabelText("Confirm password"));
    await userEvent.type(screen.getByLabelText("Confirm password"), "correct horse");
    await userEvent.click(screen.getByRole("button", { name: /create account/i }));
    expect(await screen.findByTestId("elsewhere")).toBeInTheDocument();
    expect(api.calls.filter((c) => c.url !== "/auth/providers").map((c) => c.url))
      .toEqual(["/auth/register", "/auth/login"]);
  });

  it("protects routes and redirects to login without a session", () => {
    sessionStore.clear();
    renderApp(<RequireAuth><p>secret</p></RequireAuth>, { route: "/reports", path: "/reports" });
    expect(screen.queryByText("secret")).not.toBeInTheDocument();
    expect(screen.getByTestId("elsewhere")).toBeInTheDocument();       // went to /login
  });

  it("discards an expired stored session", () => {
    localStorage.setItem("proofloom.session", JSON.stringify({
      token: "old", expiresAt: new Date(Date.now() - 1000).toISOString() }));
    sessionStore.reload();
    expect(sessionStore.get()).toBeNull();
    expect(localStorage.getItem("proofloom.session")).toBeNull();
  });

  it("signs in with Google when a Google Client ID is configured", async () => {
    let gsiCallback: ((res: { credential?: string }) => void) | undefined;
    window.google = {
      accounts: {
        id: {
          initialize: ({ callback }) => { gsiCallback = callback; },
          renderButton: (el) => {
            const btn = document.createElement("button");
            btn.textContent = "Continue with Google";
            btn.type = "button";
            btn.onclick = () => gsiCallback?.({ credential: "google-id-token" });
            el.appendChild(btn);
          },
        },
      },
    };
    try {
      const api = mockApi({
        "GET /auth/providers": () => ({ body: { google_client_id: "client-123" } }),
        "POST /auth/google": () => ({
          body: { access_token: "g-jwt", expires_at: new Date(Date.now() + 3600_000).toISOString() },
        }),
      });
      renderApp(<LoginPage />, { route: "/login", path: "/login" });
      const btn = await screen.findByRole("button", { name: /continue with google/i });
      await userEvent.click(btn);
      expect(await screen.findByTestId("elsewhere")).toBeInTheDocument();
      expect(sessionStore.get()?.token).toBe("g-jwt");
      const googleCall = api.calls.find((c) => c.url === "/auth/google");
      expect(googleCall?.body).toEqual({ credential: "google-id-token" });
    } finally {
      delete window.google;
    }
  });
});
