import { useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, Trash2 } from "lucide-react";
import { type FormEvent, useState } from "react";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { useToast } from "@/components/ui/overlay";
import { Button, Field, Input, Panel, Skeleton } from "@/components/ui/primitives";
import { describeError } from "@/lib/api/client";
import { authApi } from "@/lib/api/endpoints";

const DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite";

export default function ApiKeyPage() {
  usePageCrumbs([{ label: "API Key" }]);
  const qc = useQueryClient();
  const toast = useToast();
  const keyStatus = useQuery({
    queryKey: ["auth", "llm-key"],
    queryFn: ({ signal }) => authApi.getLlmKey({ signal }),
  });
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState(DEFAULT_GEMINI_MODEL);
  const [busy, setBusy] = useState(false);

  async function save(e: FormEvent) {
    e.preventDefault();
    const cleaned = apiKey.trim();
    if (cleaned.length < 10) {
      toast.push("bad", "Enter a valid Gemini API key.");
      return;
    }
    setBusy(true);
    try {
      const updated = await authApi.saveLlmKey(cleaned, model.trim() || DEFAULT_GEMINI_MODEL);
      qc.setQueryData(["auth", "llm-key"], updated);
      setApiKey("");
      toast.push("ok", "Your Gemini API key has been encrypted and saved.");
    } catch (err) {
      toast.push("bad", describeError(err));
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    setBusy(true);
    try {
      await authApi.deleteLlmKey();
      qc.setQueryData(["auth", "llm-key"], {
        configured: false,
        provider: null,
        model: null,
        key_hint: null,
      });
      toast.push("info", "Saved API key removed.");
    } catch (err) {
      toast.push("bad", describeError(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-6 px-5 py-9 md:px-10">
      <header>
        <p className="label">Bring your own key</p>
        <h1 className="mt-2 font-serif text-[32px] font-medium tracking-[-0.025em] text-ink">
          API Key
        </h1>
        <p className="mt-1.5 text-[15px] leading-relaxed text-muted">
          Connect your own Google Gemini API key so every research job runs under your own quota
          and billing. Keys are encrypted at rest and never displayed in plaintext.
        </p>
      </header>

      <Panel title="Current key">
        {keyStatus.isLoading && <Skeleton className="h-10 w-full rounded-xl" />}
        {keyStatus.data && (
          <div className="flex flex-wrap items-center justify-between gap-3 text-[14px]">
            <div className="flex items-center gap-2.5">
              <KeyRound className="size-4 text-ink-soft" aria-hidden />
              {keyStatus.data.configured ? (
                <span className="text-ink">
                  Gemini key active{" "}
                  <span className="font-mono text-xs text-muted">
                    ({keyStatus.data.key_hint} · {keyStatus.data.model})
                  </span>
                </span>
              ) : (
                <span className="text-muted">No personal API key configured.</span>
              )}
            </div>
            {keyStatus.data.configured && (
              <Button
                variant="danger"
                size="sm"
                disabled={busy}
                icon={<Trash2 className="size-3.5" />}
                onClick={remove}
              >
                Remove
              </Button>
            )}
          </div>
        )}
      </Panel>

      <Panel title={keyStatus.data?.configured ? "Replace key" : "Add Gemini key"}>
        <form onSubmit={save} className="space-y-4">
          <Field
            label="Gemini API key"
            htmlFor="byok-gemini-key"
            hint="Create a key in Google AI Studio (aistudio.google.com/apikey)."
          >
            <Input
              id="byok-gemini-key"
              type="password"
              autoComplete="off"
              placeholder="AIza…"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
          </Field>
          <Field label="Model" htmlFor="byok-gemini-model" hint="Default: gemini-3.5-flash-lite">
            <Input
              id="byok-gemini-model"
              value={model}
              onChange={(e) => setModel(e.target.value)}
            />
          </Field>
          <Button type="submit" variant="primary" loading={busy}>
            Save API key
          </Button>
        </form>
      </Panel>
    </div>
  );
}
