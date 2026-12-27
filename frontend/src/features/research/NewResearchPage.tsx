import { useQueryClient } from "@tanstack/react-query";
import { Lightbulb, Sparkles } from "lucide-react";
import { type FormEvent, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { usePageCrumbs } from "@/components/layout/pageContext";
import { useToast } from "@/components/ui/overlay";
import { Button, Field, Input, Panel, Textarea } from "@/components/ui/primitives";
import { keys } from "@/hooks/queries";
import { describeError } from "@/lib/api/client";
import { normaliseTopic } from "@/lib/format";
import { jobsApi } from "@/lib/api/endpoints";
import { cx } from "@/lib/cx";

const TOPIC_MAX = 500;
const DESCRIPTION_MAX = 4000;

const EXAMPLES = [
  { topic: "Residential heat pump adoption in Germany, 2023–2025",
    description: "How many installations per year, which subsidy programmes drove them, and "
      + "where official and industry figures disagree." },
  { topic: "Perovskite–silicon tandem solar cell efficiency records",
    description: "Certified records since 2020, which labs set them, and how close the cells "
      + "are to commercial modules." },
  { topic: "Microplastics in municipal drinking water",
    description: "Measured concentrations in recent peer-reviewed studies, detection methods, "
      + "and regulatory limits that exist today." },
];

const GUIDANCE = [
  "Name the subject, place and time period (e.g. “in Germany, 2023–2025”).",
  "Say what you want measured or compared; figures make conflicts detectable.",
  "Keep one research focus per job; the Planner turns it into 2–5 questions.",
];

function newKey(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID()
    : `k-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export default function NewResearchPage() {
  usePageCrumbs([{ label: "Research", to: "/research" }, { label: "New research" }]);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const [topic, setTopic] = useState("");
  const [description, setDescription] = useState("");
  const [start, setStart] = useState(true);
  const [busy, setBusy] = useState(false);
  const [touched, setTouched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // one key per draft: a retried submit (timeout, double click) can never create two jobs
  const key = useRef(newKey());

  const clean = normaliseTopic(topic);
  const topicError = touched && clean.length < 3 ? "Describe the topic in at least 3 characters."
    : clean.length > TOPIC_MAX ? `Keep the topic under ${TOPIC_MAX} characters.` : null;
  const descriptionError = description.length > DESCRIPTION_MAX
    ? `Keep the description under ${DESCRIPTION_MAX} characters.` : null;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setTouched(true);
    if (clean.length < 3 || clean.length > TOPIC_MAX || descriptionError || busy) return;
    setBusy(true);
    setError(null);
    try {
      const job = await jobsApi.create({ topic: clean, description: description.trim() || null,
                                         start }, key.current);
      key.current = newKey();
      void qc.invalidateQueries({ queryKey: keys.jobsAll });
      toast.push("ok", start ? "Research created. The Planner is drafting questions."
                             : "Research created.");
      navigate(`/research/${job.id}`);
    } catch (exc) {
      setError(describeError(exc));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto grid max-w-6xl gap-6 px-4 py-8 md:px-8 lg:grid-cols-[1fr_320px]">
      <div>
        <header className="mb-7 border-b border-line pb-6">
          <p className="label">New research</p>
          <h1 className="mt-2 font-serif text-[28px] font-medium tracking-[-0.02em] text-ink md:text-[32px]">
            What should Proof-Loom investigate?
          </h1>
          <p className="mt-2 max-w-xl text-[15px] leading-relaxed text-muted">
            The Planner proposes research questions for you to approve before any source is
            fetched.
          </p>
        </header>
        <form onSubmit={submit} noValidate className="space-y-5">
          {error && <p role="alert" className="rounded-md border border-bad/30 bg-bad-soft px-3
                                               py-2 text-sm text-bad">{error}</p>}
          <Field label="Research topic" htmlFor="topic" error={topicError}
                 hint="A precise subject, place and period."
                 counter={<span className={cx("text-xs", clean.length > TOPIC_MAX ? "text-bad"
                                                                               : "text-faint")}>
                   {clean.length}/{TOPIC_MAX}</span>}>
            <Input id="topic" value={topic} autoFocus aria-invalid={!!topicError}
                   aria-describedby={topicError ? "topic-error" : undefined}
                   placeholder="e.g. Residential heat pump adoption in Germany, 2023–2025"
                   onChange={(e) => setTopic(e.target.value)} />
          </Field>
          <Field label="Description (optional)" htmlFor="description" error={descriptionError}
                 hint="Scope notes: what to measure, compare or exclude."
                 counter={<span className={cx("text-xs", descriptionError ? "text-bad"
                                                                          : "text-faint")}>
                   {description.length}/{DESCRIPTION_MAX}</span>}>
            <Textarea id="description" rows={7} value={description}
                      aria-invalid={!!descriptionError}
                      placeholder="Which figures matter, which sources to prefer, what is out of scope…"
                      onChange={(e) => setDescription(e.target.value)} />
          </Field>
          <label className="flex items-start gap-2.5 text-sm text-ink-soft">
            <input type="checkbox" checked={start} onChange={(e) => setStart(e.target.checked)}
                   className="mt-0.5 size-4 accent-[var(--color-accent)]" />
            <span>Start planning immediately
              <span className="block text-xs text-muted">Otherwise the job waits until you
                resume it.</span></span>
          </label>
          <div className="flex items-center gap-3 pt-2">
            <Button type="submit" variant="primary" loading={busy}
                    icon={<Sparkles className="size-4" />}>Create research</Button>
            <Button variant="ghost" onClick={() => navigate(-1)} disabled={busy}>Cancel</Button>
          </div>
        </form>
      </div>
      <aside className="space-y-4">
        <Panel title="Writing a good topic">
          <ul className="space-y-2.5 text-sm text-ink-soft">
            {GUIDANCE.map((g) => (
              <li key={g} className="flex gap-2"><Lightbulb className="mt-0.5 size-4 shrink-0
                                                                       text-accent-strong" />{g}</li>
            ))}
          </ul>
        </Panel>
        <Panel title="Examples" bodyClassName="p-2">
          <ul>
            {EXAMPLES.map((ex) => (
              <li key={ex.topic}>
                <button type="button" onClick={() => { setTopic(ex.topic); setDescription(ex.description); }}
                        className="w-full rounded-md px-2.5 py-2 text-left hover:bg-raised">
                  <span className="block text-sm text-ink">{ex.topic}</span>
                  <span className="mt-0.5 block text-xs text-muted line-clamp-2">{ex.description}</span>
                </button>
              </li>
            ))}
          </ul>
        </Panel>
      </aside>
    </div>
  );
}
