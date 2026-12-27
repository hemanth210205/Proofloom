import { CheckCircle2, FileText, GitBranch, Layers, ShieldAlert, Sparkles } from "lucide-react";

import { PIPELINE_STAGES, REPORT_SECTIONS, SOURCE_ITEMS, VERIFICATION_CLAIMS } from "@/features/landing/landingData";

/**
 * Lightweight architectural visual fallback shown for prefers-reduced-motion users,
 * mobile low-power devices, or if WebGL initialization fails.
 */
export function StaticSceneCard({ sceneId }: { sceneId: string }) {
  if (sceneId === "sources") {
    return (
      <div className="grid grid-cols-2 gap-2.5 rounded-xl border border-white/10 bg-[#111115]/85 p-4 backdrop-blur-sm">
        {SOURCE_ITEMS.slice(0, 6).map((item) => (
          <div key={item.id} className="rounded-lg border border-white/[0.08] bg-[#16161b] p-3">
            <span className="font-mono text-[10px] tracking-[0.14em]" style={{ color: item.accent }}>
              {item.kind}
            </span>
            <p className="mt-1.5 text-xs font-medium text-[#ece8e1]">{item.title}</p>
            <p className="mt-0.5 font-mono text-[10px] text-[#8d877e]">{item.meta}</p>
          </div>
        ))}
      </div>
    );
  }

  if (sceneId === "extraction") {
    return (
      <div className="space-y-3 rounded-xl border border-white/10 bg-[#111115]/85 p-5 backdrop-blur-sm">
        <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.16em] text-[#c8b48c]">
          <Layers className="size-3.5" />
          Extraction Pass
        </div>
        <div className="space-y-2 rounded-lg border border-white/[0.07] bg-[#f2eee5] p-4 text-[#1d1a16]">
          <p className="font-serif text-sm font-semibold">Empirical Findings</p>
          <p className="rounded bg-[#c8b48c]/35 px-2 py-1 text-xs">
            Certified efficiency reached 33.9% under standard test conditions. <span className="font-mono font-semibold">[1]</span>
          </p>
          <p className="rounded bg-[#4fb286]/25 px-2 py-1 text-xs">
            Source hashes frozen across all cited passages at synthesis time. <span className="font-mono font-semibold">[2]</span>
          </p>
        </div>
      </div>
    );
  }

  if (sceneId === "pipeline") {
    return (
      <div className="space-y-2 rounded-xl border border-white/10 bg-[#111115]/85 p-4 backdrop-blur-sm">
        <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.16em] text-[#c8b48c]">
          <GitBranch className="size-3.5" />
          Orchestrated Workflow
        </div>
        {PIPELINE_STAGES.map((stage) => (
          <div key={stage.index} className="flex items-start gap-3 rounded-lg border border-white/[0.06] bg-[#16161b] px-3 py-2">
            <span className="font-mono text-[10px] text-[#c8b48c]">{stage.index}</span>
            <div>
              <p className="text-xs font-medium text-[#ece8e1]">{stage.name}</p>
              <p className="text-[11px] text-[#8d877e]">{stage.detail}</p>
            </div>
          </div>
        ))}
      </div>
    );
  }

  if (sceneId === "verification") {
    return (
      <div className="space-y-2.5 rounded-xl border border-white/10 bg-[#111115]/85 p-4 backdrop-blur-sm">
        {VERIFICATION_CLAIMS.map((claim) => (
          <div key={claim.label} className="rounded-lg border border-white/[0.08] bg-[#16161b] p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[10px] tracking-[0.14em] text-[#9c9589]">{claim.label}</span>
              {claim.status === "conflict" ? (
                <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[#d9a441]">
                  <ShieldAlert className="size-3" /> Conflict disclosed
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[#4fb286]">
                  <CheckCircle2 className="size-3" /> Verified
                </span>
              )}
            </div>
            <p className="mt-1.5 text-xs text-[#ece8e1]">{claim.text}</p>
            <p className="mt-1 font-mono text-[10px] text-[#8d877e]">{claim.sources.join("  ·  ")}</p>
          </div>
        ))}
      </div>
    );
  }

  if (sceneId === "report") {
    return (
      <div className="rounded-xl border border-[#c8b48c]/25 bg-[#f4f0e8] p-5 text-[#181512]">
        <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.16em] text-[#7a6440]">
          <FileText className="size-3.5" />
          Final Research Report
        </div>
        <div className="mt-4 space-y-2">
          {REPORT_SECTIONS.map((sec, idx) => (
            <div key={sec} className="flex items-center gap-3 border-b border-black/10 pb-2 text-xs last:border-0">
              <span className="font-mono text-[10px] text-[#8a7550]">0{idx + 1}</span>
              <span className="font-medium">{sec}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-[#c8b48c]/25 bg-[#111115]/85 p-6 backdrop-blur-sm">
      <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.16em] text-[#c8b48c]">
        <Sparkles className="size-3.5" />
        Evidence-Grounded Dossier
      </div>
      <div className="mt-4 space-y-2.5">
        <div className="h-3 w-3/4 rounded bg-white/15" />
        <div className="h-2.5 w-full rounded bg-white/10" />
        <div className="h-2.5 w-5/6 rounded bg-[#c8b48c]/30" />
        <div className="h-2.5 w-2/3 rounded bg-[#4fb286]/25" />
      </div>
    </div>
  );
}
