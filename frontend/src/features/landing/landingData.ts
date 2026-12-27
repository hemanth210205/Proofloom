export interface SceneDefinition {
  id: string;
  index: string;
  eyebrow: string;
  headline: string;
  body: string;
  align: "left" | "right" | "center";
}

export const SCENES: SceneDefinition[] = [
  {
    id: "hero",
    index: "01",
    eyebrow: "Proof-Loom Studio",
    headline: "Research deeper. Think clearer. Prove everything.",
    body: "An intelligent research workspace that transforms scattered information into structured, evidence-backed knowledge.",
    align: "left",
  },
  {
    id: "sources",
    index: "02",
    eyebrow: "Source Convergence",
    headline: "Every source. One research workspace.",
    body: "Bring scattered knowledge together without losing where it came from.",
    align: "right",
  },
  {
    id: "extraction",
    index: "03",
    eyebrow: "Knowledge Extraction",
    headline: "Don't just collect documents. Extract knowledge.",
    body: "Extract relevant passages, claims, references and supporting evidence from your research materials.",
    align: "left",
  },
  {
    id: "pipeline",
    index: "04",
    eyebrow: "Multi-Agent Pipeline",
    headline: "Research is a process. Not a single AI response.",
    body: "An orchestrated research pipeline breaks complex questions into tasks, gathers evidence and evaluates findings.",
    align: "right",
  },
  {
    id: "verification",
    index: "05",
    eyebrow: "Evidence Verification",
    headline: "Every claim must earn its place.",
    body: "Trace statements back to their sources, inspect supporting passages and surface conflicting evidence instead of hiding uncertainty.",
    align: "left",
  },
  {
    id: "report",
    index: "06",
    eyebrow: "Structured Synthesis",
    headline: "From scattered information to defensible conclusions.",
    body: "Generate structured research reports grounded in traceable evidence.",
    align: "right",
  },
  {
    id: "cta",
    index: "07",
    eyebrow: "Begin",
    headline: "Your next research project starts here.",
    body: "Stop switching between documents, tabs and disconnected sources. Bring your entire research workflow into ProofLoom.",
    align: "center",
  },
];

export interface SourceItem {
  id: string;
  kind: string;
  title: string;
  meta: string;
  accent: string;
  startPos: [number, number, number];
  startRot: [number, number, number];
  endPos: [number, number, number];
  endRot: [number, number, number];
}

export const SOURCE_ITEMS: SourceItem[] = [
  {
    id: "paper",
    kind: "PAPER",
    title: "Thermal Efficiency in Tandem Cells",
    meta: "Nature Energy · 2025",
    accent: "#c8b48c",
    startPos: [-6.8, 2.8, -1.8],
    startRot: [0.3, 0.7, -0.25],
    endPos: [-2.15, 1.05, 0.15],
    endRot: [0.05, 0.34, -0.04],
  },
  {
    id: "pdf",
    kind: "PDF",
    title: "Annual Grid Outlook 2025.pdf",
    meta: "148 pages · Section 4.2",
    accent: "#a4adb8",
    startPos: [6.5, 2.2, -1.2],
    startRot: [-0.25, -0.6, 0.18],
    endPos: [2.1, 1.15, -0.2],
    endRot: [0.04, -0.32, 0.03],
  },
  {
    id: "journal",
    kind: "JOURNAL",
    title: "IEEE Trans. Power Systems",
    meta: "Vol. 40, Issue 2 · Peer-reviewed",
    accent: "#c8b48c",
    startPos: [-7.2, -1.4, -2.5],
    startRot: [-0.2, 0.8, 0.15],
    endPos: [-2.35, -0.85, -0.15],
    endRot: [-0.04, 0.38, 0.02],
  },
  {
    id: "article",
    kind: "WEB ARTICLE",
    title: "Regional Adoption Benchmark",
    meta: "iea.org · Captured snapshot",
    accent: "#88a8b8",
    startPos: [7.0, -2.0, -2.0],
    startRot: [0.22, -0.75, -0.12],
    endPos: [2.25, -0.75, 0.2],
    endRot: [-0.05, -0.35, -0.02],
  },
  {
    id: "url",
    kind: "URL",
    title: "doi.org/10.1038/s41560-025",
    meta: "Canonical source frozen",
    accent: "#4fb286",
    startPos: [-4.0, 4.6, -3.2],
    startRot: [0.45, 0.25, -0.2],
    endPos: [-0.95, 1.65, -0.5],
    endRot: [0.08, 0.12, -0.02],
  },
  {
    id: "reference",
    kind: "REFERENCE",
    title: "Primary Appendix Tables B1–B4",
    meta: "Raw observations · SHA-256",
    accent: "#a4adb8",
    startPos: [4.2, 4.3, -3.0],
    startRot: [-0.35, -0.3, 0.22],
    endPos: [1.05, 1.6, -0.55],
    endRot: [0.08, -0.14, 0.02],
  },
  {
    id: "report",
    kind: "PRIOR REPORT",
    title: "Baseline Synthesis Rev. 3",
    meta: "Internal archive · Cited",
    accent: "#d9a441",
    startPos: [0.4, -4.8, -2.6],
    startRot: [0.5, 0.15, -0.1],
    endPos: [0.0, -1.65, -0.3],
    endRot: [-0.1, 0.0, 0.0],
  },
];

export interface PipelineStage {
  index: string;
  name: string;
  detail: string;
}

export const PIPELINE_STAGES: PipelineStage[] = [
  { index: "01", name: "Research planning", detail: "Decomposes topic into focused questions for approval." },
  { index: "02", name: "Source discovery", detail: "Queries independent web and publication sources." },
  { index: "03", name: "Content extraction", detail: "Cleans, segments, and normalizes fetched pages." },
  { index: "04", name: "Evidence retrieval", detail: "Ranks candidate passages with verifiable provenance." },
  { index: "05", name: "Claim analysis", detail: "Maps draft statements to exact supporting spans." },
  { index: "06", name: "Cross-source verification", detail: "Flags numeric conflicts and unsupported assertions." },
  { index: "07", name: "Report generation", detail: "Compiles structured revisions with immutable citations." },
];

export const VERIFICATION_CLAIMS = [
  {
    label: "Claim 01",
    status: "supported" as const,
    text: "Certified tandem efficiency reached 33.9% under standard test conditions.",
    sources: ["[1] Nature Energy", "[3] NREL Chart"],
  },
  {
    label: "Claim 02",
    status: "conflict" as const,
    text: "Annual deployment reported as 1,240 units (official) vs 980 units (industry).",
    sources: ["[2] Annual Outlook", "[4] Regional Survey"],
  },
  {
    label: "Claim 03",
    status: "supported" as const,
    text: "Approval binds to the exact plan, passages, and revision snapshot.",
    sources: ["[5] Audit Record", "[6] Source Hash"],
  },
];

export const REPORT_SECTIONS = [
  "Executive summary",
  "Research findings",
  "Key insights",
  "Supporting evidence",
  "Inline citations",
  "Source references",
  "Conclusions",
];
