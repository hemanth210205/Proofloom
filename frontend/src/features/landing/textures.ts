import * as THREE from "three";

const MAX_ANISOTROPY = 4;

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  return [canvas, ctx];
}

function finalize(canvas: HTMLCanvasElement): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = MAX_ANISOTROPY;
  tex.needsUpdate = true;
  return tex;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawTextLines(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  widths: number[],
  lineHeight: number,
  color: string,
  thickness = 5,
) {
  ctx.fillStyle = color;
  widths.forEach((w, idx) => {
    ctx.fillRect(x, y + idx * lineHeight, w, thickness);
  });
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  maxWidth: number,
  lineHeight: number,
  maxLines = 3,
) {
  const words = text.split(" ");
  let line = "";
  let currentY = y;
  let count = 0;
  for (let n = 0; n < words.length; n++) {
    const test = line ? `${line} ${words[n]}` : words[n]!;
    if (ctx.measureText(test).width > maxWidth && line) {
      ctx.fillText(line, x, currentY);
      line = words[n]!;
      currentY += lineHeight;
      count++;
      if (count >= maxLines - 1) {
        const rest = words.slice(n).join(" ");
        ctx.fillText(rest.length > 34 ? `${rest.slice(0, 32)}…` : rest, x, currentY);
        return;
      }
    } else {
      line = test;
    }
  }
  if (line) ctx.fillText(line, x, currentY);
}

/** Realistic editorial cover page for the central hero dossier. */
export function createHeroPaperTexture(): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(768, 1024);

  // Warm ivory-graphite archival paper tone
  const bg = ctx.createLinearGradient(0, 0, 0, 1024);
  bg.addColorStop(0, "#f2eee6");
  bg.addColorStop(1, "#e7e1d5");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 768, 1024);

  // Subtle paper border
  ctx.strokeStyle = "rgba(28, 25, 22, 0.14)";
  ctx.lineWidth = 2;
  ctx.strokeRect(38, 38, 692, 948);

  // Top metadata rule
  ctx.fillStyle = "#5d564c";
  ctx.font = '600 18px "JetBrains Mono", monospace';
  ctx.fillText("PROOF-LOOM DOSSIER  ·  REV. 04", 72, 92);
  ctx.fillStyle = "#8a7550";
  ctx.fillText("VERIFIED", 588, 92);

  ctx.fillStyle = "#1d1a16";
  ctx.fillRect(72, 114, 624, 2);

  // Title
  ctx.fillStyle = "#151310";
  ctx.font = '600 44px "Source Serif 4", Georgia, serif';
  ctx.fillText("Evidence-Grounded", 72, 190);
  ctx.fillText("Comparative Synthesis", 72, 242);

  ctx.fillStyle = "#625a4f";
  ctx.font = '400 20px "Inter", sans-serif';
  ctx.fillText("Cross-source verification & provenance ledger", 72, 286);

  // Abstract box
  ctx.fillStyle = "rgba(200, 180, 140, 0.16)";
  ctx.fillRect(72, 326, 624, 140);
  ctx.fillStyle = "#8a7550";
  ctx.fillRect(72, 326, 4, 140);
  ctx.fillStyle = "#3f3a32";
  ctx.font = '600 14px "JetBrains Mono", monospace';
  ctx.fillText("ABSTRACT", 96, 358);
  drawTextLines(ctx, 96, 380, [560, 540, 520, 410], 22, "rgba(28, 25, 22, 0.52)", 6);

  // Two-column body
  ctx.fillStyle = "#2b2722";
  ctx.font = '600 16px "Inter", sans-serif';
  ctx.fillText("1. Primary Findings", 72, 520);
  drawTextLines(ctx, 72, 544, [286, 272, 280, 260, 284, 232], 20, "rgba(28, 25, 22, 0.42)", 5);

  // Citation highlight band inside left column
  ctx.fillStyle = "rgba(79, 178, 134, 0.24)";
  ctx.fillRect(68, 579, 294, 20);
  ctx.fillStyle = "#1f6e4c";
  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillText("[1]", 332, 594);

  ctx.fillStyle = "#2b2722";
  ctx.font = '600 16px "Inter", sans-serif';
  ctx.fillText("2. Disclosed Variance", 404, 520);
  drawTextLines(ctx, 404, 544, [288, 274, 266, 282, 250, 210], 20, "rgba(28, 25, 22, 0.42)", 5);

  ctx.fillStyle = "rgba(217, 164, 65, 0.28)";
  ctx.fillRect(400, 599, 284, 20);
  ctx.fillStyle = "#8f6110";
  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillText("[2]", 652, 614);

  // Mini data comparison chart
  ctx.fillStyle = "rgba(22, 20, 18, 0.05)";
  ctx.fillRect(72, 704, 624, 176);
  ctx.strokeStyle = "rgba(22, 20, 18, 0.14)";
  ctx.lineWidth = 1;
  ctx.strokeRect(72, 704, 624, 176);

  ctx.fillStyle = "#4d473e";
  ctx.font = '600 13px "JetBrains Mono", monospace';
  ctx.fillText("FIG. 01 — SOURCE CONVERGENCE MATRIX", 96, 736);

  const barHeights = [52, 76, 62, 92, 68, 84, 104, 88];
  barHeights.forEach((h, i) => {
    const x = 104 + i * 70;
    const y = 852 - h;
    ctx.fillStyle = i === 3 || i === 6 ? "#1f6e4c" : i === 5 ? "#b58428" : "#3a352e";
    ctx.fillRect(x, y, 42, h);
  });
  ctx.fillStyle = "rgba(28, 25, 22, 0.35)";
  ctx.fillRect(96, 852, 576, 2);

  // Footer
  ctx.fillStyle = "#71695d";
  ctx.font = '400 13px "JetBrains Mono", monospace';
  ctx.fillText("SHA-256: 9f4a…c21d  ·  7 CITATIONS FROZEN", 72, 938);
  ctx.fillText("01 / 06", 636, 938);

  return finalize(canvas);
}

/** Tailored dark-editorial source card texture for Scene 2. */
export function createSourceCardTexture(kind: string, title: string, meta: string, accent: string): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(512, 640);

  ctx.fillStyle = "#16161a";
  ctx.fillRect(0, 0, 512, 640);

  // Subtle top accent strip
  ctx.fillStyle = accent;
  ctx.fillRect(0, 0, 512, 8);

  // Inner border
  ctx.strokeStyle = "rgba(240, 236, 228, 0.14)";
  ctx.lineWidth = 2;
  ctx.strokeRect(20, 24, 472, 592);

  // Kind pill
  drawRoundedRect(ctx, 44, 52, 168, 34, 4);
  ctx.fillStyle = "rgba(240, 236, 228, 0.08)";
  ctx.fill();
  ctx.fillStyle = accent;
  ctx.font = '600 16px "JetBrains Mono", monospace';
  ctx.fillText(kind, 60, 75);

  // Title
  ctx.fillStyle = "#f0ece4";
  ctx.font = '600 32px "Source Serif 4", Georgia, serif';
  wrapText(ctx, title, 44, 152, 424, 42, 3);

  // Metadata
  ctx.fillStyle = "#9d968b";
  ctx.font = '400 19px "JetBrains Mono", monospace';
  ctx.fillText(meta, 44, 290);

  // Divider
  ctx.fillStyle = "rgba(240, 236, 228, 0.12)";
  ctx.fillRect(44, 322, 424, 2);

  // Body lines representing realistic document content
  drawTextLines(ctx, 44, 360, [410, 384, 420, 340], 26, "rgba(240, 236, 228, 0.24)", 6);
  drawTextLines(ctx, 44, 492, [392, 360, 286], 26, "rgba(240, 236, 228, 0.16)", 6);

  // Citation footer tag
  ctx.fillStyle = accent;
  ctx.font = '500 15px "JetBrains Mono", monospace';
  ctx.fillText("CAPTURED · IMMUTABLE REF", 44, 588);

  return finalize(canvas);
}

/** Realistic page texture for Scene 3 extraction sequence. */
export function createExtractionPageTexture(variant: "source" | "highlighted" | "citations"): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(640, 860);

  ctx.fillStyle = variant === "source" ? "#ece7dc" : "#f2eee5";
  ctx.fillRect(0, 0, 640, 860);

  ctx.strokeStyle = "rgba(24, 22, 18, 0.14)";
  ctx.lineWidth = 2;
  ctx.strokeRect(28, 28, 584, 804);

  ctx.fillStyle = "#5c554a";
  ctx.font = '600 15px "JetBrains Mono", monospace';
  ctx.fillText(
    variant === "source"
      ? "SOURCE DOCUMENT  ·  PAGE 04"
      : variant === "highlighted"
        ? "EXTRACTION PASS  ·  KEY CLAIMS"
        : "CITATION INDEX  ·  PROVENANCE",
    56,
    78,
  );
  ctx.fillStyle = "#1c1916";
  ctx.fillRect(56, 96, 528, 2);

  if (variant === "citations") {
    const refs = [
      ["[1]", "Primary efficiency table", "p. 14 · hash verified"],
      ["[2]", "Regional deployment count", "p. 22 · variance noted"],
      ["[3]", "Peer-reviewed baseline", "p. 08 · hash verified"],
      ["[4]", "Industry survey appendix", "p. 41 · cross-checked"],
    ];
    refs.forEach(([id, title, note], i) => {
      const y = 148 + i * 150;
      ctx.fillStyle = i === 1 ? "rgba(217, 164, 65, 0.18)" : "rgba(79, 178, 134, 0.14)";
      ctx.fillRect(56, y, 528, 118);
      ctx.fillStyle = i === 1 ? "#9b6b12" : "#1d6e4c";
      ctx.fillRect(56, y, 5, 118);
      ctx.font = '700 22px "JetBrains Mono", monospace';
      ctx.fillText(id!, 82, y + 46);
      ctx.fillStyle = "#1b1815";
      ctx.font = '600 23px "Source Serif 4", Georgia, serif';
      ctx.fillText(title!, 140, y + 46);
      ctx.fillStyle = "#625a4e";
      ctx.font = '400 16px "JetBrains Mono", monospace';
      ctx.fillText(note!, 140, y + 84);
    });
  } else {
    ctx.fillStyle = "#171411";
    ctx.font = '600 28px "Source Serif 4", Georgia, serif';
    ctx.fillText("Empirical Findings & Measurements", 56, 152);

    const blocks = [
      { y: 196, lines: [516, 502, 488, 396], hl: variant === "highlighted", hlColor: "rgba(200, 180, 140, 0.48)", tag: "[1]" },
      { y: 344, lines: [510, 496, 514, 420], hl: false, hlColor: "", tag: "" },
      { y: 492, lines: [520, 484, 504, 380], hl: variant === "highlighted", hlColor: "rgba(79, 178, 134, 0.28)", tag: "[2]" },
      { y: 640, lines: [512, 468, 330], hl: false, hlColor: "", tag: "" },
    ];
    blocks.forEach((b) => {
      if (b.hl) {
        ctx.fillStyle = b.hlColor;
        ctx.fillRect(48, b.y - 10, 540, 96);
        ctx.fillStyle = "#1b1815";
        ctx.font = '700 16px "JetBrains Mono", monospace';
        ctx.fillText(b.tag, 548, b.y + 18);
      }
      drawTextLines(ctx, 56, b.y, b.lines, 24, "rgba(25, 22, 18, 0.48)", 6);
    });
  }

  return finalize(canvas);
}

/** Structured knowledge / claim card texture. */
export function createKnowledgeCardTexture(
  tag: string,
  headline: string,
  footer: string,
  accent: string,
): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(560, 260);
  ctx.fillStyle = "#141418";
  ctx.fillRect(0, 0, 560, 260);
  ctx.strokeStyle = accent;
  ctx.lineWidth = 3;
  ctx.strokeRect(2, 2, 556, 256);

  ctx.fillStyle = accent;
  ctx.font = '600 17px "JetBrains Mono", monospace';
  ctx.fillText(tag, 32, 46);

  ctx.fillStyle = "#f0ece4";
  ctx.font = '500 26px "Source Serif 4", Georgia, serif';
  wrapText(ctx, headline, 32, 98, 496, 34, 3);

  ctx.fillStyle = "#979084";
  ctx.font = '400 16px "JetBrains Mono", monospace';
  ctx.fillText(footer, 32, 222);

  return finalize(canvas);
}

/** Editorial final report page texture for Scene 6. */
export function createReportPageTexture(
  pageNumber: string,
  heading: string,
  items: string[],
  highlightColor = "#c8b48c",
): THREE.CanvasTexture {
  const [canvas, ctx] = makeCanvas(680, 900);
  ctx.fillStyle = "#f4f0e8";
  ctx.fillRect(0, 0, 680, 900);

  ctx.fillStyle = highlightColor;
  ctx.fillRect(0, 0, 680, 10);

  ctx.strokeStyle = "rgba(25, 22, 18, 0.14)";
  ctx.lineWidth = 2;
  ctx.strokeRect(32, 34, 616, 832);

  ctx.fillStyle = "#6c6458";
  ctx.font = '600 15px "JetBrains Mono", monospace';
  ctx.fillText("FINAL RESEARCH REPORT  ·  PROOF-LOOM", 62, 86);
  ctx.fillText(pageNumber, 576, 86);

  ctx.fillStyle = "#191612";
  ctx.fillRect(62, 106, 556, 2);

  ctx.fillStyle = "#141210";
  ctx.font = '600 36px "Source Serif 4", Georgia, serif';
  ctx.fillText(heading, 62, 174);

  items.forEach((item, i) => {
    const y = 236 + i * 94;
    ctx.fillStyle = "rgba(25, 22, 18, 0.05)";
    ctx.fillRect(62, y, 556, 72);
    ctx.fillStyle = highlightColor;
    ctx.fillRect(62, y, 4, 72);
    ctx.fillStyle = "#221e19";
    ctx.font = '500 21px "Inter", sans-serif';
    ctx.fillText(item, 86, y + 34);
    drawTextLines(ctx, 86, y + 48, [340, 260], 11, "rgba(25, 22, 18, 0.28)", 4);
  });

  ctx.fillStyle = "#6f675b";
  ctx.font = '400 14px "JetBrains Mono", monospace';
  ctx.fillText("ALL CLAIMS VERIFIED · TRACEABLE CITATIONS FROZEN", 62, 826);

  return finalize(canvas);
}
