import { chapterTitle, citationOrder, isQuestionHeading, reportStats } from "@/lib/report";
import type { Citation, RevisionDetail, Sentence } from "@/types/api";

function esc(value: string | number | null | undefined): string {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function csvCell(value: string | number | null | undefined): string {
  const s = value === null || value === undefined ? "" : String(value);
  return `"${s.replace(/"/g, '""')}"`;
}

function csvRow(cells: Array<string | number | null | undefined>): string {
  return cells.map(csvCell).join(",");
}

export function downloadFile(filename: string, content: string, mimeType: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: mimeType }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function exportMarkdown(version: number, markdown: string): void {
  downloadFile(`report-v${version}.md`, markdown, "text/markdown;charset=utf-8");
}

export function buildExcelCsv(revision: RevisionDetail, citations: Citation[], topic: string): string {
  const order = citationOrder(revision);
  const lines: string[] = [];

  lines.push(csvRow(["Report Metadata", "Value"]));
  lines.push(csvRow(["Title", revision.title]));
  lines.push(csvRow(["Topic", topic]));
  lines.push(csvRow(["Revision", revision.version]));
  lines.push(csvRow(["Created", revision.created_at]));
  lines.push(csvRow(["Critic Score", revision.critic_score !== null ? `${revision.critic_score}/100` : "Not reviewed"]));
  lines.push("");

  lines.push(csvRow(["Section", "Paragraph", "Text", "Citations"]));
  revision.summary.forEach((para, pIdx) => {
    const text = para.map((s) => s.text).join(" ");
    const refs = [...new Set(para.flatMap((s) => s.refs))].join("; ");
    lines.push(csvRow(["Executive summary", pIdx + 1, text, refs]));
  });
  revision.sections.forEach((sec) => {
    sec.paragraphs.forEach((para, pIdx) => {
      const text = para.map((s) => s.text).join(" ");
      const refs = [...new Set(para.flatMap((s) => s.refs))].join("; ");
      lines.push(csvRow([sec.heading, pIdx + 1, text, refs]));
    });
  });
  revision.limitations.forEach((item, idx) => {
    lines.push(csvRow(["Limitations", idx + 1, item, ""]));
  });
  revision.open_questions.forEach((item, idx) => {
    lines.push(csvRow(["Open questions", idx + 1, item, ""]));
  });
  lines.push("");

  lines.push(csvRow(["Ref", "Number", "Title", "Domain", "URL", "Retrieved", "Passage"]));
  citations.forEach((c) => {
    lines.push(csvRow([
      c.ref,
      order.get(c.ref) ?? "",
      c.title ?? "",
      c.domain,
      c.url,
      c.retrieved_at ?? "",
      c.passage,
    ]));
  });
  lines.push("");

  lines.push(csvRow(["Claim ID", "Section", "Verification Status", "Confidence", "Text"]));
  revision.claims.forEach((cl) => {
    lines.push(csvRow([cl.id, cl.section, cl.verification_status, cl.confidence, cl.text]));
  });

  return `\uFEFF${lines.join("\r\n")}`;
}

export function exportExcel(revision: RevisionDetail, citations: Citation[], topic: string): void {
  const csv = buildExcelCsv(revision, citations, topic);
  downloadFile(`report-v${revision.version}.csv`, csv, "text/csv;charset=utf-8");
}

function renderParagraphsHtml(
  paragraphs: Sentence[][],
  order: Map<string, number>,
  byRef: Map<string, Citation>,
): string {
  return paragraphs
    .map((p) => {
      const inner = p
        .map((s) => {
          const cites = s.refs
            .map((r) => {
              const num = order.get(r);
              if (!num || !byRef.has(r)) return `<sup class="cite unresolved">[?${esc(r)}]</sup>`;
              return `<a href="#ref-${num}" class="cite">[${num}]</a>`;
            })
            .join("");
          return `${esc(s.text)}${cites ? ` ${cites}` : ""}`;
        })
        .join(" ");
      return `<p>${inner}</p>`;
    })
    .join("\n");
}

function buildVerificationChartSvg(revision: RevisionDetail, citations: Citation[]): string {
  const stats = reportStats(revision, citations);
  const total = Math.max(1, stats.totalClaims);
  const bars = [
    { label: "Supported", count: stats.supported, color: "#1e6e4d" },
    { label: "Partial", count: stats.partial, color: "#b58428" },
    { label: "Conflicting", count: stats.conflicting, color: "#c2504a" },
    { label: "Unsupported", count: stats.unsupported, color: "#8d2d29" },
    { label: "Unverified", count: stats.unverified, color: "#73706a" },
  ];
  const rows = bars
    .map((b, i) => {
      const y = 18 + i * 32;
      const w = Math.round((b.count / total) * 320);
      return `<text x="0" y="${y + 13}" font-size="11" fill="#3a3630" font-family="Inter, sans-serif">${esc(b.label)}</text>
<rect x="96" y="${y}" width="320" height="16" rx="2" fill="#ece8e0" />
<rect x="96" y="${y}" width="${w}" height="16" rx="2" fill="${b.color}" />
<text x="428" y="${y + 13}" font-size="11" fill="#3a3630" font-family="JetBrains Mono, monospace">${b.count} (${Math.round((b.count / total) * 100)}%)</text>`;
    })
    .join("\n");
  return `<svg viewBox="0 0 510 185" width="100%" style="max-width:560px;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Claim verification distribution">${rows}</svg>`;
}

function buildEvidenceLineageSvg(revision: RevisionDetail, citations: Citation[]): string {
  const stats = reportStats(revision, citations);
  const boxes = [
    { label: "Sources Frozen", val: String(stats.uniqueSources), sub: `${stats.uniqueDomains} domains` },
    { label: "Passages Verified", val: String(stats.hashVerified), sub: "SHA-256 intact" },
    { label: "Claims Extracted", val: String(stats.totalClaims), sub: `${stats.supported} supported` },
    { label: "Chapters Published", val: `${stats.answeredSections}/${stats.totalSections}`, sub: `${stats.bodySentences} sentences` },
  ];
  const nodes = boxes
    .map((b, i) => {
      const x = 10 + i * 155;
      const arrow =
        i < 3
          ? `<line x1="${x + 132}" y1="42" x2="${x + 152}" y2="42" stroke="#8a7550" stroke-width="1.5" />
<polygon points="${x + 152},42 ${x + 146},38 ${x + 146},46" fill="#8a7550" />`
          : "";
      return `<rect x="${x}" y="12" width="132" height="60" rx="4" fill="#f7f4ee" stroke="#c8b48c" stroke-width="1.2" />
<text x="${x + 66}" y="31" text-anchor="middle" font-size="9" fill="#6f675b" font-family="JetBrains Mono, monospace">${esc(b.label.toUpperCase())}</text>
<text x="${x + 66}" y="52" text-anchor="middle" font-size="18" font-weight="600" fill="#181512" font-family="Georgia, serif">${esc(b.val)}</text>
<text x="${x + 66}" y="65" text-anchor="middle" font-size="9" fill="#6f675b" font-family="Inter, sans-serif">${esc(b.sub)}</text>${arrow}`;
    })
    .join("\n");
  return `<svg viewBox="0 0 620 84" width="100%" style="max-width:620px;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Evidence provenance architecture">${nodes}</svg>`;
}

/** Build a standalone, print-ready A4/Letter editorial publication HTML document. */
export function buildPrintableReportHtml(
  revision: RevisionDetail,
  citations: Citation[],
  topic: string,
): string {
  const order = citationOrder(revision);
  const byRef = new Map(citations.map((c) => [c.ref, c]));
  const stats = reportStats(revision, citations);
  const byEvidence = new Map(citations.map((c) => [c.evidence_id, c]));
  const pubDate = new Date(revision.created_at).toLocaleDateString("en-US", {
    year: "numeric",
    month: "long",
    day: "numeric",
  });

  const chaptersHtml = revision.sections
    .map((sec, i) => {
      const num = i + 1;
      const heading = chapterTitle(sec.heading, num);
      const qNote = isQuestionHeading(sec.heading)
        ? `<p class="objective-note">Research objective: ${esc(sec.heading)}</p>`
        : "";
      const body =
        sec.paragraphs.length === 0
          ? `<p class="muted-italic">The evidence retrieved did not answer this objective; it is recorded under Open Questions.</p>`
          : renderParagraphsHtml(sec.paragraphs, order, byRef);
      return `<section class="chapter">
  <h3><span class="sec-num">${num}.</span> ${esc(heading)}</h3>
  ${qNote}
  ${body}
</section>`;
    })
    .join("\n");

  const tocEntries = [
    revision.summary.length ? `<li><span>I.</span> Executive Summary</li>` : "",
    `<li><span>II.</span> Research Methodology &amp; Evidence Integrity</li>`,
    ...revision.sections.map((sec, i) => `<li><span>${i + 1}.</span> ${esc(chapterTitle(sec.heading, i + 1))}</li>`),
    revision.claims.length ? `<li><span>IV.</span> Figures &amp; Evidence Architecture</li>` : "",
    revision.claims.length ? `<li><span>V.</span> Comparative Evidence Matrix</li>` : "",
    revision.limitations.length || revision.open_questions.length
      ? `<li><span>VI.</span> Limitations &amp; Open Questions</li>`
      : "",
    `<li><span>VII.</span> Conclusion</li>`,
    citations.length ? `<li><span>VIII.</span> References &amp; Bibliography</li>` : "",
  ]
    .filter(Boolean)
    .join("\n");

  const matrixRows = revision.claims
    .map((cl) => {
      const domains = [
        ...new Set(
          cl.evidence_ids
            .map((eid) => byEvidence.get(eid)?.domain)
            .filter((d): d is string => Boolean(d)),
        ),
      ].join(", ");
      const statusLabel = cl.verification_status.replace(/_/g, " ");
      const conf = cl.confidence !== null ? `${Math.round(cl.confidence * 100)}%` : "—";
      return `<tr>
  <td>${esc(cl.text)}</td>
  <td class="mono">${esc(cl.section ?? "—")}</td>
  <td class="status-${esc(cl.verification_status)}">${esc(statusLabel)}</td>
  <td class="mono">${esc(conf)}</td>
  <td class="mono">${esc(domains || "—")}</td>
</tr>`;
    })
    .join("\n");

  const refRows = [...order.entries()]
    .map(([ref, num]) => {
      const c = byRef.get(ref);
      if (!c) return "";
      const dateStr = c.retrieved_at ? c.retrieved_at.slice(0, 10) : "";
      return `<li id="ref-${num}">
  <span class="ref-title">${esc(c.title || c.domain)}</span>. ${esc(c.domain)}.
  <a href="${esc(c.url)}">${esc(c.url)}</a>${dateStr ? `. Accessed ${esc(dateStr)}` : ""}.
  <span class="ref-meta">Integrity: ${esc(c.integrity)} · Provenance: ${esc(c.provenance)}</span>
</li>`;
    })
    .join("\n");

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>${esc(revision.title)} — Proof-Loom Studio</title>
<style>
  @page { size: A4; margin: 22mm 18mm 20mm 18mm; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Georgia, "Source Serif 4", serif; color: #191612; background: #fff; font-size: 10.5pt; line-height: 1.65; }
  h1, h2, h3 { color: #141210; page-break-after: avoid; break-after: avoid; }
  .cover { min-height: 235mm; display: flex; flex-direction: column; justify-content: space-between; page-break-after: always; break-after: page; padding: 12mm 0; border-bottom: 2px solid #c8b48c; }
  .brand { font-family: "JetBrains Mono", Consolas, monospace; font-size: 9pt; letter-spacing: 0.22em; text-transform: uppercase; color: #7a6440; }
  .cover-title { font-size: 28pt; font-weight: 600; line-height: 1.15; margin: 12mm 0 4mm; color: #12100d; }
  .cover-scope { font-family: Inter, "Segoe UI", sans-serif; font-size: 12pt; color: #544d43; max-width: 145mm; }
  .brass-rule { width: 48mm; height: 2.5px; background: #c8b48c; margin: 8mm 0; }
  .cover-meta { font-family: "JetBrains Mono", Consolas, monospace; font-size: 8.5pt; color: #4d473e; display: grid; grid-template-columns: repeat(3, 1fr); gap: 6mm; border-top: 1px solid #d9d3c7; padding-top: 6mm; }
  .cover-meta strong { display: block; color: #141210; font-size: 9.5pt; margin-top: 2px; }
  .toc-page { page-break-after: always; break-after: page; }
  .section-label { font-family: "JetBrains Mono", Consolas, monospace; font-size: 8pt; letter-spacing: 0.18em; text-transform: uppercase; color: #7a6440; margin: 0 0 3px; }
  h2 { font-size: 15pt; border-bottom: 1px solid #d9d3c7; padding-bottom: 4px; margin: 10mm 0 4mm; }
  h3 { font-size: 12.5pt; margin: 7mm 0 2.5mm; }
  .sec-num { color: #7a6440; font-family: "JetBrains Mono", Consolas, monospace; font-size: 10.5pt; margin-right: 4px; }
  .objective-note { font-family: Inter, "Segoe UI", sans-serif; font-size: 8.5pt; color: #6c6458; font-style: italic; margin: 0 0 3mm; }
  .toc { list-style: none; padding: 0; margin: 6mm 0; font-family: Inter, "Segoe UI", sans-serif; font-size: 10.5pt; }
  .toc li { padding: 4px 0; border-bottom: 1px dotted #dfd9cd; }
  .toc span { font-family: "JetBrains Mono", Consolas, monospace; color: #7a6440; display: inline-block; width: 10mm; font-size: 9pt; }
  p { margin: 0 0 3.5mm; }
  .muted-italic { font-style: italic; color: #6c6458; }
  .cite { font-family: "JetBrains Mono", Consolas, monospace; font-size: 7.5pt; color: #7a6440; text-decoration: none; vertical-align: super; margin-left: 1px; }
  .cite.unresolved { color: #b54540; }
  .chapter { margin-bottom: 6mm; }
  figure { margin: 6mm 0; padding: 4.5mm; border: 1px solid #dfd9cd; background: #fcfbf8; page-break-inside: avoid; break-inside: avoid; }
  figcaption { font-family: Inter, "Segoe UI", sans-serif; font-size: 8.5pt; color: #544d43; margin-top: 3mm; }
  table { width: 100%; border-collapse: collapse; font-family: Inter, "Segoe UI", sans-serif; font-size: 8.2pt; margin: 4mm 0; }
  thead { display: table-header-group; }
  tr { page-break-inside: avoid; break-inside: avoid; }
  th { text-align: left; border-bottom: 1.5px solid #191612; padding: 5px 6px; font-family: "JetBrains Mono", Consolas, monospace; font-size: 7.2pt; text-transform: uppercase; letter-spacing: 0.08em; color: #4d473e; }
  td { border-bottom: 1px solid #e4dfd4; padding: 5px 6px; vertical-align: top; }
  .mono { font-family: "JetBrains Mono", Consolas, monospace; font-size: 7.5pt; }
  .status-supported { color: #1e6e4d; font-weight: 600; text-transform: capitalize; }
  .status-partially_supported { color: #9a6c16; font-weight: 600; text-transform: capitalize; }
  .status-conflicting, .status-unsupported { color: #a83c37; font-weight: 600; text-transform: capitalize; }
  ul.clean { padding-left: 5mm; margin: 2mm 0 4mm; }
  ul.clean li { margin-bottom: 2mm; }
  ol.refs { padding-left: 6mm; font-family: Inter, "Segoe UI", sans-serif; font-size: 8.5pt; line-height: 1.55; }
  ol.refs li { margin-bottom: 3mm; word-break: break-word; }
  .ref-title { font-weight: 600; color: #141210; }
  .ref-meta { display: block; font-family: "JetBrains Mono", Consolas, monospace; font-size: 7.2pt; color: #6c6458; }
  a { color: #5f4f32; }
  .method-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 3mm; margin: 4mm 0; font-family: Inter, "Segoe UI", sans-serif; }
  .method-card { border: 1px solid #dfd9cd; padding: 3mm; background: #faf8f3; }
  .method-card span { display: block; font-family: "JetBrains Mono", Consolas, monospace; font-size: 7pt; text-transform: uppercase; color: #6c6458; }
  .method-card strong { display: block; font-family: Georgia, serif; font-size: 14pt; color: #141210; margin-top: 2px; }
</style>
</head>
<body>
  <section class="cover">
    <div>
      <p class="brand">Proof-Loom Studio · Evidence-Grounded Research Publication</p>
      <div class="brass-rule"></div>
      <h1 class="cover-title">${esc(revision.title)}</h1>
      <p class="cover-scope">${esc(topic)}</p>
    </div>
    <div class="cover-meta">
      <div>Publication Date<strong>${esc(pubDate)}</strong></div>
      <div>Revision<strong>Revision ${revision.version}</strong></div>
      <div>Critic Score<strong>${revision.critic_score !== null ? `${revision.critic_score}/100` : "Not reviewed"}</strong></div>
      <div>Sources Cited<strong>${stats.uniqueSources} (${stats.uniqueDomains} domains)</strong></div>
      <div>Claims Verified<strong>${stats.supported}/${stats.totalClaims} supported</strong></div>
      <div>Chapters Answered<strong>${stats.answeredSections}/${stats.totalSections}</strong></div>
    </div>
  </section>

  <section class="toc-page">
    <p class="section-label">Contents</p>
    <h2>Table of Contents</h2>
    <ol class="toc">${tocEntries}</ol>
  </section>

  ${revision.summary.length ? `<section><p class="section-label">Section I</p><h2>Executive Summary</h2>${renderParagraphsHtml(revision.summary, order, byRef)}</section>` : ""}

  <section>
    <p class="section-label">Section II</p>
    <h2>Research Methodology &amp; Evidence Integrity</h2>
    <p>This publication was assembled through Proof-Loom Studio&rsquo;s multi-agent research pipeline: approved planning objectives guided source discovery, fetched web pages were cleaned and segmented into passages with SHA-256 integrity hashes, claims were drafted strictly against cited passages, and a Critic evaluation reviewed each claim against its source snapshot.</p>
    <div class="method-grid">
      <div class="method-card"><span>Frozen Sources</span><strong>${stats.uniqueSources}</strong></div>
      <div class="method-card"><span>Passages Intact</span><strong>${stats.hashVerified}</strong></div>
      <div class="method-card"><span>Extracted Claims</span><strong>${stats.totalClaims}</strong></div>
      <div class="method-card"><span>Body Sentences</span><strong>${stats.bodySentences}</strong></div>
    </div>
  </section>

  <section>
    <p class="section-label">Section III</p>
    <h2>Main Research Chapters</h2>
    ${chaptersHtml}
  </section>

  ${revision.claims.length ? `<section>
    <p class="section-label">Section IV</p>
    <h2>Figures &amp; Evidence Architecture</h2>
    <figure>
      ${buildEvidenceLineageSvg(revision, citations)}
      <figcaption><strong>Figure 1.</strong> Evidence lineage pipeline summarizing frozen sources, hash-verified passages, extracted claims, and published chapters for Revision ${revision.version}.</figcaption>
    </figure>
    <figure>
      ${buildVerificationChartSvg(revision, citations)}
      <figcaption><strong>Figure 2.</strong> Claim verification status distribution generated from the Critic review of ${stats.totalClaims} extracted claims.</figcaption>
    </figure>
  </section>
  <section>
    <p class="section-label">Section V</p>
    <h2>Comparative Evidence Matrix</h2>
    <table>
      <thead><tr><th>Claim</th><th>Section</th><th>Status</th><th>Confidence</th><th>Source Domains</th></tr></thead>
      <tbody>${matrixRows}</tbody>
    </table>
  </section>` : ""}

  ${(revision.limitations.length || revision.open_questions.length) ? `<section>
    <p class="section-label">Section VI</p>
    <h2>Limitations &amp; Open Questions</h2>
    ${revision.limitations.length ? `<h3>Limitations</h3><ul class="clean">${revision.limitations.map((l) => `<li>${esc(l)}</li>`).join("")}</ul>` : ""}
    ${revision.open_questions.length ? `<h3>Open Questions</h3><ul class="clean">${revision.open_questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}
  </section>` : ""}

  <section>
    <p class="section-label">Section VII</p>
    <h2>Conclusion</h2>
    <p>Across ${stats.answeredSections} of ${stats.totalSections} planned research objectives, this report synthesized ${stats.bodySentences} cited statements grounded in ${stats.uniqueSources} frozen source${stats.uniqueSources === 1 ? "" : "s"} across ${stats.uniqueDomains} domain${stats.uniqueDomains === 1 ? "" : "s"}. Of ${stats.totalClaims} extracted claims, ${stats.supported} were verified as supported${stats.conflicting ? ` and ${stats.conflicting} flagged conflicting evidence` : ""}${revision.open_questions.length ? `, while ${revision.open_questions.length} open question${revision.open_questions.length === 1 ? " remains" : "s remain"} for further investigation` : ""}.</p>
  </section>

  ${citations.length ? `<section>
    <p class="section-label">Section VIII</p>
    <h2>References &amp; Bibliography</h2>
    <ol class="refs">${refRows}</ol>
  </section>` : ""}
</body>
</html>`;
}

/** Print a clean publication-grade PDF via an isolated iframe (falls back to window.print()). */
export function printReport(
  revision?: RevisionDetail,
  citations?: Citation[],
  topic?: string,
): void {
  if (!revision || !citations) {
    window.print();
    return;
  }
  const html = buildPrintableReportHtml(revision, citations, topic ?? revision.title);
  const iframe = document.createElement("iframe");
  iframe.style.position = "fixed";
  iframe.style.right = "0";
  iframe.style.bottom = "0";
  iframe.style.width = "0";
  iframe.style.height = "0";
  iframe.style.border = "0";
  iframe.setAttribute("aria-hidden", "true");
  document.body.appendChild(iframe);

  const doc = iframe.contentDocument ?? iframe.contentWindow?.document;
  if (!doc || !iframe.contentWindow) {
    iframe.remove();
    window.print();
    return;
  }
  doc.open();
  doc.write(html);
  doc.close();
  iframe.contentWindow.focus();
  setTimeout(() => {
    iframe.contentWindow?.print();
    setTimeout(() => iframe.remove(), 1000);
  }, 150);
}
