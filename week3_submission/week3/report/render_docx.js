// Renders week3/report/report_spec.json into a DOCX (A4) with docx-js.
// Usage: node week3/report/render_docx.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, AlignmentType, LevelFormat,
  HeadingLevel, BorderStyle, WidthType, ShadingType, PageNumber, PageOrientation, PageBreak, VerticalAlign,
} = require("docx");

const spec = JSON.parse(fs.readFileSync(path.join(__dirname, "report_spec.json"), "utf8"));
const OUT = path.join(__dirname, "YuvaIntern_Week3_Sephora_Cleaning_Pipeline_Report.docx");
const FONT = "Arial", MONO = "Consolas", TEAL = "1F6F8B", GREY = "5B6770";
const PORTRAIT_W = 9026, LANDSCAPE_W = 13958;
const STATUS_FILL = { PASS: "DFF0E3", WARNING: "FFF3CD", "NOT TESTED": "E9ECEF", FAIL: "F6D5D9" };

// ---- inline markup: **bold** ----------------------------------------------------------------------------------
function runs(text, o = {}) {
  const out = [];
  String(text).split(/(\*\*[^*]+\*\*)/g).forEach((part) => {
    if (!part) return;
    const bold = part.startsWith("**") && part.endsWith("**");
    out.push(new TextRun({ text: bold ? part.slice(2, -2) : part, bold: bold || o.bold, italics: o.italics, size: o.size || 20, font: o.font || FONT, color: o.color }));
  });
  return out;
}
const para = (text, o = {}) => new Paragraph({ children: runs(text, o), alignment: o.align, spacing: { before: o.before ?? 0, after: o.after ?? 120, line: o.line ?? 276 }, keepNext: o.keepNext, indent: o.indent, shading: o.shading });

// ---- table helpers --------------------------------------------------------------------------------------------
const thin = { style: BorderStyle.SINGLE, size: 4, color: "C9D1D6" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };
function scaleWidths(widths, total) {
  const s = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.floor((x * total) / s));
  w[w.length - 1] += total - w.reduce((a, b) => a + b, 0);
  return w;
}
function cell(text, width, o = {}) {
  const lines = String(text).split("\n");
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, borders, verticalAlign: o.valign || VerticalAlign.TOP,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: lines.map((l) => new Paragraph({ children: runs(l, { size: o.size, bold: o.bold, color: o.color, font: o.font }), spacing: { before: 0, after: lines.length > 1 ? 30 : 0, line: 240 } })),
  });
}
function table(b, total) {
  const w = scaleWidths(b.widths, total), size = Math.round(b.font * 2);
  const head = new TableRow({ tableHeader: true, cantSplit: true, children: b.header.map((h, i) => cell(h, w[i], { fill: TEAL, bold: true, color: "FFFFFF", size })) });
  const body = b.rows.map((r, ri) => new TableRow({
    children: r.map((c, i) => {
      const st = b.status_col === i ? STATUS_FILL[c] : undefined;
      return cell(c, w[i], { size, fill: st || (ri % 2 ? "F5F8FA" : undefined), bold: b.status_col === i });
    }),
  }));
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: w, rows: [head, ...body] });
}
function card(b, total) {
  const w = [1650, total - 1650];
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: w,
    rows: b.rows.map(([k, v]) => new TableRow({
      cantSplit: false,
      children: [cell(k, w[0], { fill: "DCEAF0", bold: true, size: 17 }), cell(v, w[1], { size: k === "PYTHON" ? 15 : 18, font: k === "PYTHON" ? MONO : FONT, fill: k === "PYTHON" ? "F4F6F8" : undefined })],
    })),
  });
}

// ---- block renderer ------------------------------------------------------------------------------------------------
function render(b, total) {
  switch (b.t) {
    case "h1": return [new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: b.text })] })];
    case "h2": return [new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.text })] })];
    case "p": return [para(b.text)];
    case "bullets": return b.items.map((t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(t), spacing: { after: 80, line: 276 } }));
    case "code": return b.text.split("\n").map((l) => new Paragraph({ children: [new TextRun({ text: l || " ", font: MONO, size: 16 })], shading: { fill: "F4F6F8", type: ShadingType.CLEAR, color: "auto" }, spacing: { after: 0 } }));
    case "callout": return [new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: [total], rows: [new TableRow({ children: [new TableCell({
      width: { size: total, type: WidthType.DXA }, shading: { fill: "FFF8E1", type: ShadingType.CLEAR, color: "auto" }, margins: { top: 90, bottom: 90, left: 140, right: 140 },
      borders: { top: thin, bottom: thin, right: thin, left: { style: BorderStyle.SINGLE, size: 24, color: "EDAE49" } }, children: [para(b.text, { size: 19, after: 0 })] })] })] }), para("", { after: 80 })];
    case "pagebreak": return [new Paragraph({ children: [new PageBreak()] })];
    case "caption": return [para(b.text, { bold: true, size: 18, color: TEAL, before: 120, after: 60, keepNext: true })];
    case "table": return [table(b, total), para("", { after: 100 })];
    case "card": return [card(b, total), para("", { after: 140 })];
    case "image": {
      const data = fs.readFileSync(b.path);
      const maxW = Math.round((total / 1440) * 96) - 4;
      const w = Math.min(b.width, maxW), h = Math.round((b.height * w) / b.width);
      return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 40 }, children: [new ImageRun({ type: "png", data, transformation: { width: w, height: h }, altText: { title: b.caption, description: b.caption, name: path.basename(b.path) } })] }),
        para(b.caption, { italics: true, size: 17, color: GREY, align: AlignmentType.CENTER, after: 160 })];
    }
    case "ref": return [new Paragraph({ children: runs(b.text, { size: 18 }), indent: { left: 360, hanging: 360 }, spacing: { after: 70, line: 252 } })];
    case "contents": return [para("Contents", { bold: true, size: 26, color: TEAL, before: 0, after: 120 }), ...b.items.map((t) => para(t, { size: 19, after: 30 })), new Paragraph({ children: [new PageBreak()] })];
    default: throw new Error("unknown block " + b.t);
  }
}

// ---- document -----------------------------------------------------------------------------------------------------
const C = spec.cover;
const cover = [
  new Paragraph({ spacing: { before: 2400, after: 0 }, children: [] }),
  new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 18, color: TEAL, space: 8 } }, spacing: { after: 240 }, children: [new TextRun({ text: "YUVAINTERN  |  DATA SCIENCE WITH PYTHON", font: FONT, size: 20, color: GREY, bold: true })] }),
  new Paragraph({ spacing: { before: 600, after: 160 }, children: [new TextRun({ text: C.title, font: FONT, size: 56, bold: true, color: TEAL })] }),
  new Paragraph({ spacing: { after: 800 }, children: [new TextRun({ text: C.subtitle, font: FONT, size: 30, color: "33414D" })] }),
  ...C.lines.map((l) => new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: l || " ", font: FONT, size: l && l.startsWith("Mohammed") ? 28 : 22, bold: !!(l && l.startsWith("Mohammed")), color: "33414D" })] })),
];
const pageSize = (o) => ({ size: { width: 11906, height: 16838, orientation: o }, margin: { top: 1300, right: 1440, bottom: 1200, left: 1440 } });
const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "C9D1D6", space: 4 } }, children: [new TextRun({ text: "Sephora Customer Review Analysis  -  Week 3: Cleaning and Preprocessing Pipeline", font: FONT, size: 16, color: GREY })] })] });
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Page ", font: FONT, size: 16, color: GREY }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: GREY }), new TextRun({ text: " of ", font: FONT, size: 16, color: GREY }), new TextRun({ children: [PageNumber.TOTAL_PAGES], font: FONT, size: 16, color: GREY })] })] });

const sections = [{ properties: { page: pageSize(PageOrientation.PORTRAIT) }, children: cover }];
spec.sections.forEach((s) => {
  const landscape = s.orientation === "landscape";
  const total = landscape ? LANDSCAPE_W : PORTRAIT_W;
  sections.push({ properties: { page: pageSize(landscape ? PageOrientation.LANDSCAPE : PageOrientation.PORTRAIT) }, headers: { default: header }, footers: { default: footer }, children: s.blocks.flatMap((b) => render(b, total)) });
});

const doc = new Document({
  creator: "Mohammed Anas", title: "Week 3 - Data Cleaning and Preprocessing Pipeline (Sephora)", description: "YuvaIntern Week 3 report",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: TEAL }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "33414D" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections,
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("written", OUT, (buf.length / 1024).toFixed(0) + " KB"); });
