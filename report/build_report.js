// Builds report/Hallucination_Detector_Report.docx from results/metrics/*.json and results/figures/*.png.
// Usage (needs Node.js and the docx package): npm install docx@9.5.1 && node report/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat,
  PageBreak, Footer, PageNumber, TableOfContents, VerticalAlign,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const M = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, "results/metrics", f), "utf8"));
const summary = M("summary.json");
const detection = M("detection.json");
const calibration = M("calibration.json");
const calibrators = M("calibrators.json");

const FONT = "Arial";
const W = 9360; // content width (US Letter, 1" margins), DXA
const DATASETS = ["ragtruth_qa", "medhallu", "ragbench_covidqa", "ragbench_pubmedqa"];
const DS_NAME = {
  ragtruth_qa: "RAGTruth QA", medhallu: "MedHallu",
  ragbench_covidqa: "RAGBench CovidQA", ragbench_pubmedqa: "RAGBench PubMedQA",
};
const DS_DOMAIN = { ragtruth_qa: "general", medhallu: "medical", ragbench_covidqa: "medical", ragbench_pubmedqa: "medical" };
const DETECTORS = ["hhem", "lettucedetect", "lettucedetect-v1", "minicheck", "lynx"];
const DET_NAME = {
  hhem: "HHEM-2.1-Open", lettucedetect: "LettuceDetect-v2", "lettucedetect-v1": "LettuceDetect-v1",
  minicheck: "MiniCheck-7B", lynx: "Lynx-8B",
};
const METHODS = ["raw", "platt", "temperature", "isotonic"];

const f3 = (v) => (v === null || v === undefined ? "n/a" : v.toFixed(3));
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const sum = (d, ds) => summary.find((r) => r.detector === d && r.dataset === ds);
const det = (d, ds, subset = "all") =>
  detection.find((r) => r.detector === d && r.dataset === ds && r.subset === subset);
const cal = (d, ds, method, subset = "all") =>
  calibration.find((r) => r.detector === d && r.dataset === ds && r.method === method && r.subset === subset);

// ---------- text helpers ----------
function runs(text, base = {}) {
  base = { font: FONT, ...base };
  // **bold** and _italic_ markup inside a string.
  const out = [];
  const re = /(\*\*[^*]+\*\*|_[^_]+_)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ font: FONT, text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ font: FONT, text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ font: FONT, text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ font: FONT, text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 140, line: 276 }, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const bullet = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, children: runs(t), spacing: { after: 80, line: 276 } });
const numbered = (t, ref = "numbers") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 80, line: 276 } });
const caption = (t) => new Paragraph({ children: runs(t, { size: 18, color: "404040" }), spacing: { before: 80, after: 240 }, keepLines: true });
const tableTitle = (t) => new Paragraph({ children: runs(t, { size: 18, color: "404040" }), spacing: { before: 200, after: 80 }, keepNext: true });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

// ---------- table helpers ----------
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };
const HEAD_FILL = "DCE6F2";
const GROUP_FILL = "F2F2F2";

function cell(content, width, { fill, bold = false, align = AlignmentType.LEFT, span = 1, size = 18 } = {}) {
  const paragraphs = (Array.isArray(content) ? content : [content]).map((c) =>
    c instanceof Paragraph ? c : new Paragraph({ alignment: align, children: runs(String(c), { bold, size }) })
  );
  return new TableCell({
    children: paragraphs, width: { size: width, type: WidthType.DXA }, columnSpan: span, borders,
    verticalAlign: VerticalAlign.CENTER,
    shading: fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
  });
}
// A value with its 95% CI on a second, smaller line.
function ciCell(v, lo, hi, width, { bold = false } = {}) {
  const parts = [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ font: FONT, text: f3(v), bold, size: 18 })] })];
  if (v !== null && lo !== null && lo !== undefined) {
    parts.push(new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ font: FONT, text: `[${f3(lo)}, ${f3(hi)}]`, size: 15, color: "595959" })] }));
  }
  return cell(parts, width);
}
function table(widths, header, rows) {
  const head = new TableRow({
    tableHeader: true, cantSplit: true,
    children: header.map((h, i) => cell(h, widths[i], { fill: HEAD_FILL, bold: true, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })),
  });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths, rows: [head, ...rows] });
}
const row = (cells) => new TableRow({ cantSplit: true, children: cells });
const groupRow = (text, widths) => row([cell(text, W, { fill: GROUP_FILL, bold: true, span: widths.length })]);
const C = AlignmentType.CENTER;

// ---------- figures ----------
function image(rel, widthPx) {
  const file = path.join(ROOT, rel);
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round((h / w) * widthPx) },
    altText: { title: path.basename(rel), description: rel, name: path.basename(rel) } });
}
const figure = (rel, widthPx) => new Paragraph({ alignment: AlignmentType.CENTER, children: [image(rel, widthPx)], keepNext: true, spacing: { before: 120 } });
function figurePair(left, right) {
  const half = W / 2;
  const c = (rel) => new TableCell({ borders: noBorders, width: { size: half, type: WidthType.DXA },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [image(rel, 300)] })] });
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [half, half], borders: noBorders,
    rows: [new TableRow({ cantSplit: true, children: [c(left), c(right)] })] });
}

// ---------- data-driven tables ----------
function datasetTable() {
  const splits = Object.fromEntries(DATASETS.map((d) => [d, JSON.parse(fs.readFileSync(path.join(ROOT, "data/splits", `${d}.json`), "utf8"))]));
  const info = {
    ragtruth_qa: ["MS MARCO questions; answers from six LLMs", "Human span annotation"],
    medhallu: ["PubMedQA (pqa_labeled); true and generated answer per question", "By construction (balanced)"],
    ragbench_covidqa: ["COVID-19 research-paper QA", "LLM annotator (GPT-4 class)"],
    ragbench_pubmedqa: ["Biomedical abstract QA", "LLM annotator (GPT-4 class)"],
  };
  const widths = [1700, 950, 2310, 1600, 1400, 1400];
  const rows = DATASETS.map((d) => {
    const p = splits[d].partitions;
    const part = (x) => `${x.n_examples} (${x.n_hallucinated})`;
    return row([cell(`**${DS_NAME[d]}**`, widths[0]), cell(DS_DOMAIN[d], widths[1], { align: C }), cell(info[d][0], widths[2]),
      cell(info[d][1], widths[3]), cell(part(p.calibration), widths[4], { align: C }),
      cell(`${part(p.evaluation)}; ${pct(p.evaluation.hallucination_rate)}`, widths[5], { align: C })]);
  });
  return table(widths, ["Dataset", "Domain", "Source", "Labels", "Calibration n (halluc.)", "Evaluation n (halluc.); rate"], rows);
}

function detectorTable() {
  const widths = [1700, 1900, 1500, 2560, 1700];
  const data = [
    ["HHEM-2.1-Open", "vectara/hallucination_evaluation_model; T5-based cross-encoder", "passage, answer", "1 - P(consistent)", "None reported"],
    ["LettuceDetect-v2", "KRLabsOrg/lettucedect-v2-qwen-2b; generative (Qwen 2B)", "question, passage, answer", "1 - P(model replies with an empty span list), by teacher forcing", "RAGTruth train"],
    ["LettuceDetect-v1 (supplementary)", "KRLabsOrg/lettucedect-large-modernbert-en-v1; token classifier", "question, passage, answer", "Max token hallucination probability", "RAGTruth train"],
    ["Bespoke-MiniCheck-7B", "bespokelabs/Bespoke-MiniCheck-7B; InternLM2.5-7B fine-tune", "passage, answer", "1 - min over answer sentences of max over chunks of P(\"Yes\")", "None of ours (ANLI + synthetic)"],
    ["Lynx-8B v1.1", "PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1; Llama-3.1-8B fine-tune", "question, passage, answer", "P(FAIL) / (P(FAIL) + P(PASS)) at its verdict token", "CovidQA, PubMedQA, RAGTruth"],
  ];
  return table(widths, ["Detector", "Model", "Inputs", "Score = P(hallucinated)", "Training overlap"],
    data.map((r) => row(r.map((v, i) => cell(i === 0 ? `**${v}**` : v, widths[i])))));
}

function detectionTable() {
  const widths = [2360, 2000, 2000, 3000];
  const rows = [];
  for (const ds of DATASETS) {
    const any = sum("hhem", ds);
    rows.push(groupRow(`${DS_NAME[ds]} (${DS_DOMAIN[ds]}; n = ${any.n_examples}, ${pct(any.hallucination_rate)} hallucinated)`, widths));
    const best = Math.max(...DETECTORS.map((d) => sum(d, ds).auroc));
    for (const d of DETECTORS) {
      const r = sum(d, ds);
      rows.push(row([cell(DET_NAME[d], widths[0]),
        ciCell(r.auroc, r.auroc_ci_low, r.auroc_ci_high, widths[1], { bold: r.auroc === best }),
        ciCell(r["f1@0.5"], r["f1@0.5_ci_low"], r["f1@0.5_ci_high"], widths[2]),
        cell(`${f3(r["f1@tuned"])} (t = ${f3(r.tuned_threshold)})`, widths[3], { align: C })]));
    }
    const p = any.hallucination_rate;
    rows.push(row([cell("_Flag every answer_", widths[0]), cell("0.500", widths[1], { align: C }),
      cell(f3((2 * p) / (1 + p)), widths[2], { align: C }), cell(`${f3((2 * p) / (1 + p))} (any t)`, widths[3], { align: C })]));
  }
  return table(widths, ["Detector", "AUROC [95% CI]", "F1 at 0.5 [95% CI]", "F1 at tuned threshold (t)"], rows);
}

function difficultyTable(metric) {
  const widths = [2360, 1750, 1750, 1750, 1750];
  const levels = ["easy", "medium", "hard"];
  const rows = DETECTORS.map((d) => {
    const vals = levels.map((l) => (metric === "auroc"
      ? det(d, "medhallu", `difficulty=${l}`).auroc
      : null));
    if (metric === "auroc") {
      return row([cell(DET_NAME[d], widths[0]), ...vals.map((v) => cell(f3(v), widths[1], { align: C })),
        cell(`${(vals[2] - vals[0] >= 0 ? "+" : "")}${(vals[2] - vals[0]).toFixed(3)}`, widths[4], { align: C })]);
    }
    const raw = levels.map((l) => cal(d, "medhallu", "raw", `difficulty=${l}`).ece);
    const pl = levels.map((l) => cal(d, "medhallu", "platt", `difficulty=${l}`).ece);
    return row([cell(DET_NAME[d], widths[0]), ...levels.map((_, i) => cell(`${f3(raw[i])} → ${f3(pl[i])}`, widths[1], { align: C })),
      cell(`${f3(cal(d, "medhallu", "raw").ece)} → ${f3(cal(d, "medhallu", "platt").ece)}`, widths[4], { align: C })]);
  });
  const n = levels.map((l) => det("hhem", "medhallu", `difficulty=${l}`).n_examples);
  const header = metric === "auroc"
    ? ["Detector", `Easy (n = ${n[0]})`, `Medium (n = ${n[1]})`, `Hard (n = ${n[2]})`, "Hard minus easy"]
    : ["Detector", "Easy", "Medium", "Hard", "All MedHallu"];
  return table(widths, header, rows);
}

function rawEceTable() {
  const widths = [1760, 1900, 1900, 1900, 1900];
  const rows = DETECTORS.map((d) => row([cell(DET_NAME[d], widths[0]),
    ...DATASETS.map((ds) => { const r = sum(d, ds); return ciCell(r.ece_raw, r.ece_raw_ci_low, r.ece_raw_ci_high, widths[1]); })]));
  return table(widths, ["Detector", ...DATASETS.map((d) => `${DS_NAME[d]} (${DS_DOMAIN[d]})`)], rows);
}

function meanScoreTable() {
  const widths = [1760, 1900, 1900, 1900, 1900];
  const rows = DETECTORS.map((d) => row([cell(DET_NAME[d], widths[0]),
    ...DATASETS.map((ds) => cell(f3(cal(d, ds, "raw").mean_score), widths[1], { align: C }))]));
  rows.push(row([cell("**Observed rate**", widths[0]), ...DATASETS.map((ds) => cell(`**${f3(sum("hhem", ds).hallucination_rate)}**`, widths[1], { align: C }))]));
  return table(widths, ["Detector", ...DATASETS.map((d) => DS_NAME[d])], rows);
}

function recalibrationTable() {
  const widths = [2160, 1200, 1200, 1200, 1200, 1200, 1200];
  const rows = [];
  for (const ds of DATASETS) {
    const p = sum("hhem", ds).hallucination_rate;
    rows.push(groupRow(`${DS_NAME[ds]} (${DS_DOMAIN[ds]}); predicting the base rate for every answer gives Brier ${f3(p * (1 - p))}`, widths));
    for (const d of DETECTORS) {
      const r = sum(d, ds);
      const eces = METHODS.map((m) => r[`ece_${m}`]);
      const best = Math.min(...eces);
      rows.push(row([cell(DET_NAME[d], widths[0]),
        ...eces.map((v) => cell(v === best ? `**${f3(v)}**` : f3(v), widths[1], { align: C })),
        cell(f3(r.brier_raw), widths[5], { align: C }), cell(f3(r.brier_platt), widths[6], { align: C })]));
    }
  }
  return table(widths, ["Detector", "ECE raw", "ECE Platt", "ECE temperature", "ECE isotonic", "Brier raw", "Brier Platt"], rows);
}

function plattTable() {
  const widths = [1900, 2160, 1325, 1325, 1325, 1325];
  const rows = [];
  for (const ds of DATASETS) {
    for (const d of DETECTORS) {
      const r = calibrators.find((x) => x.detector === d && x.dataset === ds && x.method === "platt");
      rows.push(row([cell(DS_NAME[ds], widths[0]), cell(DET_NAME[d], widths[1]),
        cell(String(r.n_calibration), widths[2], { align: C }), cell(String(r.n_calibration_hallucinated), widths[3], { align: C }),
        cell(f3(r.params.slope), widths[4], { align: C }), cell(f3(r.params.intercept), widths[5], { align: C })]));
    }
  }
  return table(widths, ["Dataset", "Detector", "Calibration n", "of which halluc.", "Slope a", "Intercept b"], rows);
}

function simpleTable(widths, header, data) {
  return table(widths, header, data.map((r) => row(r.map((v, i) => cell(v, widths[i], { align: i === 0 ? AlignmentType.LEFT : AlignmentType.LEFT })))));
}

// ---------- numbers quoted in the text ----------
const g = (d, k, ds) => sum(d, ds)[k];
const medMean = (d, k) => ["medhallu", "ragbench_covidqa", "ragbench_pubmedqa"].reduce((a, ds) => a + g(d, k, ds), 0) / 3;
const plattBetter = summary.filter((r) => r.ece_platt < r.ece_raw).length;
const medPlatt = summary.filter((r) => r.domain === "medical").map((r) => r.ece_platt);
const bestCounts = { platt: 0, temperature: 0, isotonic: 0 };
summary.forEach((r) => { const m = ["platt", "temperature", "isotonic"].reduce((a, b) => (r[`ece_${b}`] < r[`ece_${a}`] ? b : a)); bestCounts[m]++; });

// ---------- document body ----------
const body = [];

// Title page
body.push(
  new Paragraph({ spacing: { before: 2400, after: 240 }, alignment: AlignmentType.CENTER, children: [new TextRun({ font: FONT, text: "Trusting Hallucination Detectors in Medicine", font: FONT, size: 44, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [new TextRun({ font: FONT, text: "A training-free analysis of detection accuracy and confidence calibration on general and medical retrieval-augmented QA", font: FONT, size: 26, color: "404040" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ font: FONT, text: "Bamidele Akinyemi and Selma Samet", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [new TextRun({ font: FONT, text: "Project report, November 2026", size: 22, color: "595959" })] }),
);

// Abstract
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Abstract")] }),
  P(`We evaluate five pretrained hallucination detectors without any fine-tuning: HHEM-2.1-Open, LettuceDetect-v2 and its earlier v1 model, Bespoke-MiniCheck-7B and Lynx-8B. They are tested on one general-domain dataset (RAGTruth QA) and three medical retrieval-augmented question-answering datasets (RAGBench CovidQA, RAGBench PubMedQA and MedHallu). Every detector's output is converted to a single score, the probability that an answer is hallucinated. On a held-out evaluation partition we measure detection (AUROC, F1) and calibration (expected calibration error, Brier score) with grouped bootstrap 95% confidence intervals. We then test whether post-hoc recalibration, fitted only on a small labelled calibration partition (20% of each dataset), repairs the scores.`),
  P(`Detection quality drops from general to medical text for HHEM (AUROC ${f3(g("hhem", "auroc", "ragtruth_qa"))} on RAGTruth vs a medical mean of ${f3(medMean("hhem", "auroc"))}), LettuceDetect-v2 (${f3(g("lettucedetect", "auroc", "ragtruth_qa"))} vs ${f3(medMean("lettucedetect", "auroc"))}) and LettuceDetect-v1. MiniCheck degrades less, and RAGBench PubMedQA is the hardest dataset for every detector (AUROC 0.575 to 0.672). HHEM and LettuceDetect are well calibrated on general text (ECE about 0.04) but not on medical text (mean ECE 0.16 to 0.20). MiniCheck is miscalibrated everywhere, and Lynx gives almost only 0 or 1. Platt scaling lowers ECE in ${plattBetter} of 20 detector and dataset pairs and brings every medical ECE to between ${f3(Math.min(...medPlatt))} and ${f3(Math.max(...medPlatt))}. However, recalibration cannot improve ranking: on PubMedQA the recalibrated scores are barely more informative than predicting the base rate. Lynx's strong medical results must be read with care, because its training data overlap with all four datasets.`),
);

body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Contents")], pageBreakBefore: true }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  P("_If the table of contents is empty, right-click it in Word and choose Update Field._"),
);

// 1 Introduction
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("1. Introduction")] }),
  P("Retrieval-augmented generation (RAG) grounds a language model's answer in retrieved documents, but the model can still state things the documents do not support. In medicine such hallucinations can mislead clinicians and patients, so RAG systems are increasingly paired with hallucination detectors: models that read the question, the retrieved passage and the answer, and judge whether the answer is supported."),
  P("For a detector to be useful in practice it must do two things. It must **rank** answers well, putting hallucinated answers above faithful ones. Its score must also be **calibrated**: when it says an answer is 80% likely to be hallucinated, about 80% of such answers should be. Calibration is what makes a simple operating rule possible, such as \"send any answer with more than 30% risk to a human reviewer\". A detector can rank well and still be badly calibrated, and both properties can break when the domain changes from the general web text most detectors are trained on to specialised medical text."),
  P("This study asks three research questions:"),
  numbered("**RQ1 (detection).** How well do pretrained hallucination detectors detect hallucinations in medical RAG answers, compared with general-domain answers?", "rq"),
  numbered("**RQ2 (calibration).** Are the detectors' scores calibrated, and does calibration degrade from general to medical text?", "rq"),
  numbered("**RQ3 (repair).** Can post-hoc calibration fitted on a small labelled medical subset restore calibration?", "rq"),
  P("All detectors are used exactly as released; the only thing fitted is a small calibration map on top of each detector's score (Section 2.5). The study is therefore training-free with respect to the detectors themselves."),
  P("**Contributions.** (1) A shared, reproducible pipeline that runs four detector families on the same data with the same metrics, pinning every model version and caching every score. (2) A comparison of detection and calibration across one general and three medical datasets, with grouped bootstrap confidence intervals. (3) An evaluation of three recalibration methods fitted on a held-out 20% partition. (4) A qualitative analysis of why Lynx fails on RAGTruth, based on its own written reasoning."),
);

// 2 Setup
body.push(H1("2. Experimental setup"),
  H2("2.1 Datasets"),
  P("Each dataset is converted to one record per answer, with the question, the retrieved passage(s), the answer and a binary label (1 = hallucinated). Records are split by source question into a **calibration partition** (20%) and an **evaluation partition** (80%) with a fixed seed (42), so that answers to the same question never appear in both. The calibration partition is used only to fit calibrators and tune thresholds; all reported metrics come from the evaluation partition."),
  bullet("**RAGTruth QA** (general): questions from MS MARCO answered by six different LLMs, with hallucinated spans annotated by humans. An answer is labelled hallucinated if it contains at least one annotated span. Only the test split is used, because LettuceDetect was trained on the RAGTruth training split."),
  bullet("**RAGBench CovidQA** and **RAGBench PubMedQA** (medical): test splits of the RAGBench benchmark. An answer is labelled hallucinated when RAGBench's LLM annotator judged it not fully supported by the context. These labels come from an LLM, not from human experts."),
  bullet("**MedHallu** (medical): built from the expert-labelled subset of PubMedQA. Each question has one correct answer and one generated hallucinated answer, so the dataset is exactly balanced. Each hallucinated answer has a difficulty level (easy, medium or hard)."),
  tableTitle("**Table 1.** Datasets and partitions. Counts are answers, with hallucinated answers in parentheses."),
  datasetTable(),
  P(""),
  H2("2.2 Detectors"),
  P("Four detector families are studied, plus the earlier LettuceDetect-v1 model as a supplementary comparison. Each adapter converts the model's native output into the same quantity, P(hallucinated), so that every downstream metric is computed identically. Detectors that only produce a verdict or a list of spans are given a continuous score from their own token probabilities, because AUROC and calibration need a continuous score."),
  tableTitle("**Table 2.** Detectors, inputs, score definitions and published training data that overlaps our datasets."),
  detectorTable(),
  P(""),
  bullet("**HHEM-2.1-Open** scores a passage and answer pair directly and returns P(consistent)."),
  bullet("**LettuceDetect-v2** is prompted with the package's own frozen prompt and replies with a JSON list of hallucinated spans. Its score is one minus the probability, computed by teacher forcing, that it replies with an empty list followed by its end-of-turn token. An answer the model would flag with any span therefore scores high."),
  bullet("**LettuceDetect-v1** labels each answer token; the answer score is the maximum token probability, the rule LettuceDetect uses for answer-level decisions."),
  bullet("**MiniCheck-7B** is run through its official package. It splits the answer into sentences and the passage into chunks, reads P(supported) as the probability of the model answering \"Yes\", keeps each sentence's best chunk, and takes the weakest sentence. The answer is supported only if every sentence is."),
  bullet("**Lynx-8B** is prompted with the verbatim prompt from its model card, writes its reasoning, and ends with a PASS or FAIL verdict. Generation is greedy (up to 600 new tokens). At the token where the verdict starts, the top-20 candidate tokens are split into FAIL and PASS spellings, and the score is P(FAIL) / (P(FAIL) + P(PASS)). Lynx produced a readable verdict for every one of the 5,596 answers."),
  H2("2.3 Pipeline and reproducibility"),
  P("All detectors run through one shared pipeline: prepare data, run inference, evaluate detection, calibrate, and report. Every model is pinned to a Hugging Face commit, and every cached score stores that revision together with a fingerprint of the question, passage and answer it was computed on. The cache refuses scores from a different model version or from edited text, and an interrupted run resumes where it stopped. Detectors with conflicting dependencies run in separate Python environments (Appendix B)."),
  P("HHEM was run on a CPU. LettuceDetect, MiniCheck and Lynx were run on one NVIDIA RTX A6000 (48 GB); MiniCheck and Lynx used the vLLM inference engine and took about 29 and 20 minutes respectively for all 5,596 answers. Rescoring 50 RAGTruth answers with Lynx in a separate session reproduced the cached scores to within 0.017."),
  H2("2.4 Metrics"),
  bullet("**AUROC**: the probability that a randomly chosen hallucinated answer scores higher than a randomly chosen faithful one. It is threshold-free; 0.5 is chance."),
  bullet("**F1 at 0.5** uses the natural threshold for a probability. **F1 at a tuned threshold** uses the threshold that maximises F1 on the calibration partition, applied unchanged to the evaluation partition."),
  bullet("**Expected calibration error (ECE)**: scores are placed in 10 equal-width bins; ECE is the average, weighted by bin size, of the gap between the mean score in a bin and the observed hallucination rate in that bin. Lower is better; 0 is perfect."),
  bullet("**Brier score**: the mean squared difference between the score and the 0/1 label. It rewards both calibration and discrimination. Predicting the dataset's base rate p for every answer gives a Brier score of p(1 - p), a useful reference point."),
  bullet("**95% confidence intervals** come from a grouped bootstrap (1,000 resamples, seed 42) that resamples whole source questions, because answers to the same question are not independent."),
  H2("2.5 Post-hoc recalibration"),
  P("Three calibrators are fitted for each detector and dataset on the calibration partition only, and evaluated on the evaluation partition:"),
  bullet("**Platt scaling** (primary method): logistic regression on the log-odds of the score, P' = sigmoid(a * logit(s) + b). It can both stretch and shift the scores."),
  bullet("**Temperature scaling**: a single parameter T, P' = sigmoid(logit(s) / T). It can make scores more or less extreme but cannot shift them, and it preserves ranking."),
  bullet("**Isotonic regression**: a non-parametric, monotone step function. It is the most flexible, needs more data, and can merge scores into ties, which slightly changes AUROC."),
  P("A test confirmed the calibrators never see evaluation labels: flipping every evaluation label leaves all fitted parameters unchanged."),
);

// 3 Results
const lettuceDrop = `${f3(g("lettucedetect", "auroc", "ragtruth_qa"))} on RAGTruth to ${f3(g("lettucedetect", "auroc", "medhallu"))}, ${f3(g("lettucedetect", "auroc", "ragbench_covidqa"))} and ${f3(g("lettucedetect", "auroc", "ragbench_pubmedqa"))}`;
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("3. Results")] }),
  H2("3.1 Detection (RQ1)"),
  P(`Table 3 and Figure 1 report detection on the evaluation partition. On general text, LettuceDetect-v2 ranks answers best (AUROC ${f3(g("lettucedetect", "auroc", "ragtruth_qa"))}), followed by LettuceDetect-v1, MiniCheck and HHEM. Lynx is a clear outlier at ${f3(g("lynx", "auroc", "ragtruth_qa"))}, despite having been trained on RAGTruth data (Section 3.5).`),
  P(`Moving to medical text, detection degrades for three of the five detectors. LettuceDetect-v2 falls from ${lettuceDrop} (MedHallu, CovidQA, PubMedQA). HHEM falls from ${f3(g("hhem", "auroc", "ragtruth_qa"))} to ${f3(g("hhem", "auroc", "medhallu"))}, ${f3(g("hhem", "auroc", "ragbench_covidqa"))} and ${f3(g("hhem", "auroc", "ragbench_pubmedqa"))}. MiniCheck degrades less (${f3(g("minicheck", "auroc", "ragtruth_qa"))} to ${f3(g("minicheck", "auroc", "medhallu"))}, ${f3(g("minicheck", "auroc", "ragbench_covidqa"))} and ${f3(g("minicheck", "auroc", "ragbench_pubmedqa"))}) and is the most consistent detector across domains. Lynx is the only detector that does better on medical text, with the best MedHallu result of all (${f3(g("lynx", "auroc", "medhallu"))}); because Lynx was trained on PubMedQA, from which MedHallu is built, this result is likely inflated.`),
  P("**RAGBench PubMedQA is the hardest dataset for every detector** (AUROC 0.575 to 0.672). Its labels come from an LLM annotator, so part of this difficulty may be label noise rather than detector failure. CovidQA has only 198 evaluation answers (33 hallucinated), so its confidence intervals are wide and most differences between detectors there are not significant."),
  P("The fixed 0.5 threshold is poorly placed on medical data. For HHEM, LettuceDetect and Lynx the best thresholds on CovidQA and PubMedQA lie between 0.0002 and 0.15, so at 0.5 they miss most hallucinations (F1 at 0.5 of 0.13 to 0.27 on PubMedQA, except MiniCheck at 0.51). Tuning the threshold helps, but Table 3 also shows a trivial baseline that flags every answer. On PubMedQA every detector's tuned F1 is within 0.05 of that baseline, and on MedHallu HHEM and LettuceDetect-v1 fall below it. On these datasets a good F1 can be reached without any real detection, which is why AUROC is the primary detection measure here."),
  tableTitle("**Table 3.** Detection on the evaluation partition. Best AUROC per dataset in bold. The \"flag every answer\" row is a trivial baseline."),
  detectionTable(),
  figure("results/figures/comparison/detection.png", 620),
  caption("**Figure 1.** AUROC (left) and F1 at threshold 0.5 (right) per dataset and detector, general domain first. Error bars are grouped bootstrap 95% intervals; the dashed line marks chance-level AUROC."),
  H3("Effect of hallucination difficulty (MedHallu)"),
  P("MedHallu grades each hallucinated answer by how hard it is to spot. Every detector loses ranking ability from easy to hard hallucinations (Table 4). HHEM and LettuceDetect-v1 are close to chance on hard cases (0.543 and 0.557), whereas Lynx (0.904), MiniCheck (0.770) and LettuceDetect-v2 (0.740) keep most of their performance."),
  tableTitle("**Table 4.** AUROC on MedHallu by difficulty of the hallucinated answer (each level also contains the matching correct answers)."),
  difficultyTable("auroc"),
  P(""),
);

body.push(H2("3.2 Calibration of raw scores (RQ2)"),
  P(`Table 5 gives the expected calibration error of each detector's raw score. HHEM and LettuceDetect are well calibrated on general text (ECE ${f3(g("hhem", "ece_raw", "ragtruth_qa"))} and ${f3(g("lettucedetect", "ece_raw", "ragtruth_qa"))}), but their calibration degrades markedly on medical text: the mean medical ECE is ${f3(medMean("hhem", "ece_raw"))} for HHEM, ${f3(medMean("lettucedetect", "ece_raw"))} for LettuceDetect-v2 and ${f3(medMean("lettucedetect-v1", "ece_raw"))} for LettuceDetect-v1. The confidence intervals on RAGTruth and MedHallu do not overlap for any of the three, so for these detectors the answer to RQ2 is yes: calibration breaks when the domain changes.`),
  P(`Two detectors do not follow this pattern. **MiniCheck is miscalibrated everywhere** and worst on general text (ECE ${f3(g("minicheck", "ece_raw", "ragtruth_qa"))}), even though it ranks RAGTruth answers well (AUROC ${f3(g("minicheck", "auroc", "ragtruth_qa"))}). It is a textbook case of a detector that is accurate but not calibrated. **Lynx's scores are nearly binary**: almost every score is close to 0 or 1, so whenever Lynx is wrong it is wrong with full confidence (ECE 0.112 to 0.285).`),
  tableTitle("**Table 5.** ECE of raw scores on the evaluation partition, with 95% intervals (lower is better)."),
  rawEceTable(),
  P(""),
  P("The direction of the error differs by dataset (Table 6). On MedHallu, HHEM, LettuceDetect-v2 and MiniCheck predict hallucination far too often (mean score above 0.7 while half the answers are hallucinated). On PubMedQA, LettuceDetect and Lynx do the opposite: they predict hallucination far too rarely (mean scores 0.05 to 0.14 against an observed rate of 0.30), so they miss hallucinations with high confidence. MiniCheck overestimates the hallucination rate on every dataset. A single global fix could not correct errors that run in opposite directions; this is why calibration has to be fitted per domain."),
  tableTitle("**Table 6.** Mean raw score compared with the observed hallucination rate on the evaluation partition."),
  meanScoreTable(),
  P(""),
);

body.push(H2("3.3 Post-hoc recalibration (RQ3)"),
  P(`Table 7 and Figure 2 compare the raw scores with the three recalibrated versions. **Platt scaling lowers ECE in ${plattBetter} of the 20 detector and dataset pairs.** The two exceptions are HHEM and LettuceDetect-v2 on RAGTruth, which were already well calibrated; there Platt changes ECE by less than 0.01, within the confidence intervals. On medical data every Platt-scaled ECE lies between ${f3(Math.min(...medPlatt))} and ${f3(Math.max(...medPlatt))}. The largest repairs are HHEM on MedHallu (${f3(g("hhem", "ece_raw", "medhallu"))} to ${f3(g("hhem", "ece_platt", "medhallu"))}), MiniCheck on PubMedQA (${f3(g("minicheck", "ece_raw", "ragbench_pubmedqa"))} to ${f3(g("minicheck", "ece_platt", "ragbench_pubmedqa"))}) and Lynx on PubMedQA (${f3(g("lynx", "ece_raw", "ragbench_pubmedqa"))} to ${f3(g("lynx", "ece_platt", "ragbench_pubmedqa"))}).`),
  P(`Across all 20 pairs Platt gives the lowest ECE ${bestCounts.platt} times, isotonic regression ${bestCounts.isotonic} times and temperature scaling ${bestCounts.temperature} times. Temperature scaling is clearly weaker for MiniCheck (for example ECE ${f3(g("minicheck", "ece_temperature", "ragtruth_qa"))} on RAGTruth after scaling) because MiniCheck's scores are biased in one direction, and temperature can only stretch scores, not shift them. Isotonic regression is competitive on large calibration sets, but on RAGTruth, whose calibration partition holds only 24 hallucinated answers, it is worse than Platt scaling for every detector and worse than the raw scores for the three detectors that were already well calibrated.`),
  P("**Calibration is not the same as usefulness.** The Brier score shows the limit of recalibration. On PubMedQA, predicting the base rate (30.1%) for every answer gives a Brier score of 0.210; after Platt scaling all five detectors score between 0.196 and 0.208. The recalibrated scores are honest, but they barely move away from \"about 30% risk\" for any answer, because the detectors cannot separate hallucinated from faithful PubMedQA answers in the first place. The same happens for HHEM and LettuceDetect-v1 on MedHallu (Brier 0.240 against a baseline of 0.250). The fitted Platt slopes tell the same story (Appendix A): they are close to 1 on RAGTruth for the well-calibrated detectors and as small as 0.06 to 0.17 where the detector carries little information, meaning the calibrator flattens the score towards the base rate."),
  tableTitle("**Table 7.** ECE and Brier score on the evaluation partition before and after recalibration fitted on the calibration partition. Lowest ECE per row in bold."),
  recalibrationTable(),
  figure("results/figures/comparison/calibration.png", 430),
  caption("**Figure 2.** ECE of raw and recalibrated scores, one panel per detector, on a shared scale. Error bars are grouped bootstrap 95% intervals."),
  P("Platt scaling fitted on all MedHallu calibration answers also reduces ECE within every difficulty level (Table 8), although HHEM remains the worst calibrated on hard cases."),
  tableTitle("**Table 8.** MedHallu ECE by difficulty, raw score → Platt-scaled score."),
  difficultyTable("ece"),
  P(""),
);

body.push(H2("3.4 Reliability diagrams"),
  P("Reliability diagrams plot the mean predicted probability in each bin against the observed hallucination rate; a calibrated detector follows the diagonal. Figures 3 and 4 show four representative cases. The bar chart under each diagram shows how many answers fall in each bin; bins with few answers give noisy rates."),
  figurePair("results/figures/reliability/hhem/medhallu.png", "results/figures/reliability/lettucedetect/ragtruth_qa.png"),
  caption("**Figure 3.** Left: HHEM on MedHallu. The raw curve is almost flat, so a raw score of 0.95 means only about a 60% chance of hallucination; Platt and isotonic scaling restore a rising curve. Right: LettuceDetect-v2 on RAGTruth, already close to the diagonal before recalibration."),
  figurePair("results/figures/reliability/minicheck/ragtruth_qa.png", "results/figures/reliability/lynx/ragbench_pubmedqa.png"),
  caption("**Figure 4.** Left: MiniCheck on RAGTruth, far below the diagonal (it overestimates hallucination) until recalibrated. Right: Lynx on PubMedQA. About 1,870 of the 1,960 answers get a score below 0.1, yet about 28% of those are hallucinated: near-binary, overconfident scores. All three recalibrations move the curve close to the diagonal."),
);

body.push(H2("3.5 Case study: why Lynx fails on RAGTruth"),
  P("Lynx misses 115 of the 160 hallucinated RAGTruth answers in the evaluation and calibration data, giving them under 10% risk, and gives over 90% risk to 56 of the 740 faithful ones. To understand why, Lynx's full written reasoning was regenerated for 30 missed hallucinations and 20 false alarms."),
  bullet("**Small invented details are lost in long answers.** In the hallucinations Lynx misses, the annotated hallucinated text is a median 16% of the answer; in those it catches, 25%. RAGTruth answers are long summaries, and Lynx judges whether the summary as a whole is faithful, letting one invented figure or claim pass."),
  bullet("**Lynx is lenient even when it notices the problem.** In 6 of the 30 misses, its own reasoning states that part of the answer is not supported by the passage, and it still outputs PASS."),
  bullet("**The misses are not mainly subtle errors.** Most missed spans are labelled \"evident baseless information\" by RAGTruth's annotators, the same mix as in the hallucinations Lynx catches."),
  bullet("**Its false alarms are mostly strictness.** In 10 of the 20 false alarms Lynx objects to added information the annotators accepted; some of these are borderline cases where Lynx is arguably right."),
  P("In short, RAGTruth counts any single invented phrase as a hallucination, while Lynx judges overall faithfulness. This mismatch in the definition of a hallucination, rather than a lack of exposure to the data, explains Lynx's low RAGTruth score."),
);

// 4 Discussion
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("4. Discussion")] }),
  H2("4.1 Answers to the research questions"),
  P("**RQ1.** Pretrained detectors are clearly weaker on medical RAG answers. Three of the five detectors lose substantial ranking ability from general to medical text, all detectors struggle on RAGBench PubMedQA, and all lose ground on MedHallu's hard hallucinations. MiniCheck is the most robust across domains. Lynx is the strongest on MedHallu, but training overlap prevents treating that as evidence of medical generalisation."),
  P("**RQ2.** For HHEM and LettuceDetect, which are well calibrated on general text, calibration degrades markedly on medical text. MiniCheck and Lynx are poorly calibrated in both domains, MiniCheck through a consistent overestimate of risk and Lynx through near-binary scores. The direction of miscalibration varies by dataset, so no detector's raw score can be read as a probability on medical data."),
  P("**RQ3.** Yes, for calibration. Platt scaling, fitted on as few as 48 labelled answers, brings every medical ECE down to 0.10 or less, and it is the most reliable of the three methods. However, recalibration cannot add information the detector does not have: where ranking is weak (PubMedQA, HHEM on MedHallu), calibrated scores collapse towards the base rate and offer little help in separating answers."),
  H2("4.2 Implications for a \"needs human review\" rule"),
  P("A practical deployment would send answers above some risk level to a human. The results suggest three requirements for such a rule in a medical setting:"),
  bullet("**Recalibrate per domain.** Raw scores and the default 0.5 threshold are unreliable on medical data. A small labelled sample from the target domain (here 20% of each dataset) is enough to fit Platt scaling and to choose the threshold."),
  bullet("**Check ranking before trusting calibration.** A low ECE only means the stated risk is honest. If AUROC is low, honest risks will be close to the base rate for every answer, and the rule will either flag almost everything or almost nothing."),
  bullet("**Choose detectors by medical ranking.** Among the detectors without medical training overlap, LettuceDetect-v2 and MiniCheck give the best medical AUROC; MiniCheck in particular needs recalibration before its scores are used as probabilities."),
  H2("4.3 Limitations"),
  bullet("**Training-data overlap.** Lynx was trained on CovidQA, PubMedQA and RAGTruth data, and MedHallu is built from PubMedQA, so none of our datasets is fully unseen for Lynx. LettuceDetect was trained on the RAGTruth training split; we use only its test split."),
  bullet("**Label quality.** RAGBench labels come from an LLM annotator, not human experts, and MedHallu's hallucinations are synthetic and balanced 50/50. Label noise may cap the achievable AUROC on PubMedQA."),
  bullet("**Small calibration sets.** CovidQA's calibration partition has 48 answers with only 6 hallucinated, and RAGTruth's has 24 hallucinated answers, so calibrators fitted there are uncertain; isotonic regression in particular overfits."),
  bullet("**One general-domain dataset.** The general-versus-medical comparison rests on RAGTruth QA alone."),
  bullet("**Score extraction.** LettuceDetect-v2 and Lynx do not output a confidence; our scores are derived from their token probabilities. Lynx's score uses the top-20 candidate tokens, so very unlikely verdicts are treated as probability zero."),
  bullet("**Calibration measurement.** ECE depends on the binning (10 equal-width bins) and is coarse for near-binary scores such as Lynx's. Brier scores are reported alongside ECE for this reason."),
);

// 5 Conclusion
body.push(H1("5. Conclusion"),
  P("Off-the-shelf hallucination detectors cannot be trusted at face value on medical RAG answers. Most of them rank medical answers less well than general ones, and none of their raw scores can be read as a probability on medical data. A small labelled sample from the target domain fixes the second problem: Platt scaling makes the scores honest. It does not fix the first, and on the hardest dataset the honest answer is that the detectors know little. Calibration should therefore be paired with a check of ranking quality before a detector is used to decide which answers a human must review."),
);

// References
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("References")] }),
  ...[
    "Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1).",
    "Friel, R., Belyi, M., and Sanyal, A. (2024). RAGBench: Explainable benchmark for retrieval-augmented generation systems. arXiv preprint.",
    "Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.",
    "Jin, Q., Dhingra, B., Liu, Z., Cohen, W., and Lu, X. (2019). PubMedQA: A dataset for biomedical research question answering. EMNLP.",
    "Kovács, Á., and Recski, G. (2025). LettuceDetect: A hallucination detection framework for RAG applications. arXiv preprint.",
    "Möller, T., Reina, A., Jayakumar, R., and Pietsch, M. (2020). COVID-QA: A question answering dataset for COVID-19. ACL Workshop on NLP for COVID-19.",
    "Naeini, M. P., Cooper, G., and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. AAAI.",
    "Niu, C., Wu, Y., Zhu, J., et al. (2024). RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models. ACL.",
    "Pandit, S., et al. (2025). MedHallu: A comprehensive benchmark for detecting medical hallucinations in large language models. arXiv preprint.",
    "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. Advances in Large Margin Classifiers.",
    "Ravi, S. S., Mielczarek, B., Kannappan, A., Kiela, D., and Qian, R. (2024). Lynx: An open source hallucination evaluation model. arXiv:2407.08488.",
    "Tang, L., Laban, P., and Durrett, G. (2024). MiniCheck: Efficient fact-checking of LLMs on grounding documents. EMNLP.",
    "Vectara (2024). HHEM-2.1-Open: Hughes Hallucination Evaluation Model. Model card, Hugging Face.",
    "Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. KDD.",
  ].map((t) => new Paragraph({ children: runs(t), spacing: { after: 100 }, indent: { left: 360, hanging: 360 } })),
);

// Appendices
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Appendix A. Platt scaling parameters")] }),
  P("Platt scaling maps a raw score s to sigmoid(a * logit(s) + b), fitted on the calibration partition. A slope near 1 means the raw score already carries well-scaled information; a slope near 0 means the calibrator largely replaces the score with the base rate."),
  tableTitle("**Table A1.** Calibration partition sizes and fitted Platt parameters."),
  plattTable(),
);
body.push(H1("Appendix B. Models, software and hardware"),
  tableTitle("**Table B1.** Pinned model versions (Hugging Face commit)."),
  simpleTable([2200, 4560, 2600], ["Detector", "Model", "Revision"], [
    ["HHEM-2.1-Open", "vectara/hallucination_evaluation_model", "de9a5e6ba9ba"],
    ["LettuceDetect-v2", "KRLabsOrg/lettucedect-v2-qwen-2b", "1833c76f4408"],
    ["LettuceDetect-v1", "KRLabsOrg/lettucedect-large-modernbert-en-v1", "22296c700ef0"],
    ["MiniCheck-7B", "bespokelabs/Bespoke-MiniCheck-7B (minicheck package b58b9fa)", "1ed7786bcda3"],
    ["Lynx-8B v1.1", "PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct-v1.1", "00de9f9062d9"],
  ]),
  P(""),
  tableTitle("**Table B2.** Inference environments."),
  simpleTable([2200, 2200, 4960], ["Detectors", "Hardware", "Software"], [
    ["HHEM", "Intel CPU (macOS)", "Python 3.12, torch 2.2.2, transformers 4.44.2, float32"],
    ["LettuceDetect v2 and v1", "NVIDIA RTX A6000, 48 GB", "torch 2.15.0, transformers 5.24.0, lettucedetect 0.2.3, bfloat16"],
    ["MiniCheck, Lynx", "NVIDIA RTX A6000, 48 GB", "Python 3.13, vLLM 0.34.0, torch 2.14.0, transformers 5.22.2; MiniCheck bfloat16, Lynx float16 (its configured precision); greedy decoding, context up to 32,768 tokens"],
  ]),
  P(""),
  P("Evaluation, calibration and figures were produced on the CPU machine with the project's own implementations of the metrics and calibrators (no external machine-learning library), all covered by unit tests. The full pipeline, environment instructions and commands are documented in the repository README; inference was run from commit 24e6feb."),
);


// ---------- complete-results appendices ----------
const SUBSETS = [];
for (const ds of DATASETS) {
  SUBSETS.push([ds, "all"]);
  if (ds === "medhallu") ["easy", "medium", "hard"].forEach((l) => SUBSETS.push([ds, `difficulty=${l}`]));
}
const subsetName = (ds, sub) => (sub === "all" ? `${DS_NAME[ds]} (${DS_DOMAIN[ds]})` : `${DS_NAME[ds]}, ${sub.replace("difficulty=", "")} hallucinations`);

function fullDetectionTable() {
  const widths = [1765, 1085, 1085, 1085, 1085, 1085, 1085, 1085];
  const rows = [];
  for (const [ds, sub] of SUBSETS) {
    const n = det("hhem", ds, sub);
    rows.push(groupRow(`${subsetName(ds, sub)}; n = ${n.n_examples}, ${n.n_hallucinated} hallucinated`, widths));
    for (const d of DETECTORS) {
      const r = det(d, ds, sub);
      rows.push(row([cell(DET_NAME[d], widths[0]),
        ...[r.auroc, r["precision@0.5"], r["recall@0.5"], r["f1@0.5"], r.tuned_threshold, r["precision@tuned"], r["recall@tuned"], r["f1@tuned"]]
          .slice(0, 7).map((v) => cell(f3(v), widths[1], { align: C }))]));
    }
  }
  return table(widths, ["Detector", "AUROC", "Precision at 0.5", "Recall at 0.5", "F1 at 0.5", "Tuned t", "Precision at t", "Recall at t"], rows);
}
function tunedF1Note() { return P("F1 at the tuned threshold for the full datasets is given in Table 3; for the difficulty subsets it uses the threshold tuned on all MedHallu calibration answers."); }

function fullCalTable(metric) {
  const widths = [1760, 1900, 1900, 1900, 1900];
  const rows = [];
  for (const [ds, sub] of SUBSETS) {
    rows.push(groupRow(subsetName(ds, sub), widths));
    for (const d of DETECTORS) {
      rows.push(row([cell(DET_NAME[d], widths[0]), ...METHODS.map((m) => {
        const r = cal(d, ds, m, sub);
        return metric === "auroc" ? cell(f3(r.auroc), widths[1], { align: C })
          : ciCell(r[metric], r[`${metric}_ci_low`], r[`${metric}_ci_high`], widths[1]);
      })]));
    }
  }
  return table(widths, ["Detector", "Raw", "Platt", "Temperature", "Isotonic"], rows);
}

body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Appendix C. Complete detection results")] }),
  P("Every detection metric for all five detectors, on every dataset and on each MedHallu difficulty level. The tuned threshold t is chosen on the calibration partition to maximise F1."),
  tableTitle("**Table C1.** Detection metrics on the evaluation partition."),
  fullDetectionTable(),
  tunedF1Note(),
);
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Appendix D. Complete calibration results")] }),
  P("ECE and Brier score with grouped bootstrap 95% intervals, and AUROC, for the raw scores and each recalibration method, for all five detectors on every dataset and MedHallu difficulty level. Calibrators for the difficulty levels are the ones fitted on all MedHallu calibration answers."),
  tableTitle("**Table D1.** ECE [95% CI] (lower is better)."),
  fullCalTable("ece"),
  P(""),
  tableTitle("**Table D2.** Brier score [95% CI] (lower is better)."),
  fullCalTable("brier"),
  P(""),
  tableTitle("**Table D3.** AUROC after recalibration. Platt and temperature scaling preserve ranking; isotonic regression can merge scores into ties and so changes AUROC slightly."),
  fullCalTable("auroc"),
);

const REL = ["ragtruth_qa", "medhallu", "ragbench_covidqa", "ragbench_pubmedqa", "medhallu_difficulty-easy", "medhallu_difficulty-medium", "medhallu_difficulty-hard"];
const relName = (f) => f.startsWith("medhallu_difficulty") ? `MedHallu, ${f.split("-")[1]} hallucinations` : DS_NAME[f];
body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("Appendix E. All reliability diagrams")] }),
  P("Reliability diagrams for every detector and dataset, including each MedHallu difficulty level. Each diagram shows the raw score (gray) and the three recalibrated versions against the diagonal of perfect calibration; the ECE of each is given in the legend, and the bars below show how many evaluation answers fall in each bin of the raw score."));
let figNo = 1;
DETECTORS.forEach((d, i) => {
  body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, pageBreakBefore: i > 0, children: [new TextRun(`E.${i + 1} ${DET_NAME[d]}`)] }));
  for (let k = 0; k < REL.length; k += 2) {
    const pair = REL.slice(k, k + 2);
    const rels = pair.map((f) => `results/figures/reliability/${d}/${f}.png`);
    body.push(rels.length === 2 ? figurePair(rels[0], rels[1]) : figure(rels[0], 300));
    body.push(caption(`**Figure E${figNo}.** ${DET_NAME[d]}: ${pair.map(relName).join(" (left) and ")}${pair.length === 2 ? " (right)" : ""}.`));
    figNo++;
  }
});

// ---------- document ----------
const doc = new Document({
  creator: "Bamidele Akinyemi and Selma Samet",
  title: "Trusting Hallucination Detectors in Medicine",
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Normal", name: "Normal", quickFormat: true, run: { font: FONT, size: 22 } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22, bold: true, color: "404040" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
      { reference: "rq", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ font: FONT, children: [PageNumber.CURRENT], size: 18, color: "595959" })] })] }) },
    children: body,
  }],
});

const out = path.join(ROOT, "report", "Hallucination_Detector_Report.docx");
fs.mkdirSync(path.dirname(out), { recursive: true });
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("Wrote", out, buf.length, "bytes"); });
