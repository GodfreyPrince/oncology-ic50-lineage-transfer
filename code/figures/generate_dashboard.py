#!/usr/bin/env python3
"""Build the standalone, zero-CDN Project 08 interactive results dashboard.

Run: python3 figures/generate_dashboard.py
Output: figures/p8_oncology_ic50_dashboard.html

All values are embedded from results/oncology_eval_results.json and
data/processed/p8_drug_response.csv.gz. No external scripts, styles, fonts,
images or network requests.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "results" / "oncology_eval_results.json").read_text())
CFG = json.loads((ROOT / "configs" / "oncology_config.json").read_text())
AUDIT = json.loads((ROOT / "results" / "gdsc_audit.json").read_text())

MODELS = ["Single-Mutation Biomarker", "Multi-Driver Mutation Panel",
          "Multi-Gene Transcriptomic ML", "Combined Expression + Mutations"]
MODEL_SHORT = {
    "Single-Mutation Biomarker": "Single mutation",
    "Multi-Driver Mutation Panel": "Mutation panel",
    "Multi-Gene Transcriptomic ML": "Multi-gene RNA",
    "Combined Expression + Mutations": "Combined RNA + mut",
    "Tissue-Mean Only": "Tissue mean",
}
ORDER = [d["drug"] for d in CFG["drugs"]]
CLASS = {d["drug"]: d["class"] for d in CFG["drugs"]}
BIOMARKER = {d["drug"]: d["biomarker"] for d in CFG["drugs"]}

# lineage mean IC50 for panel C
resp = pd.read_csv(ROOT / "data" / "processed" / "p8_drug_response.csv.gz")
pl = resp.groupby(["lineage", "drug"])["ln_ic50"].mean().reset_index()
lag = pl.groupby("lineage")["ln_ic50"].agg(["mean", "std", "count"]).reset_index()
lin_n = resp.drop_duplicates("ModelID")["lineage"].value_counts()
lineage_profile = []
for _, r in lag.sort_values("mean", ascending=False).iterrows():
    lineage_profile.append({
        "lineage": r["lineage"], "mean": round(float(r["mean"]), 3),
        "ci_lo": round(float(r["mean"] - 1.96 * r["std"] / np.sqrt(r["count"])), 3),
        "ci_hi": round(float(r["mean"] + 1.96 * r["std"] / np.sqrt(r["count"])), 3),
        "n_lines": int(lin_n.get(r["lineage"], 0)),
        "heme": r["lineage"] in ["Lymphoid", "Myeloid"],
    })

drugs_payload = {}
for drug in ORDER:
    d = RES["drugs"][drug]
    drugs_payload[drug] = {
        "class": d["class"], "biomarker": d["biomarker"], "target": d["target"],
        "n_lines": d["n_lines"], "n_lineages": d["n_lineages"],
        "biomarker_prevalence": d["biomarker_prevalence"],
        "random": {m: {k: d["random_cv"][m].get(k) for k in
                       ["pearson_r", "pearson_r_ci95", "spearman_rho", "r2", "rmse",
                        "within_lineage_mean_r", "within_lineage_mean_r_ci95"]} for m in MODELS + ["Tissue-Mean Only"]},
        "loco": {m: {k: d["loco"][m].get(k) for k in
                     ["pearson_r", "pearson_r_ci95", "spearman_rho", "r2", "rmse",
                      "within_lineage_mean_r", "within_lineage_mean_r_ci95"]} for m in MODELS + ["Tissue-Mean Only"]},
        "paired": d["paired"],
    }

payload = {
    "study": RES["study"], "author": RES["author"], "seed": RES["seed"],
    "cohort": RES["cohort"], "summary": RES["summary"],
    "regimes": RES["regimes"], "models": MODELS, "model_short": MODEL_SHORT,
    "order": ORDER, "drugs": drugs_payload, "lineage_profile": lineage_profile,
    "audit": {
        "lineages": AUDIT["lineage_filter"]["lineage_counts_after_filter"],
        "sources": AUDIT["data_sources"],
        "checks": AUDIT["checks"],
        "all_checks_passed": AUDIT["all_checks_passed"],
        "top_genes": AUDIT["mutation_panel_top_genes"],
        "n_expression_genes": AUDIT["cohort"]["n_expression_genes"],
        "n_mutation_panel_genes": AUDIT["cohort"]["n_mutation_panel_genes"],
    },
}

DATA_JSON = json.dumps(payload, separators=(",", ":"), allow_nan=False)

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Project 08 · Pan-Cancer Drug Sensitivity Under Unseen Cancer-Type Shift</title>
<style>
:root {
  color-scheme: light dark;
  --host-bg: var(--background);
  --bg: light-dark(#f5f2ea, #0a1520);
  --panel: light-dark(#fffdf8, #122536);
  --panel2: light-dark(#ece7db, #193247);
  --ink: light-dark(#18222e, #f2ede2);
  --muted: light-dark(#5a6673, #a9b7c4);
  --line: light-dark(#d5cfc2, #2b4257);
  --teal: light-dark(#0b7a78, #3fb8a6);
  --amber: light-dark(#a86512, #e4a84b);
  --blue: light-dark(#1d5b9a, #6fa8dc);
  --coral: light-dark(#b64333, #e57661);
  --purple: light-dark(#664a9c, #a88bd8);
  --gray: light-dark(#687582, #9aa8b6);
  --green: light-dark(#1f7a4d, #66c78f);
}
* { box-sizing: border-box; border-radius: 0 !important; }
html, body { margin: 0; padding: 0; }
body {
  background: var(--host-bg, var(--bg));
  background: var(--bg);
  color: var(--ink);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.45;
}
a { color: var(--blue); }
.wrap { max-width: 1240px; margin: 0 auto; padding: 28px 22px 60px; }
header.hero { border-top: 6px solid var(--amber); padding: 22px 0 14px; }
.kicker { color: var(--amber); font-weight: 800; letter-spacing: .12em; font-size: 12px; text-transform: uppercase; }
h1 { font-size: clamp(25px, 3.3vw, 40px); line-height: 1.08; margin: 10px 0 12px; letter-spacing: -0.02em; }
.sub { color: var(--muted); font-size: 16px; max-width: 960px; margin: 0 0 10px; }
.byline { font-size: 13px; color: var(--muted); }
.byline b { color: var(--ink); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 22px 0 8px; }
.kpi { background: var(--panel); border: 1px solid var(--line); padding: 14px 16px; }
.kpi .big { font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }
.kpi .lbl { font-size: 12px; color: var(--muted); margin-top: 2px; }
.kpi.teal .big { color: var(--teal); }
.kpi.amber .big { color: var(--amber); }
.kpi.coral .big { color: var(--coral); }
section { margin-top: 34px; }
h2 { font-size: 21px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 .n { color: var(--amber); margin-right: 8px; font-variant-numeric: tabular-nums; }
.lede { color: var(--muted); margin: 0 0 14px; max-width: 980px; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 12px 0 14px; }
.controls label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; margin-right: 4px; }
button.pill, select, input[type=search] {
  font: inherit; font-size: 13px; padding: 6px 10px; border: 1px solid var(--line);
  background: var(--panel); color: var(--ink); cursor: pointer;
}
button.pill { font-weight: 600; }
button.pill.active { background: var(--teal); border-color: var(--teal); color: light-dark(#fff, #06201c); }
button.pill.amber.active { background: var(--amber); border-color: var(--amber); color: #1b1200; }
.card { background: var(--panel); border: 1px solid var(--line); padding: 16px 18px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 900px) { .grid2 { grid-template-columns: 1fr; } }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); margin: 8px 0; }
.legend i { display: inline-block; width: 11px; height: 11px; margin-right: 5px; vertical-align: -1px; }
.legend i.outline { background: transparent; border: 2px solid currentColor; }
.chartwrap { overflow-x: auto; }
svg { display: block; max-width: 100%; height: auto; }
svg text { fill: var(--ink); font-family: inherit; }
.tooltip {
  position: fixed; pointer-events: none; z-index: 99; background: var(--panel2); color: var(--ink);
  border: 1px solid var(--line); padding: 7px 9px; font-size: 12px; display: none; max-width: 320px;
  box-shadow: 0 2px 8px rgba(0,0,0,.18);
}
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
th { position: sticky; top: 0; background: var(--panel2); cursor: pointer; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
tr:hover td { background: color-mix(in srgb, var(--teal) 9%, transparent); }
.tblwrap { max-height: 560px; overflow: auto; border: 1px solid var(--line); background: var(--panel); }
.badge { display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 6px; border: 1px solid currentColor; }
.t-targeted { color: var(--blue); }
.t-cytotoxic { color: var(--coral); }
.pos { color: var(--teal); font-weight: 700; }
.neg { color: var(--coral); font-weight: 700; }
.neutral { color: var(--gray); font-weight: 700; }
.small { font-size: 12px; color: var(--muted); }
footer { margin-top: 42px; padding-top: 16px; border-top: 1px solid var(--line); color: var(--muted); font-size: 12px; }
code { background: var(--panel2); padding: 1px 4px; font-size: 12px; }
pre { white-space: pre-wrap; word-break: break-word; font-size: 11px; background: var(--panel2); padding: 10px; overflow: auto; max-height: 220px; }
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="kicker">Clinical AI Under Pressure · Paper 08 · Oncology pharmacogenomics</div>
    <h1>Pan-Cancer Drug Sensitivity (IC50): Does Multi-Gene Transcriptomic Machine Learning Beat Simple Single-Mutation Biomarkers on Unseen Cancer Types?</h1>
    <p class="sub" id="subtitle"></p>
    <div class="byline">Author: <b>Godfrey Prince</b> · Independent researcher · CPU analysis · $0 GPU · GDSC release 8.5 × DepMap 24Q4 Public</div>
  </header>

  <div class="kpis" id="kpis"></div>

  <section id="sec-tax">
    <h2><span class="n">1</span>The lineage-transfer tax: Random CV vs. Leave-One-Cancer-Type-Out</h2>
    <p class="lede">Every drug is scored on identical cell lines under a 5-fold random split stratified by lineage and under LOCO, where the held-out cancer type is never seen in training. Bars show out-of-fold Pearson r; hover for Pearson r and 2,000-replicate two-level cluster-bootstrap 95% CIs (seed 2026).</p>
    <div class="controls">
      <label>Predictor</label><span id="modelPills"></span>
      <label style="margin-left:10px">Class</label>
      <select id="classFilter"><option value="All">All 20 drugs</option><option value="Targeted">Targeted (13)</option><option value="Cytotoxic">Cytotoxic (7)</option></select>
      <label style="margin-left:10px">Metric</label>
      <select id="metricSelect"><option value="pearson_r">Pearson r</option><option value="within_lineage_mean_r">Within-tissue mean r</option><option value="r2">R²</option><option value="rmse">RMSE</option><option value="spearman_rho">Spearman ρ</option></select>
    </div>
    <div class="legend">
      <span style="color:var(--teal)"><i class="outline"></i>Random CV</span>
      <span style="color:var(--teal)"><i></i>LOCO (unseen cancer type)</span>
      <span style="color:var(--gray)"><i style="background:var(--gray)"></i>Tissue-mean only (Random; LOCO undefined)</span>
    </div>
    <div class="card chartwrap"><div id="taxChart"></div></div>
  </section>

  <section id="sec-paired">
    <h2><span class="n">2</span>Does multi-gene transcriptomic ML beat a binary mutation proxy?</h2>
    <p class="lede">Paired LOCO difference in Pearson r (Multi-Gene Transcriptomic ML − Single-Mutation Biomarker) with 95% bootstrap CI. Positive values favor RNA. Intervals are unadjusted. Proxies are not clinical tests; BCL2 had only one carrier.</p>
    <div class="legend">
      <span class="pos"><i style="background:var(--teal)"></i>CI &gt; 0: multi-gene wins</span>
      <span class="neg"><i style="background:var(--coral)"></i>CI &lt; 0: single mutation wins</span>
      <span class="neutral"><i style="background:var(--gray)"></i>CI spans 0</span>
    </div>
    <div class="card chartwrap"><div id="pairedChart"></div></div>
  </section>

  <section id="sec-within">
    <h2><span class="n">3</span>Global pan-cancer r vs. within-tissue r: lineage differences</h2>
    <p class="lede">Global r is computed on all held-out cell lines of a drug; within-tissue r is the unweighted mean of per-lineage Pearson r across the 16 cancer lineages. Constant predictions score zero by convention, not a defined correlation. Across the 222 of 320 strata where both vary, mean held-out r was 0.374 for RNA and 0.116 for mutation proxies. Pooled correlations can be distorted by fold-specific intercepts. The gray star is the Tissue-Mean-Only baseline under Random CV.</p>
    <div class="controls">
      <label>Regime</label><span id="regimePills"></span>
      <label style="margin-left:10px">Marker</label><span id="markerLegend" class="small"></span>
    </div>
    <div class="grid2">
      <div class="card chartwrap"><div id="scatterChart"></div></div>
      <div class="card chartwrap"><h3 style="margin:0 0 6px;font-size:15px">Lineage mean LN_IC50 across the 20 drugs</h3><div id="lineageChart"></div>
        <p class="small" style="margin:8px 0 0">Hematologic lineages (Lymphoid, Myeloid) are highlighted in purple. Error bars: ±1.96 SE across selected drugs (descriptive); n = profiled cell lines in the lineage.</p>
      </div>
    </div>
  </section>

  <section id="sec-table">
    <h2><span class="n">4</span>Full per-drug results</h2>
    <p class="lede">Click any column header to sort. Random and LOCO columns show out-of-fold Pearson r for each predictor; Δr columns show paired differences with 95% CIs. Search or filter by drug class.</p>
    <div class="controls">
      <input type="search" id="searchBox" placeholder="Search drug, target, biomarker…" style="min-width:240px">
      <select id="tableClass"><option value="All">All classes</option><option value="Targeted">Targeted</option><option value="Cytotoxic">Cytotoxic</option></select>
      <span class="small" id="rowCount"></span>
    </div>
    <div class="tblwrap"><table id="mainTable"><thead></thead><tbody></tbody></table></div>
  </section>

  <section id="sec-method">
    <h2><span class="n">5</span>Design, audit and data provenance</h2>
    <div class="grid2">
      <div class="card">
        <h3 style="margin:0 0 6px;font-size:15px">Leakage-free protocol</h3>
        <ul class="small" style="margin:0;padding-left:18px;line-height:1.6">
          <li><b>Model 0 — Single-Mutation Biomarker:</b> OLS on one prespecified binary driver gene (e.g., BRAF for dabrafenib/trametinib, EGFR for afatinib/osimertinib/erlotinib, ERBB2 for lapatinib, BRCA1/2 for olaparib, TP53 for nutlin-3a, BCL2 for venetoclax, PIK3CA for alpelisib, RB1 for palbociclib, ALK for crizotinib; TP53 for cytotoxic comparator), fit inside each training fold.</li>
          <li><b>Model 1 — Multi-Driver Mutation Panel:</b> RidgeCV + LightGBM on 538 curated binary somatic driver genes (DepMap oncogene/TSG high-impact annotations + biomarker genes); equal-weight ensemble.</li>
          <li><b>Model 2 — Multi-Gene Transcriptomic ML:</b> RidgeCV + ElasticNet + LightGBM on the top 2,000 most variable protein-coding genes, selected strictly inside each training fold; equal-weight ensemble.</li>
          <li><b>Model 3 — Combined:</b> same three learners on training-fold top 2,000 genes + driver mutation panel.</li>
          <li><b>Baseline — Tissue-Mean Only:</b> training-fold mean LN_IC50 per lineage (Random CV); undefined for an unseen lineage under LOCO.</li>
          <li>Scalers, expression gene selection, single-gene OLS coefficients and lineage means are fit only on training folds.</li>
        </ul>
      </div>
      <div class="card">
        <h3 style="margin:0 0 6px;font-size:15px">Cohort & audit</h3>
        <div id="auditBox" class="small"></div>
        <h3 style="margin:12px 0 6px;font-size:15px">Public data sources (zero authentication)</h3>
        <div id="sourcesBox" class="small"></div>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <h3 style="margin:0 0 6px;font-size:15px">Reproducibility</h3>
      <p class="small" style="margin:0 0 6px">Aggregate results are embedded from <code>results/oncology_eval_results.json</code> (built by <code>src/evaluate_oncology.py</code> from <code>data/build_gdsc_dataset.py</code>). No network request is made by this page.</p>
      <pre id="jsonPreview"></pre>
    </div>
  </section>

  <footer>
    <b>Clinical AI Under Pressure · Paper 08</b> · Pan-Cancer Drug Sensitivity (IC50) · Godfrey Prince · CC-BY-4.0 manuscript, MIT code.
    Cell-line results are not clinical validation; IC50 in vitro does not equal patient response. All source data are third-party public datasets (GDSC release 8.5, DepMap 24Q4 Public) and are not redistributed.
  </footer>
</div>
<div class="tooltip" id="tooltip"></div>
<script>
const DATA = __DATA_JSON__;
const MODELS = DATA.models;
const ORDER = DATA.order;
const DRUGS = DATA.drugs;
const NS = "http://www.w3.org/2000/svg";
const $ = (s) => document.querySelector(s);
const fmt = (x, d=2) => (x === null || x === undefined || Number.isNaN(+x)) ? "—" : (+x).toFixed(d);
const COL = {teal:"var(--teal)", amber:"var(--amber)", blue:"var(--blue)", coral:"var(--coral)", purple:"var(--purple)", gray:"var(--gray)", green:"var(--green)"};
const MODEL_COLOR = {
  "Single-Mutation Biomarker":"var(--amber)",
  "Multi-Driver Mutation Panel":"var(--purple)",
  "Multi-Gene Transcriptomic ML":"var(--teal)",
  "Combined Expression + Mutations":"var(--blue)",
  "Tissue-Mean Only":"var(--gray)"
};
const tip = $("#tooltip");
function showTip(ev, html) { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
function hideTip() { tip.style.display = "none"; }
function svg(tag, attrs, text) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; }

/* ---------------- header + KPIs ---------------- */
const c = DATA.cohort, s = DATA.summary;
$("#subtitle").textContent = `A retrospective benchmark of ${c.n_cell_lines} GDSC/DepMap cancer cell lines across ${c.n_lineages} cancer lineages and ${c.n_drugs} drugs (13 targeted, 7 cytotoxic), comparing four matched predictors under random 5-fold CV and leave-one-cancer-type-out validation.`;
const tm = s.tissue_mean_random_cv;
const kpis = [
  ["teal", c.n_cell_lines.toLocaleString(), "cell lines · " + c.n_response_rows.toLocaleString() + " drug responses"],
  ["", c.n_lineages, "cancer lineages (≥15 in cohort)"],
  ["", c.n_drugs, "drugs · 13 targeted + 7 cytotoxic"],
  ["amber", fmt(s.mean_pearson_r_by_regime_model.random["Multi-Gene Transcriptomic ML"]), "Multi-gene mean r · Random CV"],
  ["coral", fmt(s.lineage_transfer_tax["Multi-Gene Transcriptomic ML"].mean_loco_minus_random), "mean lineage-transfer tax (LOCO − Random) · Multi-gene"],
  ["", fmt(tm.mean_tissue_mean_r), "Tissue-mean-only mean r · Random CV"],
  ["", s.wins.multigene_vs_single_loco.n_multigene_beats_ci_excludes_0 + " / 20", "drugs where multi-gene beats single mutation (LOCO CI > 0)"]
];
for (const [cls, big, lbl] of kpis) {
  const d = document.createElement("div"); d.className = "kpi " + cls;
  d.innerHTML = `<div class="big">${big}</div><div class="lbl">${lbl}</div>`;
  $("#kpis").appendChild(d);
}

/* ---------------- Section 1: tax chart ---------------- */
let taxModel = "Multi-Gene Transcriptomic ML";
let taxMetric = "pearson_r";
const modelPills = $("#modelPills");
for (const m of MODELS) {
  const b = document.createElement("button"); b.className = "pill" + (m === taxModel ? " active" : ""); b.textContent = DATA.model_short[m];
  b.onclick = () => { taxModel = m; [...modelPills.children].forEach(x => x.classList.remove("active")); b.classList.add("active"); drawTax(); };
  modelPills.appendChild(b);
}
$("#classFilter").onchange = drawTax;
$("#metricSelect").onchange = () => { taxMetric = $("#metricSelect").value; drawTax(); };
function drawTax() {
  const host = $("#taxChart"); host.innerHTML = "";
  const clsFilter = $("#classFilter").value;
  const drugs = ORDER.filter(d => clsFilter === "All" || DRUGS[d].class === clsFilter);
  const W = 1140, rowH = 30, left = 150, right = 96, top = 26, plotW = W - left - right;
  const H = top + drugs.length * rowH + 30;
  const svgEl = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H});
  const isRmse = taxMetric === "rmse";
  const domain = isRmse ? [0, 4] : [-1, 1];
  const x = v => left + (Math.min(Math.max(v, domain[0]), domain[1]) - domain[0]) / (domain[1] - domain[0]) * plotW;
  // axis
  const ticks = isRmse ? [1.5, 2.0, 2.5, 3.0, 3.5] : [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8];
  for (const t of ticks) {
    svgEl.appendChild(svg("line", {x1:x(t), x2:x(t), y1:top-4, y2:H-24, stroke:"var(--line)", "stroke-width":1, "stroke-dasharray": t===0?"":"2 3"}));
    svgEl.appendChild(svg("text", {x:x(t), y:H-14, "text-anchor":"middle", "font-size":11, fill:"var(--muted)"}, t.toString()));
  }
  svgEl.appendChild(svg("text", {x:left+plotW/2, y:H-1, "text-anchor":"middle", "font-size":11, fill:"var(--muted)"}, "Out-of-fold " + ({pearson_r:"Pearson r", within_lineage_mean_r:"within-tissue mean r", r2:"R²", rmse:"RMSE", spearman_rho:"Spearman ρ"}[taxMetric])));
  drugs.forEach((drug, i) => {
    const y = top + i * rowH;
    const d = DRUGS[drug];
    const col = d.class === "Targeted" ? "var(--blue)" : "var(--coral)";
    if (i > 0 && drugs[i-1] && DRUGS[drugs[i-1]].class !== d.class) {
      svgEl.appendChild(svg("line", {x1:0, x2:W, y1:y-3, y2:y-3, stroke:"var(--line)", "stroke-width":1}));
    }
    svgEl.appendChild(svg("text", {x:left-8, y:y+14, "text-anchor":"end", "font-size":12, fill:col, "font-weight":600}, drug));
    const rnd = d.random[taxModel], lo = d.loco[taxModel];
    // random bar
    const yr = y + 4, yl = y + 15, bh = 9;
    const xr0 = x(isRmse ? domain[0] : 0);
    const xr = x(rnd[taxMetric]), xl = x(lo[taxMetric]);
    svgEl.appendChild(svg("rect", {x: Math.min(xr0, xr), y: yr, width: Math.abs(xr - xr0), height: bh, fill: MODEL_COLOR[taxModel], opacity: 0.35}));
    svgEl.appendChild(svg("rect", {x: Math.min(xr0, xl), y: yl, width: Math.abs(xl - xr0), height: bh, fill: MODEL_COLOR[taxModel], opacity: 0.95}));
    // CIs as whiskers (text concise in tooltip)
    const hover = svg("rect", {x:0, y:y, width:W, height:rowH, fill:"transparent"});
    hover.addEventListener("mousemove", ev => showTip(ev, `<b>${drug}</b> · ${taxModel}<br>Random: r=${fmt(rnd.pearson_r)} [${fmt(rnd.pearson_r_ci95[0])}, ${fmt(rnd.pearson_r_ci95[1])}]<br>LOCO: r=${fmt(lo.pearson_r)} [${fmt(lo.pearson_r_ci95[0])}, ${fmt(lo.pearson_r_ci95[1])}]<br>Within-tissue r: Random ${fmt(rnd.within_lineage_mean_r)} · LOCO ${fmt(lo.within_lineage_mean_r)}<br>R² Random ${fmt(rnd.r2)} · LOCO ${fmt(lo.r2)} · RMSE Random ${fmt(rnd.rmse)} · LOCO ${fmt(lo.rmse)}`));
    hover.addEventListener("mouseleave", hideTip);
    svgEl.appendChild(hover);
    svgEl.appendChild(svg("text", {x:W-right+6, y:yr+8, "font-size":11, fill:"var(--muted)"}, fmt(rnd[taxMetric], isRmse?2:2)));
    svgEl.appendChild(svg("text", {x:W-right+6, y:yl+8, "font-size":11, fill:"var(--ink)", "font-weight":700}, fmt(lo[taxMetric], isRmse?2:2)));
  });
  // legend text
  svgEl.appendChild(svg("text", {x:left, y:13, "font-size":11, fill:"var(--muted)"}, "faint bar = Random CV · solid bar = LOCO"));
  host.appendChild(svgEl);
}

/* ---------------- Section 2: paired Δr forest ---------------- */
function drawPaired() {
  const host = $("#pairedChart"); host.innerHTML = "";
  const W = 1160, rowH = 32, left = 160, right = 190, top = 26, plotW = W - left - right;
  const H = top + ORDER.length * rowH + 26;
  const svgEl = svg("svg", {viewBox: `0 0 ${W} ${H}`, width: W, height: H});
  const dom = [-0.5, 1.5];
  const x = v => left + (Math.min(Math.max(v, dom[0]), dom[1]) - dom[0]) / (dom[1] - dom[0]) * plotW;
  for (const t of [-0.4, 0, 0.4, 0.8, 1.2]) {
    svgEl.appendChild(svg("line", {x1:x(t), x2:x(t), y1:top-4, y2:H-22, stroke:"var(--line)", "stroke-width":1, "stroke-dasharray": t===0?"":"2 3"}));
    svgEl.appendChild(svg("text", {x:x(t), y:H-7, "text-anchor":"middle", "font-size":11, fill:"var(--muted)"}, t.toString()));
  }
  ORDER.forEach((drug, i) => {
    const y = top + i * rowH + rowH/2;
    const d = DRUGS[drug];
    const p = d.paired.multigene_minus_single.loco;
    const lo = p.ci95[0], hi = p.ci95[1], delta = p.point_delta;
    const col = (lo !== null && lo > 0) ? "var(--teal)" : ((hi !== null && hi < 0) ? "var(--coral)" : "var(--gray)");
    const clsCol = d.class === "Targeted" ? "var(--blue)" : "var(--coral)";
    if (i > 0 && DRUGS[ORDER[i-1]].class !== d.class) svgEl.appendChild(svg("line", {x1:0, x2:W, y1:y-rowH/2, y2:y-rowH/2, stroke:"var(--line)", "stroke-width":1}));
    svgEl.appendChild(svg("text", {x:left-10, y:y+4, "text-anchor":"end", "font-size":12, fill:clsCol, "font-weight":600}, drug));
    svgEl.appendChild(svg("line", {x1:x(lo), x2:x(hi), y1:y, y2:y, stroke:col, "stroke-width":2.2}));
    svgEl.appendChild(svg("circle", {cx:x(delta), cy:y, r:4.5, fill:col, stroke:"var(--panel)", "stroke-width":1}));
    svgEl.appendChild(svg("text", {x:W-right+8, y:y+4, "font-size":11, fill:col, "font-weight":700}, `${delta>=0?"+":""}${fmt(delta)}  [${fmt(lo)}, ${fmt(hi)}]`));
    const rs = d.loco["Single-Mutation Biomarker"].pearson_r, rm = d.loco["Multi-Gene Transcriptomic ML"].pearson_r;
    const hover = svg("rect", {x:0, y:y-rowH/2, width:W, height:rowH, fill:"transparent"});
    hover.addEventListener("mousemove", ev => showTip(ev, `<b>${drug}</b><br>LOCO single mutation r=${fmt(rs)} (${d.biomarker})<br>LOCO multi-gene r=${fmt(rm)}<br>Δr=${fmt(delta)} · 95% CI [${fmt(lo)}, ${fmt(hi)}]`));
    hover.addEventListener("mouseleave", hideTip);
    svgEl.appendChild(hover);
  });
  host.appendChild(svgEl);
}

/* ---------------- Section 3: scatter + lineage ---------------- */
let scatterRegime = "random";
const regimePills = $("#regimePills");
for (const [key, lab] of [["random","Random CV"],["loco","LOCO"]]) {
  const b = document.createElement("button"); b.className = "pill" + (key === scatterRegime ? " active amber" : ""); b.textContent = lab;
  b.onclick = () => { scatterRegime = key; [...regimePills.children].forEach(x => { x.classList.remove("active","amber"); }); b.classList.add("active","amber"); drawScatter(); };
  regimePills.appendChild(b);
}
function drawScatter() {
  const host = $("#scatterChart"); host.innerHTML = "";
  const W = 560, H = 470, pad = {l:56, r:18, t:26, b:46};
  const pw = W-pad.l-pad.r, ph = H-pad.t-pad.b;
  const xmin=-0.6, xmax=1.0, ymin=-0.65, ymax=0.95;
  const x = v => pad.l + (v-xmin)/(xmax-xmin)*pw;
  const y = v => pad.t + (ymax-v)/(ymax-ymin)*ph;
  const svgEl = svg("svg", {viewBox:`0 0 ${W} ${H}`, width:W, height:H});
  svgEl.appendChild(svg("rect", {x:pad.l, y:pad.t, width:pw, height:ph, fill:"none", stroke:"var(--line)"}));
  for (const t of [-0.4,-0.2,0,0.2,0.4,0.6,0.8]) {
    svgEl.appendChild(svg("line", {x1:x(t), x2:x(t), y1:pad.t, y2:pad.t+ph, stroke:"var(--line)", "stroke-width":1}));
    svgEl.appendChild(svg("text", {x:x(t), y:H-24, "text-anchor":"middle", "font-size":11, fill:"var(--muted)"}, t.toString()));
  }
  for (const t of [0,0.2,0.4,0.6,0.8]) {
    svgEl.appendChild(svg("line", {x1:pad.l, x2:pad.l+pw, y1:y(t), y2:y(t), stroke:"var(--line)", "stroke-width":1}));
    svgEl.appendChild(svg("text", {x:pad.l-8, y:y(t)+4, "text-anchor":"end", "font-size":11, fill:"var(--muted)"}, t.toString()));
  }
  svgEl.appendChild(svg("line", {x1:x(-0.6), y1:y(-0.6), x2:x(1.0), y2:y(1.0), stroke:"var(--muted)", "stroke-width":1.4, "stroke-dasharray":"5 4"}));
  svgEl.appendChild(svg("text", {x:pad.l+pw/2, y:H-6, "text-anchor":"middle", "font-size":12, fill:"var(--muted)"}, "Within-tissue mean Pearson r"));
  const yl = svg("text", {x:14, y:pad.t+ph/2, "text-anchor":"middle", "font-size":12, fill:"var(--muted)", transform:`rotate(-90 14 ${pad.t+ph/2})`}, "Global pan-cancer Pearson r");
  svgEl.appendChild(yl);
  const shapes = {"Single-Mutation Biomarker":"M -5,5 L 0,-5 L 5,5 Z", "Multi-Driver Mutation Panel":"M -4,-4 h 8 v 8 h -8 Z", "Multi-Gene Transcriptomic ML":null, "Combined Expression + Mutations":"M 0,-6 L 6,5 L -6,5 Z"};
  for (const m of MODELS) {
    for (const drug of ORDER) {
      const d = DRUGS[drug];
      const rg = d[scatterRegime][m].pearson_r, rw = d[scatterRegime][m].within_lineage_mean_r;
      if (rg === null || rw === null) continue;
      const clsCol = d.class === "Targeted" ? "var(--blue)" : "var(--coral)";
      let node;
      if (shapes[m]) node = svg("path", {d: shapes[m], transform:`translate(${x(rw)},${y(rg)})`, fill:clsCol, opacity:0.78, stroke:"var(--panel)", "stroke-width":0.6});
      else node = svg("circle", {cx:x(rw), cy:y(rg), r:4.2, fill:clsCol, opacity:0.82, stroke:"var(--panel)", "stroke-width":0.6});
      node.style.cursor = "pointer";
      node.addEventListener("mousemove", ev => showTip(ev, `<b>${drug}</b> · ${DATA.model_short[m]}<br>Global r=${fmt(rg)} · within-tissue r=${fmt(rw)}<br>gap=${fmt(rg-rw)} · ${d.class}`));
      node.addEventListener("mouseleave", hideTip);
      svgEl.appendChild(node);
    }
  }
  if (scatterRegime === "random") {
    // tissue mean star: mean across drugs
    let gs = 0, ws = 0, n = 0;
    for (const drug of ORDER) { const t = DRUGS[drug].random["Tissue-Mean Only"]; if (t.pearson_r !== null) { gs += t.pearson_r; ws += t.within_lineage_mean_r; n++; } }
    gs/=n; ws/=n;
    const star = svg("path", {d: "M 0,-10 L 3,-3 L 10,-3 L 4,2 L 6,9 L 0,5 L -6,9 L -4,2 L -10,-3 L -3,-3 Z", transform:`translate(${x(ws)},${y(gs)})`, fill:"var(--gray)", stroke:"var(--panel)", "stroke-width":0.8});
    svgEl.appendChild(star);
    svgEl.appendChild(svg("text", {x:x(ws)+12, y:y(gs)-8, "font-size":11, fill:"var(--gray)"}, `Tissue mean only (global ${fmt(gs)}, within ${fmt(ws)})`));
  }
  host.appendChild(svgEl);
}
$("#markerLegend").textContent = "diamond = single mutation · square = mutation panel · circle = multi-gene RNA · triangle = combined · blue = targeted · coral = cytotoxic";
function drawLineage() {
  const host = $("#lineageChart"); host.innerHTML = "";
  const rows = DATA.lineage_profile;
  const W = 560, rowH = 25, left = 156, right = 58, top = 16, ph = rows.length * rowH, H = top + ph + 28;
  const pw = W-left-right;
  const lo = -2.2, hi = 5.0;
  const x = v => left + (v-lo)/(hi-lo)*pw;
  const svgEl = svg("svg", {viewBox:`0 0 ${W} ${H}`, width:W, height:H});
  for (const t of [-2,0,2,4]) {
    svgEl.appendChild(svg("line", {x1:x(t), x2:x(t), y1:top, y2:top+ph, stroke:"var(--line)", "stroke-width":1, "stroke-dasharray": t===0?"":"2 3"}));
    svgEl.appendChild(svg("text", {x:x(t), y:H-8, "text-anchor":"middle", "font-size":10, fill:"var(--muted)"}, t.toString()));
  }
  rows.forEach((r, i) => {
    const y = top + i*rowH;
    const col = r.heme ? "var(--purple)" : "var(--teal)";
    const x0 = x(0), xm = x(r.mean);
    svgEl.appendChild(svg("rect", {x: Math.min(x0,xm), y: y+4, width: Math.abs(xm-x0), height: rowH-9, fill: col, opacity: r.heme?0.95:0.6}));
    svgEl.appendChild(svg("line", {x1:x(r.ci_lo), x2:x(r.ci_hi), y1:y+rowH/2-1, y2:y+rowH/2-1, stroke:"var(--ink)", "stroke-width":1}));
    svgEl.appendChild(svg("text", {x:left-6, y:y+16, "text-anchor":"end", "font-size":10.5, fill:col, "font-weight":r.heme?700:500}, `${r.lineage} (n=${r.n_lines})`));
    svgEl.appendChild(svg("text", {x:W-4, y:y+16, "text-anchor":"end", "font-size":10, fill:"var(--muted)"}, fmt(r.mean,1)));
  });
  host.appendChild(svgEl);
}

/* ---------------- Section 4: table ---------------- */
const cols = [
  {key:"drug", label:"Drug", get:d=>d.drug, text:true},
  {key:"class", label:"Class", get:d=>d.class, text:true},
  {key:"bm", label:"Biomarker", get:d=>d.biomarker, text:true},
  {key:"n", label:"n", get:d=>d.n_lines, text:false},
  {key:"rs_rand", label:"Single r Random", get:d=>d.random["Single-Mutation Biomarker"].pearson_r},
  {key:"rs_loco", label:"Single r LOCO", get:d=>d.loco["Single-Mutation Biomarker"].pearson_r},
  {key:"rm_rand", label:"Multi-gene r Random", get:d=>d.random["Multi-Gene Transcriptomic ML"].pearson_r},
  {key:"rm_loco", label:"Multi-gene r LOCO", get:d=>d.loco["Multi-Gene Transcriptomic ML"].pearson_r},
  {key:"rc_loco", label:"Combined r LOCO", get:d=>d.loco["Combined Expression + Mutations"].pearson_r},
  {key:"within_rand", label:"Multi-gene within Random", get:d=>d.random["Multi-Gene Transcriptomic ML"].within_lineage_mean_r},
  {key:"within_loco", label:"Multi-gene within LOCO", get:d=>d.loco["Multi-Gene Transcriptomic ML"].within_lineage_mean_r},
  {key:"tax", label:"Tax (LOCO−Random)", get:d=>d.paired.loco_minus_random["Multi-Gene Transcriptomic ML"].point_delta},
  {key:"delta", label:"Δr LOCO (Multi−Single)", get:d=>d.paired.multigene_minus_single.loco.point_delta},
  {key:"delta_ci", label:"Δr 95% CI", get:d=>d.paired.multigene_minus_single.loco.ci95, sort:false},
  {key:"r2_loco", label:"Multi-gene R² LOCO", get:d=>d.loco["Multi-Gene Transcriptomic ML"].r2},
  {key:"rmse_loco", label:"Multi-gene RMSE LOCO", get:d=>d.loco["Multi-Gene Transcriptomic ML"].rmse}
];
let sortCol = "delta", sortDir = -1;
const selectedDrugs = ORDER.map(drug => ({drug, ...DRUGS[drug]}));
function renderTable() {
  const q = $("#searchBox").value.trim().toLowerCase();
  const cf = $("#tableClass").value;
  let rows = selectedDrugs.filter(d => (cf === "All" || d.class === cf) && (!q || [d.drug,d.class,d.biomarker,d.target].join(" ").toLowerCase().includes(q)));
  const col = cols.find(c => c.key === sortCol);
  if (col && col.sort !== false) rows = rows.slice().sort((a,b) => {
    let va = col.get(a), vb = col.get(b);
    if (typeof va === "string") return sortDir * va.localeCompare(vb);
    va = va === null ? -Infinity : va; vb = vb === null ? -Infinity : vb;
    return sortDir * (va - vb);
  });
  const thead = $("#mainTable thead"); thead.innerHTML = "";
  const trh = document.createElement("tr");
  for (const c of cols) {
    const th = document.createElement("th"); th.textContent = c.label + (c.key === sortCol ? (sortDir > 0 ? " ▲" : " ▼") : "");
    if (c.sort !== false) th.onclick = () => { if (sortCol === c.key) sortDir *= -1; else { sortCol = c.key; sortDir = c.text ? 1 : -1; } renderTable(); };
    trh.appendChild(th);
  }
  thead.appendChild(trh);
  const tbody = $("#mainTable tbody"); tbody.innerHTML = "";
  for (const d of rows) {
    const tr = document.createElement("tr");
    for (const c of cols) {
      const td = document.createElement("td");
      const v = c.get(d);
      if (c.key === "drug") td.innerHTML = `<b>${d.drug}</b>`;
      else if (c.key === "class") td.innerHTML = `<span class="badge ${d.class==="Targeted"?"t-targeted":"t-cytotoxic"}">${d.class}</span>`;
      else if (c.key === "bm") td.textContent = d.biomarker;
      else if (c.key === "delta_ci") td.textContent = `[${fmt(v[0])}, ${fmt(v[1])}]`;
      else if (c.key === "delta") td.innerHTML = `<span class="${v>0?"pos":(v<0?"neg":"neutral")}">${v>=0?"+":""}${fmt(v)}</span>`;
      else if (c.key === "tax") td.innerHTML = `<span class="${v<0?"neg":"pos"}">${v>=0?"+":""}${fmt(v)}</span>`;
      else if (c.key === "n") td.textContent = v;
      else td.textContent = fmt(v, c.key.startsWith("rmse") ? 2 : 3);
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  $("#rowCount").textContent = `${rows.length} of ${ORDER.length} drugs`;
}
$("#searchBox").addEventListener("input", renderTable);
$("#tableClass").addEventListener("change", renderTable);

/* ---------------- audit box ---------------- */
const a = DATA.audit;
$("#auditBox").innerHTML = `
  <div><b>Cohort:</b> ${c.n_cell_lines} cell lines · ${c.n_lineages} lineages · ${c.n_drugs} drugs · ${c.n_response_rows.toLocaleString()} drug-response rows</div>
  <div><b>Features:</b> ${a.n_expression_genes.toLocaleString()} protein-coding genes (RNA-seq log2(TPM+1)) · ${a.n_mutation_panel_genes} curated cancer driver genes (binary)</div>
  <div><b>Audit checks:</b> ${Object.values(a.checks).filter(Boolean).length}/${Object.keys(a.checks).length} passed ${a.all_checks_passed ? "✓" : "✗"}</div>
  <div><b>Lineages:</b> ${Object.entries(a.lineages).map(([k,v]) => `${k} (${v})`).join(" · ")}</div>
  <div><b>Top mutated driver genes:</b> ${Object.entries(a.top_genes).slice(0,12).map(([k,v]) => `${k} (${v})`).join(", ")}</div>
`;
const srcRows = Object.entries(a.sources).map(([name, v]) => `<div>${name}: <code>${v.sha256.slice(0,16)}…</code> · ${(v.bytes/1048576).toFixed(1)} MB · ${v.auth_required ? "auth" : "no auth"}</div>`).join("");
$("#sourcesBox").innerHTML = srcRows;
$("#jsonPreview").textContent = JSON.stringify({study: DATA.study, seed: DATA.seed, cohort: DATA.cohort, model_means: s.mean_pearson_r_by_regime_model, within_means: s.mean_within_lineage_r_by_regime_model, tissue_mean: s.tissue_mean_random_cv, lineage_transfer_tax: s.lineage_transfer_tax, multigene_vs_single: s.wins}, null, 2);

/* ---------------- draw all ---------------- */
drawTax();
drawPaired();
drawScatter();
drawLineage();
renderTable();
</script>
</body>
</html>
"""

html = HTML.replace("__DATA_JSON__", DATA_JSON)
out = ROOT / "figures" / "p8_oncology_ic50_dashboard.html"
out.write_text(html)
print(f"wrote {out} ({out.stat().st_size/1024:.1f} KB)")
