#!/usr/bin/env python3
"""Build the Project 08 GDSC + DepMap pan-cancer drug-sensitivity cohort.

Data sources (all public, zero authentication):
  * Sanger GDSC release 8.5 fitted dose-response (LN_IC50), Cell_Lines_Details,
    screened_compounds_rel_8.5.csv:
      https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/
  * DepMap 24Q4 Public (figshare article 27993248):
      Model.csv, OmicsExpressionProteinCodingGenesTPMLogp1.csv,
      OmicsSomaticMutations.csv

Outputs
  data/processed/p8_drug_response.csv.gz
  data/processed/p8_expression.npz
  data/processed/p8_mutations.npz
  data/processed/p8_models.csv
  data/processed/p8_drugs.csv
  results/gdsc_audit.json

Run:
  python3 data/build_gdsc_dataset.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
for d in (RAW, PROC, RESULTS):
    d.mkdir(parents=True, exist_ok=True)

CFG = json.loads((ROOT / "configs" / "oncology_config.json").read_text())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha: str | None = None, expected_bytes: int | None = None) -> dict:
    """Download without any credentials and verify size + SHA-256."""
    if dest.exists() and dest.stat().st_size > 0:
        if expected_bytes is not None and dest.stat().st_size != expected_bytes:
            pass
        elif expected_sha:
            got = sha256_file(dest)
            if got == expected_sha:
                return {"path": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size,
                        "sha256": got, "reused": True}
    print(f"[download] {url} -> {dest.name}", flush=True)
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "project-08-oncology/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=900) as r, tmp.open("wb") as fh:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    got = sha256_file(dest)
    if expected_sha and got != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: {got} != {expected_sha}")
    if expected_bytes and dest.stat().st_size != expected_bytes:
        raise RuntimeError(f"Size mismatch for {dest.name}: {dest.stat().st_size} != {expected_bytes}")
    return {"path": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size,
            "sha256": got, "reused": False}


def main() -> None:
    t0 = time.time()
    sources: dict[str, dict] = {}
    base = CFG["data_sources"]["gdsc_base_url"]
    for fname, spec in CFG["data_sources"]["gdsc_files"].items():
        dest = RAW / fname
        sources[fname] = download(base + fname, dest, spec.get("sha256"), spec.get("bytes"))
        sources[fname]["url"] = base + fname
        sources[fname]["auth_required"] = False
    for fname, spec in CFG["data_sources"]["depmap_files"].items():
        dest = RAW / ("DepMap_README.txt" if fname == "README.txt" else fname)
        url = f"https://ndownloader.figshare.com/files/{spec['figshare_file_id']}"
        sources[fname] = download(url, dest, spec.get("sha256") or None, spec.get("bytes"))
        sources[fname]["url"] = url
        sources[fname]["auth_required"] = False

    # ---------------------------------------------------------------- models
    models = pd.read_csv(RAW / "Model.csv", low_memory=False)
    models["COSMICID_INT"] = pd.to_numeric(models["COSMICID"], errors="coerce")
    print(f"[models] DepMap Model.csv rows={len(models)}", flush=True)

    # ---------------------------------------------------------- GDSC response
    gdsc_frames = []
    gdsc_raw_counts = {}
    for fname in ["GDSC1_fitted_dose_response_27Oct23.xlsx", "GDSC2_fitted_dose_response_27Oct23.xlsx"]:
        pq = RAW / fname.replace(".xlsx", ".parquet")
        if pq.exists():
            df = pd.read_parquet(pq)
        else:
            df = pd.read_excel(RAW / fname, engine="openpyxl")
            df.to_parquet(pq, index=False)
        gdsc_raw_counts[fname] = {"rows": int(len(df)), "cell_lines": int(df.COSMIC_ID.nunique()),
                                  "drugs": int(df.DRUG_NAME.nunique())}
        if fname.startswith("GDSC2"):
            gdsc_frames.append(df)
    gdsc2 = gdsc_frames[0]
    print(f"[gdsc] GDSC2 rows={len(gdsc2)}", flush=True)

    selected = CFG["drugs"]
    sel_map = {(d["drug"], int(d["gdsc2_drug_id"])) for d in selected}
    g = gdsc2[gdsc2.apply(lambda r: (r["DRUG_NAME"], int(r["DRUG_ID"])) in sel_map, axis=1)].copy()
    g["COSMIC_ID"] = pd.to_numeric(g["COSMIC_ID"], errors="coerce").astype("Int64")
    g["DRUG_ID"] = g["DRUG_ID"].astype(int)
    print(f"[gdsc] selected 20 drugs raw rows={len(g)}", flush=True)

    # strict matching by canonical COSMIC_ID first, then SangerModelID
    m_cos = (models.dropna(subset=["COSMICID_INT"])
             .drop_duplicates("COSMICID_INT").set_index(models.dropna(subset=["COSMICID_INT"])["COSMICID_INT"].astype(int))["ModelID"].to_dict())
    m_san = (models.dropna(subset=["SangerModelID"])
             .drop_duplicates("SangerModelID").set_index("SangerModelID")["ModelID"].to_dict())
    g["ModelID"] = g["COSMIC_ID"].astype("Int64").map(m_cos)
    matched_by = pd.Series(index=g.index, dtype="object")
    matched_by[g["ModelID"].notna()] = "COSMICID"
    miss = g["ModelID"].isna()
    g.loc[miss, "ModelID"] = g.loc[miss, "SANGER_MODEL_ID"].map(m_san)
    matched_by[miss & g["ModelID"].notna()] = "SangerModelID"
    g["matched_by"] = matched_by
    unmatched = g[g["ModelID"].isna()]
    g = g[g["ModelID"].notna()].copy()
    print(f"[match] matched rows={len(g)} unmatched={len(unmatched)} "
          f"(cosmic={int((g.matched_by=='COSMICID').sum())}, sanger={int((g.matched_by=='SangerModelID').sum())})", flush=True)

    # duplicate cell line per drug: aggregate median LN_IC50 by (drug, ModelID)
    g = g.sort_values(["DRUG_NAME", "ModelID", "LN_IC50"])
    dup_before = int(g.duplicated(["DRUG_NAME", "ModelID"]).sum())
    dup_examples = (g[g.duplicated(["DRUG_NAME", "ModelID"], keep=False)]
                    [["DRUG_NAME", "ModelID", "COSMIC_ID", "CELL_LINE_NAME", "LN_IC50"]]
                    .head(10).to_dict("records"))
    agg = (g.groupby(["DRUG_NAME", "ModelID"], as_index=False)
             .agg(LN_IC50=("LN_IC50", "median"), AUC=("AUC", "median"),
                  Z_SCORE=("Z_SCORE", "median"), COSMIC_ID=("COSMIC_ID", "first"),
                  CELL_LINE_NAME=("CELL_LINE_NAME", "first"),
                  SANGER_MODEL_ID=("SANGER_MODEL_ID", "first"),
                  TCGA_DESC=("TCGA_DESC", "first"), DRUG_ID=("DRUG_ID", "first"),
                  PUTATIVE_TARGET=("PUTATIVE_TARGET", "first"),
                  PATHWAY_NAME=("PATHWAY_NAME", "first")))
    print(f"[dedup] duplicate (drug,ModelID) rows={dup_before}; unique rows={len(agg)}", flush=True)

    # ------------------------------------------------------------- expression
    expr_meta = {}
    all_model_ids = set(agg["ModelID"])
    top_var_n = int(CFG["top_variable_genes"])
    expr_ids: set[str] = set()
    gene_names: list[str] = []
    rows: list[tuple[str, np.ndarray]] = []
    with open(RAW / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", "r", newline="") as fh:
        header = next(fh).rstrip("\n").split(",")
        raw_genes = [h.strip() for h in header[1:]]
        seen = {}
        keep_idx = []
        for j, gn in enumerate(raw_genes):
            sym = re.sub(r"\s*\(\d+\)$", "", gn).strip()
            if sym not in seen:
                seen[sym] = j
                gene_names.append(sym)
                keep_idx.append(j)
        keep_idx_arr = np.array(keep_idx, dtype=int)
        expr_meta["raw_gene_columns"] = len(raw_genes)
        expr_meta["unique_gene_symbols"] = len(gene_names)
        expr_meta["duplicate_symbols_removed"] = len(raw_genes) - len(keep_idx)
        for line in fh:
            i = line.find(",")
            if i < 0:
                continue
            mid = line[:i].strip().strip('"')
            if mid not in all_model_ids:
                continue
            vals = np.fromstring(line[i + 1:], sep=",", dtype=np.float32)
            if vals.shape[0] != len(raw_genes):
                # fallback parser for quoted/malformed lines
                vals = pd.to_numeric(pd.Series(line[i + 1:].rstrip("\n").split(",")), errors="coerce").to_numpy(dtype=np.float32)
            rows.append((mid, vals[keep_idx_arr]))
            expr_ids.add(mid)
    expr_models = [r[0] for r in rows]
    X_expr = np.vstack([r[1] for r in rows]).astype(np.float32)
    order = np.argsort(expr_models)
    expr_models = [expr_models[k] for k in order]
    X_expr = X_expr[order]
    print(f"[expr] matched models={len(expr_models)} genes={len(gene_names)} shape={X_expr.shape}", flush=True)

    # -------------------------------------------------------------- mutations
    cohort_candidates = all_model_ids & set(expr_models)
    mut_frames = []
    mut_models_with_rows: set[str] = set()
    panel_genes: set[str] = set()
    mut_header_cols = ["ModelID", "HugoSymbol", "VariantType", "DNAChange", "ProteinChange",
                       "MolecularConsequence", "VepImpact", "Hotspot", "LikelyLoF",
                       "OncogeneHighImpact", "TumorSuppressorHighImpact"]
    for ch in pd.read_csv(RAW / "OmicsSomaticMutations.csv", usecols=mut_header_cols,
                          chunksize=300000, low_memory=False):
        mut_models_with_rows.update(ch["ModelID"].dropna().unique())
        # data-driven curated cancer driver gene set: DepMap oncogene/TSG high-impact annotations
        panel_genes.update(ch.loc[ch["OncogeneHighImpact"].astype(bool), "HugoSymbol"].dropna().unique())
        panel_genes.update(ch.loc[ch["TumorSuppressorHighImpact"].astype(bool), "HugoSymbol"].dropna().unique())
        sub = ch[ch["ModelID"].isin(cohort_candidates)]
        if len(sub):
            mut_frames.append(sub)
    panel_genes.update(CFG["biomarker_genes"])
    panel_genes = sorted(panel_genes)
    print(f"[mut] models with mutation rows={len(mut_models_with_rows)}; panel genes={len(panel_genes)}", flush=True)

    cohort_models = sorted(cohort_candidates & mut_models_with_rows)
    mut = pd.concat(mut_frames, ignore_index=True)
    mut = mut[mut["ModelID"].isin(cohort_models)]
    for c in ["Hotspot", "LikelyLoF", "OncogeneHighImpact", "TumorSuppressorHighImpact"]:
        mut[c] = mut[c].astype(bool)
    mut["driver"] = mut["Hotspot"] | mut["LikelyLoF"] | mut["OncogeneHighImpact"] | mut["TumorSuppressorHighImpact"]
    mut_driver = mut[mut["driver"] & mut["HugoSymbol"].isin(panel_genes)]
    prev = (mut_driver.groupby("HugoSymbol")["ModelID"].nunique()
            .reindex(panel_genes, fill_value=0).sort_values(ascending=False))
    print(f"[mut] cohort models with profiling={len(cohort_models)}; driver rows={len(mut_driver)}; "
          f"genes altered={(prev>0).sum()}", flush=True)

    # lineage filter: >=15 cell lines in the matched cohort
    lin = models.set_index("ModelID")["OncotreeLineage"]
    cohort_lin = pd.Series({m: lin.get(m) for m in cohort_models})
    lin_counts_all = cohort_lin.value_counts()
    keep_lineages = sorted(lin_counts_all[lin_counts_all >= int(CFG["min_lineage_n"])].index.tolist())
    cohort_models = sorted([m for m in cohort_models if cohort_lin.get(m) in keep_lineages])
    lin_counts_keep = cohort_lin[cohort_lin.isin(keep_lineages)].value_counts().sort_index()
    print(f"[lineage] pre-filter lineages={len(lin_counts_all)}; kept={len(keep_lineages)}; "
          f"cohort lines={len(cohort_models)}", flush=True)

    # build mutation binary matrix
    gene_to_idx = {gname: i for i, gname in enumerate(panel_genes)}
    mid_to_idx = {m: i for i, m in enumerate(cohort_models)}
    X_mut = np.zeros((len(cohort_models), len(panel_genes)), dtype=np.uint8)
    dm = mut_driver[mut_driver["ModelID"].isin(mid_to_idx) & mut_driver["HugoSymbol"].isin(gene_to_idx)]
    for mid, gname in dm[["ModelID", "HugoSymbol"]].drop_duplicates().itertuples(index=False):
        X_mut[mid_to_idx[mid], gene_to_idx[gname]] = 1
    print(f"[mut] binary matrix shape={X_mut.shape} prevalence mean={X_mut.mean():.4f}", flush=True)

    # expression subset to cohort
    e_idx = {m: i for i, m in enumerate(expr_models)}
    X_expr_cohort = np.vstack([X_expr[e_idx[m]] for m in cohort_models]).astype(np.float32)
    assert np.isfinite(X_expr_cohort).all()

    # drug response subset to cohort
    resp = agg[agg["ModelID"].isin(cohort_models)].copy()
    resp["lineage"] = resp["ModelID"].map(lin)
    resp = resp[resp["lineage"].isin(keep_lineages)]
    resp = resp.rename(columns={"DRUG_NAME": "drug", "LN_IC50": "ln_ic50", "Z_SCORE": "z_score",
                                "CELL_LINE_NAME": "cell_line_name",
                                "SANGER_MODEL_ID": "sanger_model_id",
                                "TCGA_DESC": "tcga_desc", "PUTATIVE_TARGET": "putative_target",
                                "PATHWAY_NAME": "pathway_name", "DRUG_ID": "drug_id"})
    resp["drug"] = pd.Categorical(resp["drug"], categories=[d["drug"] for d in selected], ordered=True)
    resp = resp.sort_values(["drug", "ModelID"]).reset_index(drop=True)
    assert resp.duplicated(["drug", "ModelID"]).sum() == 0
    assert np.isfinite(resp["ln_ic50"]).all()

    drug_rows = []
    drug_audit = {}
    drug_cfg = {d["drug"]: d for d in selected}
    for d in selected:
        sub = resp[resp["drug"] == d["drug"]]
        n_lines = int(sub["ModelID"].nunique())
        n_lin = int(sub["lineage"].nunique())
        bm = d["biomarker"]
        if bm == "BRCA1/2":
            bm_genes = ["BRCA1", "BRCA2"]
        else:
            bm_genes = [bm]
        bm_idx = [gene_to_idx[x] for x in bm_genes if x in gene_to_idx]
        sub_idx = [mid_to_idx[m] for m in sub["ModelID"]]
        carrier = int((X_mut[np.ix_(sub_idx, bm_idx)].max(axis=1) > 0).sum()) if bm_idx else 0
        drug_rows.append({
            "drug": d["drug"], "drug_id": int(d["gdsc2_drug_id"]), "class": d["class"],
            "target": d["target"], "pathway": sub["pathway_name"].iloc[0],
            "biomarker": bm, "biomarker_label": d["biomarker_label"],
            "biomarker_genes": ";".join(bm_genes), "biomarker_carriers": carrier,
            "biomarker_prevalence": round(carrier / n_lines, 4) if n_lines else None,
            "biomarker_rationale": d["biomarker_rationale"],
            "n_lines": n_lines, "n_lineages": n_lin,
            "ln_ic50_mean": round(float(sub["ln_ic50"].mean()), 4),
            "ln_ic50_sd": round(float(sub["ln_ic50"].std()), 4),
            "ln_ic50_min": round(float(sub["ln_ic50"].min()), 4),
            "ln_ic50_max": round(float(sub["ln_ic50"].max()), 4),
        })
        drug_audit[d["drug"]] = {
            "gdsc2_drug_id": int(d["gdsc2_drug_id"]), "class": d["class"], "target": d["target"],
            "biomarker": bm, "biomarker_genes": bm_genes, "biomarker_carriers": carrier,
            "biomarker_prevalence": round(carrier / n_lines, 4) if n_lines else None,
            "n_lines": n_lines, "n_lineages": n_lin,
            "duplicates": int(sub.duplicated("ModelID").sum()),
            "lineages": {k: int(v) for k, v in sub["lineage"].value_counts().sort_index().items()},
        }

    # ---------------------------------------------------------------- save
    resp_out = resp[["drug", "ModelID", "COSMIC_ID", "cell_line_name", "sanger_model_id",
                     "drug_id", "ln_ic50", "AUC", "z_score", "lineage", "tcga_desc",
                     "putative_target", "pathway_name"]].copy()
    resp_out = resp_out.rename(columns={"AUC": "auc"})
    resp_out.to_csv(PROC / "p8_drug_response.csv.gz", index=False, compression="gzip")
    np.savez_compressed(PROC / "p8_expression.npz", model_ids=np.array(cohort_models),
                        genes=np.array(gene_names), X=X_expr_cohort)
    np.savez_compressed(PROC / "p8_mutations.npz", model_ids=np.array(cohort_models),
                        genes=np.array(panel_genes), X=X_mut)
    meta_cols = [c for c in ["ModelID", "PatientID", "CellLineName", "StrippedCellLineName",
                             "OncotreeLineage", "OncotreePrimaryDisease", "OncotreeSubtype",
                             "OncotreeCode", "Sex", "Age", "PrimaryOrMetastasis",
                             "SangerModelID", "COSMICID", "DepmapModelType"] if c in models.columns]
    models[models["ModelID"].isin(cohort_models)][meta_cols].to_csv(PROC / "p8_models.csv", index=False)
    pd.DataFrame(drug_rows).to_csv(PROC / "p8_drugs.csv", index=False)

    # --------------------------------------------------------------- audit
    lineage_counts = {k: int(v) for k, v in resp.drop_duplicates("ModelID")["lineage"].value_counts().sort_index().items()}
    checks = {
        "all_drugs_ge_400_lines": all(v["n_lines"] >= int(CFG["min_drug_lines"]) for v in drug_audit.values()),
        "all_drugs_ge_10_lineages": all(v["n_lineages"] >= int(CFG["min_drug_lineages"]) for v in drug_audit.values()),
        "zero_duplicate_cell_lines_per_drug": all(v["duplicates"] == 0 for v in drug_audit.values()),
        "all_lineages_ge_15_lines": all(v >= int(CFG["min_lineage_n"]) for v in lineage_counts.values()),
        "paired_complete_rows": bool(len(resp) == sum(v["n_lines"] for v in drug_audit.values())),
        "expression_mutation_model_alignment": bool(set(cohort_models).issubset(set(expr_models)) and X_expr_cohort.shape[0] == len(cohort_models) and X_mut.shape[0] == len(cohort_models)),
        "zero_missing_ic50": bool(resp["ln_ic50"].notna().all()),
        "zero_missing_expression": bool(np.isfinite(X_expr_cohort).all()),
        "no_auth_used": all(not v.get("auth_required", True) for v in sources.values()),
        "n_drugs_20": len(selected) == 20,
        "targeted_13_cytotoxic_7": (sum(d["class"] == "Targeted" for d in selected) == 13 and
                                    sum(d["class"] == "Cytotoxic" for d in selected) == 7),
    }
    audit = {
        "study": CFG["study"],
        "author": CFG["author"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": CFG["seed"],
        "data_sources": sources,
        "depmap_release": CFG["data_sources"]["depmap_release"],
        "gdsc_release": CFG["data_sources"]["gdsc_release"],
        "raw_counts": {
            "depmap_models": int(len(models)),
            "gdsc": gdsc_raw_counts,
            "gdsc2_selected_drug_rows": int(len(gdsc2[gdsc2.apply(lambda r: (r['DRUG_NAME'], int(r['DRUG_ID'])) in sel_map, axis=1)])),
            "expression_gene_columns": expr_meta,
            "mutation_models_with_rows": int(len(mut_models_with_rows)),
            "mutation_panel_genes": int(len(panel_genes)),
        },
        "matching": {
            "gdsc_selected_rows_matched_to_depmap": int(len(g)),
            "gdsc_selected_rows_unmatched": int(len(unmatched)),
            "matched_by_cosmic": int((g["matched_by"] == "COSMICID").sum()),
            "matched_by_sanger": int((g["matched_by"] == "SangerModelID").sum()),
            "duplicate_drug_model_rows_aggregated": dup_before,
            "duplicate_examples": dup_examples,
            "models_with_expression": int(len(expr_models)),
            "models_with_both_expression_and_mutation_profiling": int(len(cohort_models)),
        },
        "lineage_filter": {
            "min_lines": int(CFG["min_lineage_n"]),
            "lineages_pre_filter": {str(k): int(v) for k, v in lin_counts_all.sort_values(ascending=False).items()},
            "lineages_kept": keep_lineages,
            "lineages_dropped": sorted([k for k in lin_counts_all.index if k not in keep_lineages]),
            "lineage_counts_after_filter": lineage_counts,
        },
        "cohort": {
            "n_cell_lines": int(len(cohort_models)),
            "n_lineages": int(len(keep_lineages)),
            "n_drugs": int(len(selected)),
            "n_targeted": int(sum(d["class"] == "Targeted" for d in selected)),
            "n_cytotoxic": int(sum(d["class"] == "Cytotoxic" for d in selected)),
            "n_response_rows": int(len(resp)),
            "n_expression_genes": int(len(gene_names)),
            "n_mutation_panel_genes": int(len(panel_genes)),
            "n_mutation_genes_altered_in_cohort": int((X_mut.sum(axis=0) > 0).sum()),
            "ln_ic50_mean": round(float(resp["ln_ic50"].mean()), 4),
            "ln_ic50_sd": round(float(resp["ln_ic50"].std()), 4),
        },
        "drugs": drug_audit,
        "mutation_panel_top_genes": {str(k): int(v) for k, v in prev.head(40).items()},
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (RESULTS / "gdsc_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps({"cohort": audit["cohort"], "checks": checks,
                      "all_checks_passed": audit["all_checks_passed"],
                      "runtime_seconds": audit["runtime_seconds"]}, indent=2))
    if not audit["all_checks_passed"]:
        failed = [k for k, v in checks.items() if not v]
        raise SystemExit(f"Audit checks failed: {failed}")


if __name__ == "__main__":
    main()
