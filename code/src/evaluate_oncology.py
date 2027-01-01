#!/usr/bin/env python3
"""Leakage-free evaluation of pan-cancer IC50 prediction under unseen cancer types.

Compares, on identical cell lines for every drug:
  Model 0  Single-Mutation Biomarker (OLS on 1 prespecified binary driver feature)
  Model 1  Multi-Driver Mutation Panel (Ridge + LightGBM, ensemble)
  Model 2  Multi-Gene Transcriptomic ML (Ridge + ElasticNet + LightGBM on top 2,000
           most variable genes selected strictly inside each training fold; ensemble)
  Model 3  Combined Expression + Driver Mutations (same 3 learners; ensemble)
  Baseline Tissue-Mean Only (training-fold lineage means; Random CV)

Split regimes:
  Regime 1: Random 5-fold Stratified CV (stratified by cancer lineage)
  Regime 2: Leave-One-Cancer-Type-Out (LOCO; held-out lineage unseen in training)

CIs: 2,000-replicate two-level cluster bootstrap (resample lineages with replacement,
then cell lines within each sampled lineage with replacement), seed=2026.

Run:
  python3 src/evaluate_oncology.py
  python3 src/evaluate_oncology.py --drugs Dabrafenib,Venetoclax --n-bootstrap 100 \
      --output-dir /tmp/p8_test
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, LinearRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "oncology_config.json").read_text())
SEED = int(CFG["seed"])
HP = CFG["model_hyperparameters"]

MODELS = {
    "Single-Mutation Biomarker": "single_mutation",
    "Multi-Driver Mutation Panel": "mutation_panel",
    "Multi-Gene Transcriptomic ML": "multigene",
    "Combined Expression + Mutations": "combined",
    "Tissue-Mean Only": "tissue_mean",
}
MODEL_KEYS = list(MODELS.keys())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def pearson(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def r2_score_simple(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    sst = np.sum((y - y.mean()) ** 2)
    if sst == 0:
        return float("nan")
    return float(1.0 - np.sum((p - y) ** 2) / sst)


def rmse_simple(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


def within_lineage_r(y: np.ndarray, p: np.ndarray, lineage: np.ndarray) -> tuple[float, dict]:
    """Mean per-lineage Pearson r. A constant prediction gets r=0 within that lineage."""
    out = {}
    for l in sorted(np.unique(lineage)):
        m = lineage == l
        yy, pp = y[m], p[m]
        if np.std(yy) == 0:
            out[str(l)] = float("nan")
        else:
            r = pearson(yy, pp)
            out[str(l)] = 0.0 if not np.isfinite(r) else float(r)
    vals = [v for v in out.values() if np.isfinite(v)]
    return (float(np.mean(vals)) if vals else float("nan")), out


def point_metrics(y: np.ndarray, p: np.ndarray, lineage: np.ndarray) -> dict:
    r = pearson(y, p)
    if np.ptp(p) == 0:
        rho = float("nan")
    else:
        rho = float(spearmanr(y, p).statistic)
    wm, wl = within_lineage_r(y, p, lineage)
    return {
        "pearson_r": r,
        "spearman_rho": rho,
        "r2": r2_score_simple(y, p),
        "rmse": rmse_simple(y, p),
        "within_lineage_mean_r": wm,
        "within_lineage_r_by_lineage": wl,
        "n_lineages_within": int(len(wl)),
    }


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------

def make_cluster_bootstrap(lineage: np.ndarray, B: int, rng: np.random.Generator):
    """Two-level cluster bootstrap: lineages with replacement, cells within lineage.

    Resampled pseudo-samples have variable size, so indices are stored in a padded
    matrix (-1 = absent) with a companion boolean mask.
    """
    uniq, inv = np.unique(lineage, return_inverse=True)
    L = len(uniq)
    lin_choice = rng.integers(0, L, size=(B, L))
    lens = np.bincount(inv)
    # Each occurrence of a repeated lineage gets an independent cell draw.
    cell_boot = [rng.choice(np.flatnonzero(inv==j), size=((lin_choice==j).sum(),lens[j])) for j in range(L)]
    cursor = np.zeros(L, dtype=int)
    row_lens = lens[lin_choice].sum(axis=1)
    nmax = int(row_lens.max())
    idx_pad = np.full((B, nmax), -1, dtype=np.int32)
    for b in range(B):
        parts = []
        for j in lin_choice[b]:
            parts.append(cell_boot[j][cursor[j]])
            cursor[j] += 1
        cat = np.concatenate(parts)
        idx_pad[b, :len(cat)] = cat
    mask = idx_pad >= 0
    return idx_pad, mask, cell_boot, lin_choice, uniq


def boot_global(y: np.ndarray, preds: dict[str, np.ndarray],
                idx_pad: np.ndarray, mask: np.ndarray) -> dict:
    B = idx_pad.shape[0]
    cnt = mask.sum(axis=1).astype(float)
    idx_safe = np.where(mask, idx_pad, 0)
    Y = np.where(mask, y[idx_safe].astype(np.float64), 0.0)
    Yc = np.where(mask, Y - Y.sum(axis=1, keepdims=True) / cnt[:, None], 0.0)
    yss = (Yc ** 2).sum(axis=1)
    out = {}
    for name, p in preds.items():
        P = np.where(mask, p[idx_safe].astype(np.float64), 0.0)
        Pc = np.where(mask, P - P.sum(axis=1, keepdims=True) / cnt[:, None], 0.0)
        denom = np.sqrt(yss * (Pc ** 2).sum(axis=1))
        r = np.divide((Yc * Pc).sum(axis=1), denom,
                      out=np.full(B, np.nan), where=denom > 0)
        err = np.where(mask, P - Y, 0.0)
        sse = (err ** 2).sum(axis=1)
        rmse = np.sqrt(sse / cnt)
        r2 = 1.0 - np.divide(sse, yss, out=np.full(B, np.nan), where=yss > 0)
        out[name] = {"r": r, "r2": r2, "rmse": rmse}
    return out


def boot_within(y: np.ndarray, preds: dict[str, np.ndarray], lineage: np.ndarray,
                cell_boot: list, lin_choice: np.ndarray, uniq: np.ndarray) -> dict:
    B = lin_choice.shape[0]
    L = len(uniq)
    rows = np.arange(B)[:, None]
    out = {}
    for name, p in preds.items():
        p = np.asarray(p, dtype=float)
        rlb = np.zeros_like(lin_choice, dtype=float)
        for j in range(L):
            inds = cell_boot[j]
            Y = y[inds]
            P = p[inds]
            Yc = Y - Y.mean(axis=1, keepdims=True)
            Pc = P - P.mean(axis=1, keepdims=True)
            denom = np.sqrt((Yc ** 2).sum(axis=1) * (Pc ** 2).sum(axis=1))
            r = np.divide((Yc * Pc).sum(axis=1), denom,
                          out=np.zeros_like(denom), where=(np.ptp(P,axis=1)>0) & (denom>0))
            rlb[lin_choice==j] = r
        out[name] = rlb.mean(axis=1)
    return out


def ci95(draws: np.ndarray, B: int) -> list:
    a = np.asarray(draws, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < max(10, int(0.8 * B)):
        return [None, None]
    return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]


def delta_ci(a: np.ndarray, b: np.ndarray, B: int) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < max(10, int(0.8 * B)):
        return {"delta": None, "ci95": [None, None]}
    return {"delta": round(float(np.mean(d)), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                                           round(float(np.percentile(d, 97.5)), 4)]}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def fit_lightgbm(X_tr, y_tr, X_te, seed, colsample):
    model = lgb.LGBMRegressor(
        n_estimators=int(HP["lgbm_n_estimators"]),
        learning_rate=float(HP["lgbm_learning_rate"]),
        num_leaves=int(HP["lgbm_num_leaves"]),
        min_child_samples=int(HP["lgbm_min_child_samples"]),
        subsample=float(HP["lgbm_subsample"]),
        subsample_freq=1,
        colsample_bytree=float(colsample),
        reg_lambda=float(HP["lgbm_reg_lambda"]),
        n_jobs=int(HP.get("lgbm_n_jobs", 1)),
        random_state=seed,
        max_bin=int(HP.get("lgbm_max_bin", 63)),
        verbose=-1,
        force_col_wise=True,
    )
    model.fit(X_tr, y_tr)
    return model.predict(X_te)


def fit_fold(X_expr, X_mut, y, X_bm, lineage, tr, te, seed):
    """Fit every model on one training fold and return test predictions + feature info."""
    y_tr, y_te = y[tr], y[te]
    preds = {}
    # ---- Model 0: single binary biomarker OLS, fit inside training fold
    xb_tr = X_bm[tr].astype(float)
    xb_te = X_bm[te].astype(float)
    if np.std(xb_tr) > 0:
        lr = LinearRegression(fit_intercept=True)
        lr.fit(xb_tr.reshape(-1, 1), y_tr)
        p0 = lr.predict(xb_te.reshape(-1, 1))
        coef0 = float(lr.coef_[0])
        intercept0 = float(lr.intercept_)
    else:
        p0 = np.full(len(te), float(y_tr.mean()))
        coef0, intercept0 = 0.0, float(y_tr.mean())
    preds["Single-Mutation Biomarker"] = p0

    # ---- Model 1: mutation panel Ridge + LightGBM
    Xm_tr, Xm_te = X_mut[tr].astype(np.float64), X_mut[te].astype(np.float64)
    sc_m = StandardScaler()
    Xm_tr_s = sc_m.fit_transform(Xm_tr)
    Xm_te_s = sc_m.transform(Xm_te)
    ridge_m = RidgeCV(alphas=[1, 10, 100, 300, 1000])
    ridge_m.fit(Xm_tr_s, y_tr)
    p1_ridge = ridge_m.predict(Xm_te_s)
    p1_lgb = fit_lightgbm(X_mut[tr], y_tr, X_mut[te], seed, float(HP["lgbm_colsample_mutation"]))
    p1 = 0.5 * (p1_ridge + p1_lgb)
    preds["Multi-Driver Mutation Panel"] = p1

    # ---- gene selection strictly inside training fold for Model 2 and 3
    var_tr = X_expr[tr].var(axis=0)
    top_idx = np.argsort(var_tr)[-int(CFG["top_variable_genes"]):]
    Xg_tr, Xg_te = X_expr[tr][:, top_idx].astype(np.float64), X_expr[te][:, top_idx].astype(np.float64)
    sc_g = StandardScaler()
    Xg_tr_s = sc_g.fit_transform(Xg_tr)
    Xg_te_s = sc_g.transform(Xg_te)

    # ---- Model 2: Multi-Gene Transcriptomic ML
    ridge_g = RidgeCV(alphas=[10, 100, 300, 1000, 3000, 10000])
    ridge_g.fit(Xg_tr_s, y_tr)
    p2_ridge = ridge_g.predict(Xg_te_s)
    enet_g = ElasticNet(alpha=float(HP["elasticnet_alpha"]),
                        l1_ratio=float(HP["elasticnet_l1_ratio"]),
                        max_iter=int(HP["elasticnet_max_iter"]), tol=1e-3,
                        random_state=seed)
    enet_g.fit(Xg_tr_s, y_tr)
    p2_enet = enet_g.predict(Xg_te_s)
    p2_lgb = fit_lightgbm(Xg_tr.astype(np.float32), y_tr, Xg_te.astype(np.float32),
                          seed, float(HP["lgbm_colsample_expression"]))
    p2 = (p2_ridge + p2_enet + p2_lgb) / 3.0
    preds["Multi-Gene Transcriptomic ML"] = p2

    # ---- Model 3: Combined expression (same 2,000 train-selected genes) + mutations
    Xc_tr_s = np.hstack([Xg_tr_s, Xm_tr_s])
    Xc_te_s = np.hstack([Xg_te_s, Xm_te_s])
    ridge_c = RidgeCV(alphas=[10, 100, 300, 1000, 3000, 10000])
    ridge_c.fit(Xc_tr_s, y_tr)
    p3_ridge = ridge_c.predict(Xc_te_s)
    enet_c = ElasticNet(alpha=float(HP["elasticnet_alpha"]),
                        l1_ratio=float(HP["elasticnet_l1_ratio"]),
                        max_iter=int(HP["elasticnet_max_iter"]), tol=1e-3,
                        random_state=seed)
    enet_c.fit(Xc_tr_s, y_tr)
    p3_enet = enet_c.predict(Xc_te_s)
    Xc_tr_lgb = np.hstack([Xg_tr.astype(np.float32), X_mut[tr].astype(np.float32)])
    Xc_te_lgb = np.hstack([Xg_te.astype(np.float32), X_mut[te].astype(np.float32)])
    p3_lgb = fit_lightgbm(Xc_tr_lgb, y_tr, Xc_te_lgb, seed,
                          float(HP["lgbm_colsample_expression"]))
    p3 = (p3_ridge + p3_enet + p3_lgb) / 3.0
    preds["Combined Expression + Mutations"] = p3

    # ---- Baseline: training-fold lineage means
    lin_tr = lineage[tr]
    global_mean = float(y_tr.mean())
    means = {str(l): float(np.mean(y_tr[lin_tr == l])) for l in np.unique(lin_tr)}
    p_tissue = np.array([means.get(str(l), global_mean) for l in lineage[te]], dtype=float)
    preds["Tissue-Mean Only"] = p_tissue

    algo = {
        "Multi-Driver Mutation Panel": {"ridge": p1_ridge, "lightgbm": p1_lgb},
        "Multi-Gene Transcriptomic ML": {"ridge": p2_ridge, "elasticnet": p2_enet, "lightgbm": p2_lgb},
        "Combined Expression + Mutations": {"ridge": p3_ridge, "elasticnet": p3_enet, "lightgbm": p3_lgb},
    }
    info = {"single_mutation_coef": coef0, "single_mutation_intercept": intercept0,
            "global_train_mean": global_mean,
            "ridge_alpha_mutation": float(ridge_m.alpha_),
            "ridge_alpha_expression": float(ridge_g.alpha_),
            "ridge_alpha_combined": float(ridge_c.alpha_),
            "n_top_variable_genes": int(len(top_idx))}
    return preds, algo, info


def evaluate_drug(drug, sub, master_index, X_expr, X_mut, gene_to_idx, drug_meta,
                  B, seed):
    """Evaluate one drug under Random 5-fold CV and LOCO."""
    rng = np.random.default_rng(seed)
    model_ids = sub["ModelID"].to_numpy()
    ridx = np.array([master_index[m] for m in model_ids], dtype=int)
    y = sub["ln_ic50"].to_numpy(dtype=float)
    lineage = sub["lineage"].to_numpy()
    lin_str = np.array([str(x) for x in lineage])
    Xe = X_expr[ridx]
    Xm = X_mut[ridx]
    bm = drug_meta["biomarker"]
    bm_genes = ["BRCA1", "BRCA2"] if bm == "BRCA1/2" else [bm]
    bm_idx = [gene_to_idx[g] for g in bm_genes]
    X_bm = (Xm[:, bm_idx].max(axis=1) > 0).astype(np.float64)
    n, L = len(y), len(np.unique(lin_str))

    algos = {
        "Multi-Driver Mutation Panel": ["ridge", "lightgbm"],
        "Multi-Gene Transcriptomic ML": ["ridge", "elasticnet", "lightgbm"],
        "Combined Expression + Mutations": ["ridge", "elasticnet", "lightgbm"],
    }
    regimes = {
        "random": {"preds": {k: np.full(n, np.nan) for k in MODEL_KEYS},
                   "algos": {m: {a: np.full(n, np.nan) for a in aa} for m, aa in algos.items()},
                   "fold_infos": []},
        "loco": {"preds": {k: np.full(n, np.nan) for k in MODEL_KEYS},
                 "algos": {m: {a: np.full(n, np.nan) for a in aa} for m, aa in algos.items()},
                 "fold_infos": []},
    }

    # ---------------- Regime 1: Random 5-fold stratified CV by lineage
    skf = StratifiedKFold(n_splits=int(CFG["random_cv_folds"]), shuffle=True,
                          random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), lin_str)):
        preds, algo, info = fit_fold(Xe, Xm, y, X_bm, lin_str, tr, te, seed)
        info["fold"] = fold
        info["n_train"], info["n_test"] = int(len(tr)), int(len(te))
        info["single_mutation_train_prevalence"] = float(X_bm[tr].mean())
        regimes["random"]["fold_infos"].append(info)
        for k in MODEL_KEYS:
            regimes["random"]["preds"][k][te] = preds[k]
        for m, aa in algo.items():
            for a, p in aa.items():
                regimes["random"]["algos"][m][a][te] = p

    # ---------------- Regime 2: Leave-One-Cancer-Type-Out (LOCO)
    uniq_lins = sorted(np.unique(lin_str))
    for fold, l in enumerate(uniq_lins):
        te = np.where(lin_str == l)[0]
        tr = np.where(lin_str != l)[0]
        preds, algo, info = fit_fold(Xe, Xm, y, X_bm, lin_str, tr, te, seed)
        info["fold"] = fold
        info["held_out_lineage"] = str(l)
        info["n_train"], info["n_test"] = int(len(tr)), int(len(te))
        info["single_mutation_train_prevalence"] = float(X_bm[tr].mean())
        regimes["loco"]["fold_infos"].append(info)
        for k in MODEL_KEYS:
            regimes["loco"]["preds"][k][te] = preds[k]
        for m, aa in algo.items():
            for a, p in aa.items():
                regimes["loco"]["algos"][m][a][te] = p

    return score_saved(drug, drug_meta, model_ids, y, lin_str, X_bm, regimes, B, seed)


def score_saved(drug, drug_meta, model_ids, y, lin_str, X_bm, regimes, B, seed):
    rng = np.random.default_rng(seed)
    n, L = len(y), len(np.unique(lin_str))
    # ---------------- Bootstrap draws (same resamples shared across regimes/models)
    idx_pad, mask, cell_boot, lin_choice, uniq = make_cluster_bootstrap(lin_str, B, rng)

    draws = {}
    results = {}
    for reg in ["random", "loco"]:
        preds = regimes[reg]["preds"]
        bg = boot_global(y, preds, idx_pad, mask)
        bw = boot_within(y, preds, lin_str, cell_boot, lin_choice, uniq)
        # The tissue-mean baseline is constant within a lineage by construction;
        # cross-fitting fold-mean variation would otherwise induce a negative artifact.
        if reg == "random":
            bw["Tissue-Mean Only"] = np.zeros(B)
        draws[reg] = {
            "r": {k: bg[k]["r"] for k in MODEL_KEYS},
            "r2": {k: bg[k]["r2"] for k in MODEL_KEYS},
            "rmse": {k: bg[k]["rmse"] for k in MODEL_KEYS},
            "within": {k: bw[k] for k in MODEL_KEYS},
        }
        reg_res = {}
        for k in MODEL_KEYS:
            if reg == "loco" and k == "Tissue-Mean Only":
                # No lineage mean exists for an unseen lineage: report fallback constant reference only.
                p = preds[k]
                reg_res[k] = {
                    "available": False,
                    "note": "Held-out lineage unseen in training; tissue mean falls back to a constant global training mean and has no defined correlation.",
                    "pearson_r": None, "pearson_r_ci95": [None, None],
                    "spearman_rho": None,
                    "r2": round(r2_score_simple(y, p), 4),
                    "r2_ci95": [None, None],
                    "rmse": round(rmse_simple(y, p), 4),
                    "rmse_ci95": [None, None],
                    "within_lineage_mean_r": 0.0,
                    "within_lineage_mean_r_ci95": [None, None],
                    "within_lineage_r_by_lineage": {},
                    "n_lineages_within": int(L),
                }
                continue
            pm = point_metrics(y, preds[k], lin_str)
            if k == "Tissue-Mean Only":
                pm["within_lineage_mean_r"] = 0.0
                pm["within_lineage_r_by_lineage"] = {str(l): 0.0 for l in sorted(np.unique(lin_str))}
            reg_res[k] = {
                "available": True,
                "pearson_r": round(pm["pearson_r"], 4) if np.isfinite(pm["pearson_r"]) else None,
                "pearson_r_ci95": ci95(draws[reg]["r"][k], B),
                "spearman_rho": round(pm["spearman_rho"], 4) if np.isfinite(pm["spearman_rho"]) else None,
                "r2": round(pm["r2"], 4) if np.isfinite(pm["r2"]) else None,
                "r2_ci95": ci95(draws[reg]["r2"][k], B),
                "rmse": round(pm["rmse"], 4) if np.isfinite(pm["rmse"]) else None,
                "rmse_ci95": ci95(draws[reg]["rmse"][k], B),
                "within_lineage_mean_r": round(pm["within_lineage_mean_r"], 4) if np.isfinite(pm["within_lineage_mean_r"]) else None,
                "within_lineage_mean_r_ci95": ci95(draws[reg]["within"][k], B),
                "within_lineage_r_by_lineage": {k2: (round(v, 4) if np.isfinite(v) else None)
                                                for k2, v in pm["within_lineage_r_by_lineage"].items()},
                "n_lineages_within": pm["n_lineages_within"],
            }
            # per-algorithm point metrics
            if k in regimes[reg]["algos"]:
                reg_res[k]["by_algorithm"] = {}
                for a, p in regimes[reg]["algos"][k].items():
                    am = point_metrics(y, p, lin_str)
                    reg_res[k]["by_algorithm"][a] = {
                        "pearson_r": round(am["pearson_r"], 4) if np.isfinite(am["pearson_r"]) else None,
                        "spearman_rho": round(am["spearman_rho"], 4) if np.isfinite(am["spearman_rho"]) else None,
                        "r2": round(am["r2"], 4) if np.isfinite(am["r2"]) else None,
                        "rmse": round(am["rmse"], 4) if np.isfinite(am["rmse"]) else None,
                        "within_lineage_mean_r": round(am["within_lineage_mean_r"], 4) if np.isfinite(am["within_lineage_mean_r"]) else None,
                    }
        results[reg] = reg_res

    # ---------------- Paired differences with shared bootstrap draws
    paired = {
        "loco_minus_random": {},
        "multigene_minus_single": {"random": {}, "loco": {}},
        "mutation_panel_minus_single": {"random": {}, "loco": {}},
        "combined_minus_multigene": {"random": {}, "loco": {}},
        "multigene_minus_tissue_random": {},
    }
    for k in MODEL_KEYS:
        if k == "Tissue-Mean Only":
            continue
        paired["loco_minus_random"][k] = {
            "delta": delta_ci(draws["loco"]["r"][k], draws["random"]["r"][k], B)["delta"],
            "ci95": delta_ci(draws["loco"]["r"][k], draws["random"]["r"][k], B)["ci95"],
            "point_delta": (round(results["loco"][k]["pearson_r"] - results["random"][k]["pearson_r"], 4)
                            if results["loco"][k]["pearson_r"] is not None and results["random"][k]["pearson_r"] is not None else None),
            "within_delta": (round(results["loco"][k]["within_lineage_mean_r"] - results["random"][k]["within_lineage_mean_r"], 4)
                             if results["loco"][k]["within_lineage_mean_r"] is not None and results["random"][k]["within_lineage_mean_r"] is not None else None),
        }
    for reg in ["random", "loco"]:
        paired["multigene_minus_single"][reg] = {
            "delta": delta_ci(draws[reg]["r"]["Multi-Gene Transcriptomic ML"],
                              draws[reg]["r"]["Single-Mutation Biomarker"], B)["delta"],
            "ci95": delta_ci(draws[reg]["r"]["Multi-Gene Transcriptomic ML"],
                             draws[reg]["r"]["Single-Mutation Biomarker"], B)["ci95"],
            "point_delta": (round(results[reg]["Multi-Gene Transcriptomic ML"]["pearson_r"] - results[reg]["Single-Mutation Biomarker"]["pearson_r"], 4)
                            if results[reg]["Multi-Gene Transcriptomic ML"]["pearson_r"] is not None and results[reg]["Single-Mutation Biomarker"]["pearson_r"] is not None else None),
        }
        paired["mutation_panel_minus_single"][reg] = {
            "delta": delta_ci(draws[reg]["r"]["Multi-Driver Mutation Panel"],
                              draws[reg]["r"]["Single-Mutation Biomarker"], B)["delta"],
            "ci95": delta_ci(draws[reg]["r"]["Multi-Driver Mutation Panel"],
                             draws[reg]["r"]["Single-Mutation Biomarker"], B)["ci95"],
            "point_delta": (round(results[reg]["Multi-Driver Mutation Panel"]["pearson_r"] - results[reg]["Single-Mutation Biomarker"]["pearson_r"], 4)
                            if results[reg]["Multi-Driver Mutation Panel"]["pearson_r"] is not None and results[reg]["Single-Mutation Biomarker"]["pearson_r"] is not None else None),
        }
        paired["combined_minus_multigene"][reg] = {
            "delta": delta_ci(draws[reg]["r"]["Combined Expression + Mutations"],
                              draws[reg]["r"]["Multi-Gene Transcriptomic ML"], B)["delta"],
            "ci95": delta_ci(draws[reg]["r"]["Combined Expression + Mutations"],
                             draws[reg]["r"]["Multi-Gene Transcriptomic ML"], B)["ci95"],
            "point_delta": (round(results[reg]["Combined Expression + Mutations"]["pearson_r"] - results[reg]["Multi-Gene Transcriptomic ML"]["pearson_r"], 4)
                            if results[reg]["Combined Expression + Mutations"]["pearson_r"] is not None and results[reg]["Multi-Gene Transcriptomic ML"]["pearson_r"] is not None else None),
        }
    paired["multigene_minus_tissue_random"] = {
        "delta": delta_ci(draws["random"]["r"]["Multi-Gene Transcriptomic ML"],
                          draws["random"]["r"]["Tissue-Mean Only"], B)["delta"],
        "ci95": delta_ci(draws["random"]["r"]["Multi-Gene Transcriptomic ML"],
                         draws["random"]["r"]["Tissue-Mean Only"], B)["ci95"],
        "point_delta": (round(results["random"]["Multi-Gene Transcriptomic ML"]["pearson_r"] - results["random"]["Tissue-Mean Only"]["pearson_r"], 4)
                        if results["random"]["Multi-Gene Transcriptomic ML"]["pearson_r"] is not None and results["random"]["Tissue-Mean Only"]["pearson_r"] is not None else None),
    }

    out = {
        "drug": drug,
        "class": drug_meta["class"],
        "target": drug_meta["target"],
        "biomarker": drug_meta["biomarker"],
        "biomarker_label": drug_meta["biomarker_label"],
        "n_lines": int(n),
        "n_lineages": int(L),
        "biomarker_prevalence": round(float(X_bm.mean()), 4),
        "random_cv": results["random"],
        "loco": results["loco"],
        "paired": paired,
        "fold_info": {"random": regimes["random"]["fold_infos"],
                      "loco": regimes["loco"]["fold_infos"]},
    }
    pred_table = pd.DataFrame({
        "drug": drug, "ModelID": model_ids, "lineage": lin_str, "y": y,
        **{f"random__{k}": regimes["random"]["preds"][k] for k in MODEL_KEYS},
        **{f"loco__{k}": regimes["loco"]["preds"][k] for k in MODEL_KEYS},
    })
    return out, pred_table


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def mean_metric(drug_results, regime, model, key="pearson_r"):
    vals = []
    for d in drug_results.values():
        v = d[regime][model].get(key)
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


def summarize(drug_results):
    models = MODEL_KEYS
    summary = {
        "mean_pearson_r_by_regime_model": {},
        "mean_within_lineage_r_by_regime_model": {},
        "by_class": {},
        "wins": {},
    }
    reg_key = {"random": "random_cv", "loco": "loco"}
    for reg in ["random", "loco"]:
        rk = reg_key[reg]
        summary["mean_pearson_r_by_regime_model"][reg] = {
            m: (round(mean_metric(drug_results, rk, m, "pearson_r"), 4)
                if mean_metric(drug_results, rk, m, "pearson_r") is not None else None) for m in models}
        summary["mean_within_lineage_r_by_regime_model"][reg] = {
            m: (round(mean_metric(drug_results, rk, m, "within_lineage_mean_r"), 4)
                if mean_metric(drug_results, rk, m, "within_lineage_mean_r") is not None else None) for m in models}
    for cls in ["Targeted", "Cytotoxic"]:
        sub = {k: v for k, v in drug_results.items() if v["class"] == cls}
        summary["by_class"][cls] = {
            "n_drugs": len(sub),
            "random": {m: (round(mean_metric(sub, "random_cv", m, "pearson_r"), 4)
                           if mean_metric(sub, "random_cv", m, "pearson_r") is not None else None) for m in models},
            "loco": {m: (round(mean_metric(sub, "loco", m, "pearson_r"), 4)
                         if mean_metric(sub, "loco", m, "pearson_r") is not None else None) for m in models},
            "random_within": {m: (round(mean_metric(sub, "random_cv", m, "within_lineage_mean_r"), 4)
                                  if mean_metric(sub, "random_cv", m, "within_lineage_mean_r") is not None else None) for m in models},
            "loco_within": {m: (round(mean_metric(sub, "loco", m, "within_lineage_mean_r"), 4)
                                if mean_metric(sub, "loco", m, "within_lineage_mean_r") is not None else None) for m in models},
        }
    # win counts for Multi-Gene vs Single-Mutation (primary question)
    for reg in ["random", "loco"]:
        beats = ties = loses = beats_ci = loses_ci = 0
        deltas = []
        for d in drug_results.values():
            pd_ = d["paired"]["multigene_minus_single"][reg]
            pt = pd_["point_delta"]
            if pt is None:
                continue
            deltas.append(pt)
            lo, hi = pd_["ci95"]
            if pt > 0:
                beats += 1
            elif pt < 0:
                loses += 1
            else:
                ties += 1
            if lo is not None and lo > 0:
                beats_ci += 1
            if hi is not None and hi < 0:
                loses_ci += 1
        summary["wins"][f"multigene_vs_single_{reg}"] = {
            "n_multigene_beats_point": beats, "n_multigene_loses_point": loses,
            "n_ties_point": ties,
            "n_multigene_beats_ci_excludes_0": beats_ci,
            "n_multigene_loses_ci_below_0": loses_ci,
            "mean_delta_r": round(float(np.mean(deltas)), 4) if deltas else None,
            "median_delta_r": round(float(np.median(deltas)), 4) if deltas else None,
        }
    # Tissue-mean vs multigene random: how much of random-CV r is lineage mean alone
    tm = [d["random_cv"]["Tissue-Mean Only"]["pearson_r"] for d in drug_results.values()
          if d["random_cv"]["Tissue-Mean Only"]["pearson_r"] is not None]
    mg = [d["random_cv"]["Multi-Gene Transcriptomic ML"]["pearson_r"] for d in drug_results.values()
          if d["random_cv"]["Multi-Gene Transcriptomic ML"]["pearson_r"] is not None]
    summary["tissue_mean_random_cv"] = {
        "mean_tissue_mean_r": round(float(np.mean(tm)), 4) if tm else None,
        "mean_multigene_r": round(float(np.mean(mg)), 4) if mg else None,
        "mean_gain_of_multigene_over_tissue_mean": round(float(np.mean(mg) - np.mean(tm)), 4) if tm and mg else None,
        "n_drugs_tissue_mean_above_multigene": int(sum(1 for d in drug_results.values()
            if d["random_cv"]["Tissue-Mean Only"]["pearson_r"] is not None and
            d["random_cv"]["Multi-Gene Transcriptomic ML"]["pearson_r"] is not None and
            d["random_cv"]["Tissue-Mean Only"]["pearson_r"] > d["random_cv"]["Multi-Gene Transcriptomic ML"]["pearson_r"])),
    }
    # Lineage-transfer tax
    tax = {}
    for m in models:
        if m == "Tissue-Mean Only":
            continue
        vals = [d["paired"]["loco_minus_random"][m]["point_delta"] for d in drug_results.values()
                if d["paired"]["loco_minus_random"][m]["point_delta"] is not None]
        tax[m] = {
            "mean_loco_minus_random": round(float(np.mean(vals)), 4) if vals else None,
            "median_loco_minus_random": round(float(np.median(vals)), 4) if vals else None,
            "n_negative": int(sum(1 for v in vals if v < 0)),
            "n_positive": int(sum(1 for v in vals if v > 0)),
        }
    summary["lineage_transfer_tax"] = tax
    # within-lineage vs global under random and LOCO
    wl = {}
    for reg in ["random", "loco"]:
        rk = reg_key[reg]
        for m in models:
            vals_g = [d[rk][m]["pearson_r"] for d in drug_results.values() if d[rk][m].get("pearson_r") is not None]
            vals_w = [d[rk][m]["within_lineage_mean_r"] for d in drug_results.values() if d[rk][m].get("within_lineage_mean_r") is not None]
            if vals_g and vals_w:
                wl[f"{reg}__{m}"] = {
                    "mean_global_r": round(float(np.mean(vals_g)), 4),
                    "mean_within_r": round(float(np.mean(vals_w)), 4),
                    "mean_global_minus_within": round(float(np.mean(vals_g) - np.mean(vals_w)), 4),
                }
    summary["global_vs_within"] = wl
    return summary


def build_summary_table(drug_results):
    rows = []
    for drug, d in drug_results.items():
        row = {
            "drug": drug, "class": d["class"], "target": d["target"],
            "biomarker": d["biomarker"], "n_lines": d["n_lines"],
            "n_lineages": d["n_lineages"], "biomarker_prevalence": d["biomarker_prevalence"],
        }
        for reg, tag in [("random_cv", "random"), ("loco", "loco")]:
            for m, short in [("Single-Mutation Biomarker", "single"),
                             ("Multi-Driver Mutation Panel", "mutation_panel"),
                             ("Multi-Gene Transcriptomic ML", "multigene"),
                             ("Combined Expression + Mutations", "combined"),
                             ("Tissue-Mean Only", "tissue_mean")]:
                v = d[reg][m]
                row[f"{tag}_{short}_r"] = v.get("pearson_r")
                row[f"{tag}_{short}_r_lo"] = v.get("pearson_r_ci95", [None, None])[0]
                row[f"{tag}_{short}_r_hi"] = v.get("pearson_r_ci95", [None, None])[1]
                row[f"{tag}_{short}_within_r"] = v.get("within_lineage_mean_r")
                row[f"{tag}_{short}_r2"] = v.get("r2")
                row[f"{tag}_{short}_rmse"] = v.get("rmse")
                row[f"{tag}_{short}_spearman"] = v.get("spearman_rho")
        for key, tag in [("multigene_minus_single", "mg_minus_single"),
                         ("mutation_panel_minus_single", "panel_minus_single"),
                         ("combined_minus_multigene", "comb_minus_mg")]:
            for reg in ["random", "loco"]:
                p = d["paired"][key][reg]
                row[f"{tag}_{reg}_delta_r"] = p["point_delta"]
                row[f"{tag}_{reg}_delta_lo"] = p["ci95"][0]
                row[f"{tag}_{reg}_delta_hi"] = p["ci95"][1]
        for m, short in [("Single-Mutation Biomarker", "single"),
                         ("Multi-Driver Mutation Panel", "mutation_panel"),
                         ("Multi-Gene Transcriptomic ML", "multigene"),
                         ("Combined Expression + Mutations", "combined")]:
            p = d["paired"]["loco_minus_random"][m]
            row[f"tax_{short}_delta_r"] = p["point_delta"]
            row[f"tax_{short}_lo"] = p["ci95"][0]
            row[f"tax_{short}_hi"] = p["ci95"][1]
        tm = d["random_cv"]["Tissue-Mean Only"]
        row["random_tissue_mean_r"] = tm.get("pearson_r")
        row["random_tissue_mean_r_lo"] = tm.get("pearson_r_ci95", [None, None])[0]
        row["random_tissue_mean_r_hi"] = tm.get("pearson_r_ci95", [None, None])[1]
        rows.append(row)
    return pd.DataFrame(rows)


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    return obj


_WORKER_STATE: dict = {}


def _run_drug_worker(drug: str):
    s = _WORKER_STATE
    sub = s["resp"][s["resp"]["drug"] == drug].reset_index(drop=True)
    t1 = time.time()
    res, preds = evaluate_drug(drug, sub, s["master_index"], s["X_expr"], s["X_mut"],
                               s["gene_to_idx"], s["drug_meta_all"][drug],
                               s["B"], SEED)
    return drug, res, preds, time.time() - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", default="", help="comma-separated subset for testing")
    ap.add_argument("--n-bootstrap", type=int, default=int(CFG["n_bootstrap"]))
    ap.add_argument("--output-dir", default=str(ROOT / "results"))
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    resp = pd.read_csv(ROOT / "data/processed/p8_drug_response.csv.gz")
    drugs_df = pd.read_csv(ROOT / "data/processed/p8_drugs.csv")
    ex = np.load(ROOT / "data/processed/p8_expression.npz", allow_pickle=True)
    mu = np.load(ROOT / "data/processed/p8_mutations.npz", allow_pickle=True)
    cohort_models = [str(x) for x in ex["model_ids"]]
    assert list(cohort_models) == [str(x) for x in mu["model_ids"]]
    X_expr = ex["X"].astype(np.float32)
    X_mut = mu["X"].astype(np.uint8)
    expr_genes = [str(x) for x in ex["genes"]]
    mut_genes = [str(x) for x in mu["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(mut_genes)}
    master_index = {m: i for i, m in enumerate(cohort_models)}
    drug_meta_all = drugs_df.set_index("drug").to_dict("index")

    selected = [d["drug"] for d in CFG["drugs"]]
    if args.drugs:
        selected = [d.strip() for d in args.drugs.split(",") if d.strip()]
    drug_results = {}
    pred_tables = []
    _WORKER_STATE.update({
        "resp": resp, "X_expr": X_expr, "X_mut": X_mut,
        "gene_to_idx": gene_to_idx, "master_index": master_index,
        "drug_meta_all": drug_meta_all, "B": args.n_bootstrap,
    })
    if args.workers > 1 and len(selected) > 1:
        HP["lgbm_n_jobs"] = 1
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            for drug, res, preds, dt in pool.map(_run_drug_worker, selected):
                drug_results[drug] = res
                pred_tables.append(preds)
                print(f"[{drug}] n={res['n_lines']} lin={res['n_lineages']} "
                      f"R_r={res['random_cv']['Single-Mutation Biomarker']['pearson_r']:.3f} "
                      f"R_mg={res['random_cv']['Multi-Gene Transcriptomic ML']['pearson_r']:.3f} "
                      f"LOCO_single={res['loco']['Single-Mutation Biomarker']['pearson_r']:.3f} "
                      f"LOCO_mg={res['loco']['Multi-Gene Transcriptomic ML']['pearson_r']:.3f} "
                      f"({dt:.1f}s)", flush=True)
    else:
        HP["lgbm_n_jobs"] = 2
        for drug in selected:
            t1 = time.time()
            sub = resp[resp["drug"] == drug].reset_index(drop=True)
            res, preds = evaluate_drug(drug, sub, master_index, X_expr, X_mut, gene_to_idx,
                                       drug_meta_all[drug], args.n_bootstrap, SEED)
            drug_results[drug] = res
            pred_tables.append(preds)
            print(f"[{drug}] n={res['n_lines']} lin={res['n_lineages']} "
                  f"R_r={res['random_cv']['Single-Mutation Biomarker']['pearson_r']:.3f} "
                  f"R_mg={res['random_cv']['Multi-Gene Transcriptomic ML']['pearson_r']:.3f} "
                  f"LOCO_single={res['loco']['Single-Mutation Biomarker']['pearson_r']:.3f} "
                  f"LOCO_mg={res['loco']['Multi-Gene Transcriptomic ML']['pearson_r']:.3f} "
                  f"({time.time()-t1:.1f}s)", flush=True)

    summary = summarize(drug_results) if not args.drugs else summarize(drug_results)
    audit = json.loads((ROOT / "results" / "gdsc_audit.json").read_text())
    out = {
        "study": CFG["study"],
        "author": CFG["author"],
        "seed": SEED,
        "n_bootstrap": args.n_bootstrap,
        "cohort": {
            "n_cell_lines": audit["cohort"]["n_cell_lines"],
            "n_lineages": audit["cohort"]["n_lineages"],
            "n_drugs": len(selected),
            "n_response_rows": int(len(resp)),
            "n_expression_genes": len(expr_genes),
            "n_mutation_panel_genes": len(mut_genes),
        },
        "regimes": {
            "random": f"{CFG['random_cv_folds']}-fold StratifiedKFold by cancer lineage, shuffle=True, seed={SEED}",
            "loco": "Leave-one-cancer-type-out (held-out OncotreeLineage unseen in training)",
        },
        "model_definitions": {
            "Single-Mutation Biomarker": "OLS with intercept on one prespecified binary gene-level driver feature, fit inside each training fold.",
            "Multi-Driver Mutation Panel": "RidgeCV (alphas 1-1000, inner GCV) + LightGBM on the curated binary somatic driver mutation panel; equal-weight ensemble.",
            "Multi-Gene Transcriptomic ML": "RidgeCV (alphas 10-10000, inner GCV) + ElasticNet (alpha=0.05, l1_ratio=0.5) + LightGBM on the top 2,000 most variable protein-coding genes selected strictly inside each training fold; equal-weight ensemble.",
            "Combined Expression + Mutations": "RidgeCV + ElasticNet + LightGBM on the same training-fold top 2,000 genes plus the driver mutation panel; equal-weight ensemble.",
            "Tissue-Mean Only": "Training-fold mean LN_IC50 per cancer lineage (Random CV); unavailable for an unseen lineage under LOCO (falls back to global training mean).",
        },
        "bootstrap": "Two-level cluster bootstrap: resample cancer lineages with replacement, then cell lines within each sampled lineage with replacement; 2,000 replicates, seed=2026. Same resamples shared across models and regimes for paired differences.",
        "summary": summary,
        "drugs": drug_results,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = sanitize(out)
    res_name = "oncology_eval_results.json" if not args.drugs else "oncology_eval_results_test.json"
    (outdir / res_name).write_text(json.dumps(out, indent=2))
    table = build_summary_table(drug_results)
    if not args.drugs:
        table.to_csv(outdir / "oncology_summary_table.csv", index=False)
        pd.concat(pred_tables, ignore_index=True).to_csv(
            outdir / "oncology_predictions.csv.gz", index=False, compression="gzip")
    print(f"wrote {outdir / res_name}; runtime={round(time.time()-t0,1)}s")
    print(json.dumps(summary["mean_pearson_r_by_regime_model"], indent=2))
    print(json.dumps(summary["mean_within_lineage_r_by_regime_model"], indent=2))
    print(json.dumps(summary["wins"], indent=2))
    print(json.dumps(summary["tissue_mean_random_cv"], indent=2))
    print(json.dumps(summary["lineage_transfer_tax"], indent=2))


if __name__ == "__main__":
    main()
