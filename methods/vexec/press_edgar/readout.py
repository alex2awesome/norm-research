#!/usr/bin/env python3
"""STEP 6 readout (no tuning) for the press-release EXTERNAL/EDGAR V-exec
features.

5-fold GroupKFold (group = population's own `group` column) out-of-fold AUC
for:
  (i)   EXEC columns alone (ticker_cik_resolves, share_figures_match_xbrl,
        any_figure_mismatch), full population
  (ii)  the same EXEC columns, restricted to releases with >=1 checkable
        figure (n reported)
  (iii) existing V bank alone (methods/taste_decomposition/closure/press_verdict/press_v88.npz,
        the same 88-col lexical/structural bank used by the prior INTERNAL
        V-exec pass, methods/vexec/press/readout.py)
  (iv)  existing V bank + EXEC columns (full population; EXEC columns are
        mean-imputed same as arm (i))
plus univariate AUC per EXEC column and coverage at each funnel stage (has
ticker -> CIK resolved -> figure parsed -> period parsed -> fact found ->
compared).

Pipeline for every arm: SimpleImputer(strategy="mean") -> StandardScaler() ->
LogisticRegression(max_iter=2000). No hyperparameter search.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs/vexec/press_edgar"
FEATURES_PATH = OUT_DIR / "features.parquet"
AUDIT_PATH = OUT_DIR / "audit.csv"
V88_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_v88.npz"
READOUT_PATH = OUT_DIR / "readout.json"

EXEC_COLS = ["ticker_cik_resolves", "share_figures_match_xbrl", "any_figure_mismatch"]
N_SPLITS = 5


def oof_auc(X, y, groups, n_splits=N_SPLITS):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        pipe = make_pipeline(
            SimpleImputer(strategy="mean"),
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        )
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof


def main():
    feat = pd.read_parquet(FEATURES_PATH)
    audit = pd.read_csv(AUDIT_PATH)
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_releases": n,
        "n_groups": int(feat["group"].nunique()),
        "cv": f"GroupKFold(n_splits={N_SPLITS}), group=population `group` column",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS,
    }

    # ---- funnel coverage ----------------------------------------------
    verdict_counts = audit["verdict"].value_counts().to_dict()
    n_checkable_verdicts = int(verdict_counts.get("match", 0) + verdict_counts.get("mismatch", 0))
    funnel = {
        "1_has_ticker_mention": {"n": int((feat["n_tickers"] > 0).sum()), "share": float((feat["n_tickers"] > 0).mean())},
        "2_ticker_cik_resolves": {"n": int((feat["ticker_cik_resolves"] == 1.0).sum()),
                                   "share": float((feat["ticker_cik_resolves"] == 1.0).mean()),
                                   "n_unique_ciks": int(feat.loc[feat["ticker_cik_resolves"] == 1.0, "resolved_cik"].nunique())},
        "3_is_earnings_release_context": {"n": int(feat["is_earnings_release_context"].sum()),
                                           "share": float(feat["is_earnings_release_context"].mean())},
        "4_has_stated_figure": {"n": int((feat["n_stated_figures"] > 0).sum()), "share": float((feat["n_stated_figures"] > 0).mean())},
        "5_has_parsed_period_figure": {
            "n_figures": int(len(audit) - verdict_counts.get("no_period", 0)),
            "note": "figure-level (not release-level): count of extracted figures for which SOME period was parsed (denominator = all figures reaching the period-check step, i.e. not excluded_non_gaap/excluded_guidance/excluded_non_earnings_context/no_cik earlier in the funnel)",
        },
        "6_has_checkable_figure_release_level": {"n": int((feat["n_checkable_figures"] > 0).sum()),
                                                  "share": float((feat["n_checkable_figures"] > 0).mean())},
        "figure_level_verdict_counts": verdict_counts,
        "n_checkable_figures_total": n_checkable_verdicts,
    }
    result["funnel"] = funnel

    # ---- univariate AUC per EXEC column --------------------------------
    uni = {}
    for c in EXEC_COLS:
        mask = feat[c].notna()
        n_avail = int(mask.sum())
        if n_avail < 10 or feat.loc[mask, c].nunique() < 2 or len(np.unique(y[mask.values])) < 2:
            uni[c] = {"n_available": n_avail, "auc": None, "note": "insufficient variation/coverage for a stable AUC"}
            continue
        auc = roc_auc_score(y[mask.values], feat.loc[mask, c].values)
        uni[c] = {"n_available": n_avail, "auc": float(auc)}
    result["univariate_auc_per_exec_col"] = uni

    # ---- (i) EXEC alone, full population -------------------------------
    auc_exec, _ = oof_auc(feat[EXEC_COLS].values, y, groups)
    result["auc_EXEC_alone_full_population"] = float(auc_exec)

    # ---- (ii) EXEC alone, restricted to >=1 checkable figure -----------
    sub = feat[feat["n_checkable_figures"] > 0].reset_index(drop=True)
    n_sub = len(sub)
    n_sub_groups = int(sub["group"].nunique())
    result["restricted_to_checkable"] = {"n_releases": n_sub, "n_groups": n_sub_groups,
                                          "label_balance": sub["judgement"].value_counts().to_dict()}
    if n_sub_groups >= N_SPLITS and sub["judgement"].nunique() == 2:
        auc_exec_sub, _ = oof_auc(sub[EXEC_COLS].values, sub["judgement"].values, sub["group"].values)
        result["auc_EXEC_restricted_to_checkable"] = float(auc_exec_sub)
    else:
        result["auc_EXEC_restricted_to_checkable"] = None
        result["restricted_to_checkable"]["note"] = "insufficient groups or label classes for a 5-fold GroupKFold AUC at this n"

    # ---- (iii)/(iv) existing V bank -------------------------------------
    if V88_PATH.exists():
        d = np.load(V88_PATH, allow_pickle=True)
        v_ids = np.asarray(d["ids"]).astype(str)
        V = d["V"]
        v_map = {i: row for i, row in zip(v_ids, V)}
        feat_ids = feat["id"].astype(str).values
        matched = np.array([i in v_map for i in feat_ids])
        n_matched = int(matched.sum())
        result["existing_V_bank"] = {
            "path": str(V88_PATH.relative_to(REPO_ROOT)),
            "n_features": int(V.shape[1]),
            "n_matched_ids": n_matched,
            "n_total": n,
        }
        if n_matched == n:
            Vmat = np.vstack([v_map[i] for i in feat_ids])
            auc_v, _ = oof_auc(Vmat, y, groups)
            result["auc_V_alone"] = float(auc_v)
            Vexec = np.hstack([Vmat, feat[EXEC_COLS].values])
            auc_vexec, _ = oof_auc(Vexec, y, groups)
            result["auc_V_plus_EXEC"] = float(auc_vexec)
        else:
            result["existing_V_bank"]["note"] = "id mismatch -- (iii)/(iv) skipped"
    else:
        result["existing_V_bank"] = None

    READOUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
