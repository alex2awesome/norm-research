#!/usr/bin/env python3
"""STEP 4 quick readout (no tuning) for the press-release V-exec features.

5-fold GroupKFold (group = population's own `group` column, the same key the
cell's splits.json calls `company`) out-of-fold AUC for:
  (i)   EXEC columns alone
  (ii)  SURFACE columns alone
  (iii) existing V bank alone (methods/taste_decomposition/closure/press_verdict/press_v88.npz,
        88 hand-reconstructed lexical/structural features, matched to this
        population's ids -- verified below)
  (iv)  existing V bank + EXEC columns
plus univariate AUC per EXEC column and coverage (share of releases with
>=1 checkable claim / URL / date).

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
OUT_DIR = REPO_ROOT / "outputs/vexec/press"
FEATURES_PATH = OUT_DIR / "features.parquet"
V88_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_v88.npz"
READOUT_PATH = OUT_DIR / "readout.json"

EXEC_COLS = ["share_claims_consistent", "any_inconsistent", "share_urls_resolve",
             "share_dates_valid", "weekday_mismatch"]
EXEC_COLS_DROPPED = ["share_unit_consistent"]  # all-NaN in this population (0 unit-restatement claims found)
SURFACE_COLS = ["n_checkable_claims", "n_urls", "n_dates", "n_weekday_stated",
                "n_tickers", "ticker_format_valid_share", "n_unit_claims"]
N_SPLITS = 5
SEED = 0


def oof_auc(X, y, groups):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    gkf = GroupKFold(n_splits=N_SPLITS)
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
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_releases": n,
        "n_groups": int(feat["group"].nunique()),
        "cv": f"GroupKFold(n_splits={N_SPLITS}), group=population `group` column",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "coverage": {
            "share_with_ge1_checkable_claim": float((feat["n_checkable_claims"] > 0).mean()),
            "share_with_ge1_url": float((feat["n_urls"] > 0).mean()),
            "share_with_ge1_date": float((feat["n_dates"] > 0).mean()),
            "share_with_ge1_ticker": float((feat["n_tickers"] > 0).mean()),
            "share_with_ge1_unit_claim": float((feat["n_unit_claims"] > 0).mean()),
            "share_with_known_release_date": float(feat["release_date"].notna().mean()),
        },
        "exec_cols_used": EXEC_COLS,
        "exec_cols_dropped_allNaN": EXEC_COLS_DROPPED,
        "surface_cols_used": SURFACE_COLS,
    }

    # univariate AUC per EXEC column (rows with non-NaN value only)
    uni = {}
    for c in EXEC_COLS:
        mask = feat[c].notna()
        n_avail = int(mask.sum())
        if n_avail < 20 or feat.loc[mask, c].nunique() < 2 or len(np.unique(y[mask.values])) < 2:
            uni[c] = {"n_available": n_avail, "auc": None, "note": "insufficient variation/coverage for a stable AUC"}
            continue
        auc = roc_auc_score(y[mask.values], feat.loc[mask, c].values)
        uni[c] = {"n_available": n_avail, "auc": float(auc)}
    result["univariate_auc_per_exec_col"] = uni

    # (i) EXEC alone
    auc_exec, _ = oof_auc(feat[EXEC_COLS].values, y, groups)
    result["auc_EXEC_alone"] = float(auc_exec)

    # (ii) SURFACE alone
    auc_surface, _ = oof_auc(feat[SURFACE_COLS].values, y, groups)
    result["auc_SURFACE_alone"] = float(auc_surface)

    # (iii)/(iv) existing V bank, if ids match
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
