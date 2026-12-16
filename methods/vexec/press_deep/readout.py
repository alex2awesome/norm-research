#!/usr/bin/env python3
"""READOUT (no tuning) for the press-release DEEP V-exec features (checks
1-5). 5-fold GroupKFold (group = population's own `group` column),
SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000),
for:
  (i)   EXEC alone (5 EXEC columns, one per check)
  (ii)  EXEC restricted to releases with >=1 applicable check across ANY
        of the 5 checks (n reported)
  (iii) SURFACE alone (5 SURFACE count columns)
  (iv)  existing V alone (press_v88.npz, the same bank the two prior
        press-release V-exec passes used -- see notes)
  (v)   V + EXEC
plus univariate AUC + coverage per EXEC column and the coverage funnel
(re-saved here alongside build_features.py's funnel.json for convenience).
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
OUT_DIR = REPO_ROOT / "outputs/vexec/press_deep"
FEATURES_PATH = OUT_DIR / "features.parquet"
V88_PATH = REPO_ROOT / "methods/taste_decomposition/closure/press_verdict/press_v88.npz"
READOUT_PATH = OUT_DIR / "readout.json"

EXEC_COLS = [
    "share_restated_consistent", "share_gov_stats_match", "share_event_dates_consistent",
    "share_ratio_identities_hold", "share_entity_attributes_confirmed",
]
SURFACE_COLS = [
    "n_restated_facts", "n_gov_stat_claims", "n_event_claims",
    "n_ratio_identities", "n_entity_attribute_claims",
]
APPLICABLE_COLS = [  # ">=1 applicable check" gate for arm (ii)
    "n_restated_facts", "n_gov_stat_checkable", "n_event_claims_checkable",
    "n_ratio_identities", "n_entity_attribute_checkable",
]
N_SPLITS = 5


def oof_auc(X, y, groups, n_splits=N_SPLITS):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(max_iter=2000))
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof


def main():
    feat = pd.read_parquet(FEATURES_PATH)
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_releases": n, "n_groups": int(feat["group"].nunique()),
        "cv": f"GroupKFold(n_splits={N_SPLITS}), group=population `group` column",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS, "surface_cols_used": SURFACE_COLS,
    }

    # univariate AUC per EXEC column
    uni = {}
    for c in EXEC_COLS:
        mask = feat[c].notna()
        n_avail = int(mask.sum())
        if n_avail < 10 or feat.loc[mask, c].nunique() < 2 or len(np.unique(y[mask.values])) < 2:
            uni[c] = {"n_available": n_avail, "auc": None, "note": "insufficient coverage/variation for a stable AUC"}
            continue
        auc = roc_auc_score(y[mask.values], feat.loc[mask, c].values)
        uni[c] = {"n_available": n_avail, "auc": float(auc)}
    result["univariate_auc_per_exec_col"] = uni

    # (i) EXEC alone
    auc_exec, _ = oof_auc(feat[EXEC_COLS].values, y, groups)
    result["auc_EXEC_alone"] = float(auc_exec)

    # (ii) EXEC restricted to releases with >=1 applicable check (ANY of the 5)
    applicable_mask = (feat[APPLICABLE_COLS].fillna(0) > 0).any(axis=1)
    sub = feat[applicable_mask].reset_index(drop=True)
    result["restricted_to_applicable"] = {
        "n_releases": int(len(sub)), "n_groups": int(sub["group"].nunique()),
        "label_balance": sub["judgement"].value_counts().to_dict(),
    }
    if sub["group"].nunique() >= N_SPLITS and sub["judgement"].nunique() == 2:
        auc_sub, _ = oof_auc(sub[EXEC_COLS].values, sub["judgement"].values, sub["group"].values)
        result["auc_EXEC_restricted_to_applicable"] = float(auc_sub)
    else:
        result["auc_EXEC_restricted_to_applicable"] = None
        result["restricted_to_applicable"]["note"] = "insufficient groups/label classes for a 5-fold GroupKFold AUC at this n"

    # (iii) SURFACE alone
    auc_surf, _ = oof_auc(feat[SURFACE_COLS].values, y, groups)
    result["auc_SURFACE_alone"] = float(auc_surf)

    # (iv)/(v) existing V bank
    if V88_PATH.exists():
        d = np.load(V88_PATH, allow_pickle=True)
        v_ids = np.asarray(d["ids"]).astype(str)
        V = d["V"]
        v_map = {i: row for i, row in zip(v_ids, V)}
        feat_ids = feat["id"].astype(str).values
        matched = np.array([i in v_map for i in feat_ids])
        n_matched = int(matched.sum())
        result["existing_V_bank"] = {
            "path": str(V88_PATH.relative_to(REPO_ROOT)), "n_features": int(V.shape[1]),
            "n_matched_ids": n_matched, "n_total": n,
        }
        if n_matched == n:
            Vmat = np.vstack([v_map[i] for i in feat_ids])
            auc_v, _ = oof_auc(Vmat, y, groups)
            result["auc_V_alone"] = float(auc_v)
            Vexec = np.hstack([Vmat, feat[EXEC_COLS].values])
            auc_vexec, _ = oof_auc(Vexec, y, groups)
            result["auc_V_plus_EXEC"] = float(auc_vexec)
        else:
            result["existing_V_bank"]["note"] = "id mismatch -- (iv)/(v) skipped"
    else:
        result["existing_V_bank"] = None

    funnel_path = OUT_DIR / "funnel.json"
    if funnel_path.exists():
        result["funnel"] = json.loads(funnel_path.read_text())

    READOUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
