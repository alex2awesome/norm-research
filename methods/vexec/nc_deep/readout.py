#!/usr/bin/env python3
"""STEP 3 readout for the deep N&C V-exec features -- 5-fold GroupKFold
(group=docket) out-of-fold AUC of (i) EXEC alone (ii) SURFACE alone
(iii) existing V alone (iv) V+EXEC, plus univariate AUC + coverage per EXEC
column. Model/imputation/scaling and the "existing V" source (the repo's own
aggregate_vat_nc.v_features recomputed fresh from text, per the previous
pass's row-alignment fix -- reused verbatim, not rebuilt) are IDENTICAL to
outputs/vexec/nc/readout.py (the shallow N&C V-exec pass), so the two passes'
numbers are directly comparable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TD = REPO / "methods" / "taste_decomposition"
NC_V4 = REPO / "datasets" / "notice-and-comment" / "v4"
OUT_ROOT = REPO / "outputs" / "vexec" / "nc_deep"

sys.path.insert(0, str(NC_V4))
from aggregate_vat_nc import v_features, V_NAMES  # noqa: E402

sys.path.insert(0, str(HERE))
from build_features import EXEC_COLS, SURFACE_COLS  # noqa: E402

CELL_POPULATIONS = {
    "nc_responded": dict(
        path=TD / "closure" / "nc_responded" / "nc_responded_population.csv",
        id_col="doc_id", docket_col="docket", text_col="text", y_col="y",
    ),
    "nc_outcome": dict(
        path=TD / "closure" / "maps_batch1" / "nc_outcome_population.csv",
        id_col="id", docket_col="group", text_col="text", y_col="judgement",
    ),
    "nc_agree": dict(
        path=TD / "closure" / "maps_batch1" / "nc_agree_population.csv",
        id_col="id", docket_col="group", text_col="text", y_col="judgement",
    ),
}

N_SPLITS = 5


def make_pipe():
    return make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )


def oof_auc(X, y, groups):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y)
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    used, skipped = 0, 0
    for tr, te in gkf.split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2:
            skipped += 1
            continue
        # An extremely low-coverage EXEC column (e.g. cosigner_count_matches,
        # <0.1% defined) can be ALL-NaN within a single fold's training rows.
        # SimpleImputer(keep_empty_features=False, the sklearn default) then
        # drops it entirely; for a univariate X that leaves 0 features and
        # StandardScaler raises -- skip the fold instead of crashing.
        if not (~np.isnan(X[tr])).any(axis=0).any():
            skipped += 1
            continue
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
        used += 1
    mask = ~np.isnan(oof)
    if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
        return None, used, skipped
    return float(roc_auc_score(y[mask], oof[mask])), used, skipped


def run_cell(cell, cfg):
    pop = pd.read_csv(cfg["path"])
    feat = pd.read_parquet(OUT_ROOT / cell / "features.parquet")
    df = pop.merge(feat, left_on=cfg["id_col"], right_on=cfg["id_col"], how="inner")
    assert len(df) == len(pop), f"{cell}: feature join dropped rows ({len(df)} vs {len(pop)})"

    y = df[cfg["y_col"]].astype(int).to_numpy()
    groups = df[cfg["docket_col"]].astype(str).to_numpy()
    texts = df[cfg["text_col"]].fillna("").astype(str).tolist()

    V = np.array([[d[n] for n in V_NAMES] for d in (v_features(t) for t in texts)], dtype=float)
    EXEC = df[EXEC_COLS].to_numpy(dtype=float)
    SURFACE = df[SURFACE_COLS].to_numpy(dtype=float)
    VEXEC = np.column_stack([V, EXEC])

    result = {"n": len(df), "n_dockets": int(pd.Series(groups).nunique()),
              "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())}

    for name, X in [("EXEC_alone", EXEC), ("SURFACE_alone", SURFACE),
                     ("V_alone", V), ("V_plus_EXEC", VEXEC)]:
        auc, used, skipped = oof_auc(X, y, groups)
        result[name] = dict(auc=auc, folds_used=used, folds_skipped=skipped,
                             n_features=X.shape[1])

    result["univariate_EXEC"] = {}
    for col in EXEC_COLS:
        auc, used, skipped = oof_auc(df[[col]].to_numpy(dtype=float), y, groups)
        coverage = float(df[col].notna().mean())
        result["univariate_EXEC"][col] = dict(auc=auc, folds_used=used, folds_skipped=skipped,
                                                coverage=coverage)

    return result


def main():
    out = {}
    for cell, cfg in CELL_POPULATIONS.items():
        print(f"[readout] running {cell} ...")
        out[cell] = run_cell(cell, cfg)
        print(json.dumps(out[cell], indent=2))

    out_path = OUT_ROOT / "readout.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[readout] -> {out_path}")


if __name__ == "__main__":
    main()
