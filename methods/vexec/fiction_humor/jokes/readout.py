#!/usr/bin/env python3
"""READOUT for jokes_community. Existing V: outputs/va_gemma_banks_scaleupC/
jokes_community_shard{0..7}.npz (27 SURFACE V columns), id-aligned to the
16,000-row population 1:1.

Since n_exact_duplicates_in_corpus is 0 for every row (see funnel.json --
zero exact duplicates found in the whole corpus), EXEC-alone and V+EXEC are
computed but are expected/reported as degenerate (a constant column carries
no signal); this is reported explicitly rather than silently omitted.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, oof_auc, save_json, univariate_auc  # noqa: E402

CELL = "jokes_community"
V_BANK_GLOB = str(REPO_ROOT / "outputs/va_gemma_banks_scaleupC/jokes_community_shard*.npz")

EXEC_COLS = ["n_exact_duplicates_in_corpus"]


def load_v_bank():
    ids_all, groups_all, V_all, v_names = [], [], [], None
    for f in sorted(glob.glob(V_BANK_GLOB)):
        d = np.load(f, allow_pickle=True)
        ids_all.append(np.asarray(d["ids"]).astype(str))
        V_all.append(d["V"])
        if v_names is None:
            v_names = list(d["v_names"])
    ids = np.concatenate(ids_all)
    V = np.concatenate(V_all, axis=0)
    return ids, V, v_names


def main():
    OUT = out_dir(CELL)
    feat = pd.read_parquet(OUT / "features.parquet")
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_rows": n, "n_groups": int(feat["group"].nunique()),
        "cv": "GroupKFold(n_splits=5), group=LDA topic",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS, "surface_cols_used": [],
        "note": "n_exact_duplicates_in_corpus is 0 for all 16,000 rows (funnel.json) -- a "
                "constant column; the AUCs below are reported for completeness, not as evidence.",
    }

    uni = {c: univariate_auc(feat[c].values.astype(float), y) for c in EXEC_COLS}
    result["univariate_auc_per_exec_col"] = uni

    auc_exec, _ = oof_auc(feat[EXEC_COLS].values, y, groups)
    result["auc_EXEC_alone"] = auc_exec

    applicable = feat["is_exact_duplicate"].values
    n_applicable = int(applicable.sum())
    result["restricted_to_applicable"] = {
        "n_rows": n_applicable,
        "note": "0 rows are exact duplicates -- 'restricted to applicable' is empty by construction",
    }
    result["auc_EXEC_restricted_to_applicable"] = None

    v_ids, V, v_names = load_v_bank()
    v_map = {i: row for i, row in zip(v_ids, V)}
    feat_ids = feat["id"].astype(str).values
    matched = np.array([i in v_map for i in feat_ids])
    n_matched = int(matched.sum())
    result["existing_V_bank"] = {
        "path": "outputs/va_gemma_banks_scaleupC/jokes_community_shard*.npz",
        "n_features": len(v_names), "v_names": v_names,
        "n_matched_ids": n_matched, "n_total": n,
    }
    if n_matched == n:
        Vmat = np.vstack([v_map[i] for i in feat_ids])
        auc_v, _ = oof_auc(Vmat, y, groups)
        result["auc_V_alone"] = auc_v
        Vexec = np.hstack([Vmat, feat[EXEC_COLS].values.astype(float)])
        auc_vexec, _ = oof_auc(Vexec, y, groups)
        result["auc_V_plus_EXEC"] = auc_vexec
    else:
        result["existing_V_bank"]["note"] = "id mismatch -- (iv)/(v) skipped"

    funnel_path = OUT / "funnel.json"
    if funnel_path.exists():
        import json
        result["funnel"] = json.loads(funnel_path.read_text())

    save_json(OUT / "readout.json", result)
    print(f"[{CELL}] auc_EXEC_alone={auc_exec} auc_V_alone={result.get('auc_V_alone')} "
          f"auc_V_plus_EXEC={result.get('auc_V_plus_EXEC')}")


if __name__ == "__main__":
    main()
