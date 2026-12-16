#!/usr/bin/env python3
"""READOUT for hashtagwars_curated. Existing V: outputs/va_gemma_banks/
hashtagwars_shard{0..7}.npz (20 SURFACE V columns), id-aligned via `row_id`.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, oof_auc, save_json, univariate_auc  # noqa: E402

CELL = "hashtagwars_curated"
V_BANK_GLOB = str(REPO_ROOT / "outputs/va_gemma_banks/hashtagwars_shard*.npz")

EXEC_COLS = ["entity_resolves"]
SURFACE_COLS = ["n_hits", "is_entity_category"]


def load_v_bank():
    ids_all, V_all, v_names = [], [], None
    for f in sorted(glob.glob(V_BANK_GLOB)):
        d = np.load(f, allow_pickle=True)
        ids_all.append(np.asarray(d["ids"]).astype(str))
        V_all.append(d["V"])
        if v_names is None:
            v_names = list(d["v_names"])
    return np.concatenate(ids_all), np.concatenate(V_all, axis=0), v_names


def main():
    OUT = out_dir(CELL)
    feat = pd.read_parquet(OUT / "features.parquet")
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    feat["entity_resolves_num"] = feat["entity_resolves"].astype(float)
    feat["is_entity_category_num"] = feat["is_entity_category"].astype(float)
    feat["n_hits_num"] = feat["n_hits"].astype(float)

    result = {
        "n_rows": n, "n_groups": int(feat["group"].nunique()),
        "cv": "GroupKFold(n_splits=5), group=contest category",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS, "surface_cols_used": SURFACE_COLS,
    }

    uni = {"entity_resolves": univariate_auc(feat["entity_resolves_num"].values, y)}
    result["univariate_auc_per_exec_col"] = uni

    auc_exec, _ = oof_auc(feat[["entity_resolves_num"]].fillna(0).values, y, groups)
    result["auc_EXEC_alone"] = auc_exec

    applicable = feat["is_entity_category"].values.astype(bool) & feat["candidate_title"].notna().values
    n_applicable = int(applicable.sum())
    result["restricted_to_applicable"] = {
        "n_rows": n_applicable, "n_groups": int(feat.loc[applicable, "group"].nunique()),
        "label_balance": feat.loc[applicable, "judgement"].value_counts().to_dict(),
    }
    if n_applicable >= 20 and feat.loc[applicable, "group"].nunique() >= 5:
        auc_sub, _ = oof_auc(feat.loc[applicable, ["entity_resolves_num"]].fillna(0).values,
                              feat.loc[applicable, "judgement"].values,
                              feat.loc[applicable, "group"].values)
        result["auc_EXEC_restricted_to_applicable"] = auc_sub
    else:
        result["auc_EXEC_restricted_to_applicable"] = None

    auc_surf, _ = oof_auc(feat[["n_hits_num", "is_entity_category_num"]].fillna(0).values, y, groups)
    result["auc_SURFACE_alone"] = auc_surf

    v_ids, V, v_names = load_v_bank()
    v_map = {i: row for i, row in zip(v_ids, V)}
    feat_ids = feat["row_id"].astype(str).values
    matched = np.array([i in v_map for i in feat_ids])
    n_matched = int(matched.sum())
    result["existing_V_bank"] = {
        "path": "outputs/va_gemma_banks/hashtagwars_shard*.npz",
        "n_features": len(v_names), "v_names": v_names,
        "n_matched_ids": n_matched, "n_total": n,
    }
    if n_matched == n:
        Vmat = np.vstack([v_map[i] for i in feat_ids])
        auc_v, _ = oof_auc(Vmat, y, groups)
        result["auc_V_alone"] = auc_v
        Vexec = np.hstack([Vmat, feat[["entity_resolves_num"]].fillna(0).values])
        auc_vexec, _ = oof_auc(Vexec, y, groups)
        result["auc_V_plus_EXEC"] = auc_vexec
    else:
        result["existing_V_bank"]["note"] = (
            f"id mismatch -- only {n_matched}/{n} row_ids found in the bank; "
            "the bank is a curated subset of `dense_standard/data.csv` (same construction); "
            "(iv)/(v) computed on the matched subset only" if n_matched > 0 else
            "no ids matched -- (iv)/(v) skipped"
        )
        if n_matched > 0:
            sub_mask = matched
            Vmat = np.vstack([v_map[i] for i in feat_ids[sub_mask]])
            auc_v, _ = oof_auc(Vmat, y[sub_mask], groups[sub_mask])
            result["auc_V_alone"] = auc_v
            Vexec = np.hstack([Vmat, feat.loc[sub_mask, ["entity_resolves_num"]].fillna(0).values])
            auc_vexec, _ = oof_auc(Vexec, y[sub_mask], groups[sub_mask])
            result["auc_V_plus_EXEC"] = auc_vexec

    funnel_path = OUT / "funnel.json"
    if funnel_path.exists():
        result["funnel"] = json.loads(funnel_path.read_text())

    save_json(OUT / "readout.json", result)
    print(f"[{CELL}] auc_EXEC_alone={auc_exec} auc_SURFACE_alone={auc_surf} "
          f"auc_V_alone={result.get('auc_V_alone')} auc_V_plus_EXEC={result.get('auc_V_plus_EXEC')}")


if __name__ == "__main__":
    main()
