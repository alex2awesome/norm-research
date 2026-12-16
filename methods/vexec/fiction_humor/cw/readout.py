#!/usr/bin/env python3
"""READOUT (no tuning) for the WritingPrompts community cell (cw_community):
5-fold GroupKFold (group = prompt_id) OOF AUC for (i) EXEC alone, (ii) EXEC
restricted to rows with >=1 applicable check, (iii) existing V alone, (iv)
V + EXEC, plus univariate AUC per EXEC column and the coverage funnel.

Existing V: outputs/rob1e_cw/cw_gemma4_record_scores.npz -- the 15 SURFACE V
columns (v_names), scored by Gemma-4, for the same 7,008-row honest
population, id-aligned. cw_ext_scores.npz (6,600 rows, eval+test only) is
reported alongside for reference but the rob1e bank is used for V+EXEC
because it covers the full 7,008-row population 1:1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, oof_auc, save_json, univariate_auc  # noqa: E402

CELL = "cw_community"
V_BANK_PATH = REPO_ROOT / "outputs/rob1e_cw/cw_gemma4_record_scores.npz"
V_BANK_ALT_PATH = REPO_ROOT / "methods/taste_decomposition/closure/cw_community/cw_ext_scores.npz"

EXEC_COLS = ["share_constraints_satisfied", "any_constraint_violated"]
SURFACE_COLS = ["n_constraints_detected", "n_constraints_checkable"]


def main():
    OUT = out_dir(CELL)
    feat = pd.read_parquet(OUT / "features.parquet")
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_rows": n, "n_groups": int(feat["group"].nunique()),
        "cv": "GroupKFold(n_splits=5), group=prompt_id",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS, "surface_cols_used": SURFACE_COLS,
    }

    uni = {c: univariate_auc(feat[c].values, y) for c in EXEC_COLS}
    result["univariate_auc_per_exec_col"] = uni

    auc_exec, _ = oof_auc(feat[EXEC_COLS].fillna(0).values, y, groups)
    result["auc_EXEC_alone"] = auc_exec

    applicable = feat["has_checkable_constraint"].values
    n_applicable = int(applicable.sum())
    result["restricted_to_applicable"] = {
        "n_rows": n_applicable,
        "n_groups": int(feat.loc[applicable, "group"].nunique()),
        "label_balance": feat.loc[applicable, "judgement"].value_counts().to_dict(),
    }
    if n_applicable >= 20 and feat.loc[applicable, "group"].nunique() >= 5:
        auc_sub, _ = oof_auc(feat.loc[applicable, EXEC_COLS].values,
                              feat.loc[applicable, "judgement"].values,
                              feat.loc[applicable, "group"].values)
        result["auc_EXEC_restricted_to_applicable"] = auc_sub
    else:
        result["auc_EXEC_restricted_to_applicable"] = None
        result["restricted_to_applicable"]["note"] = (
            f"only {n_applicable} rows have >=1 checkable constraint -- too few "
            "for a stable 5-fold GroupKFold AUC; univariate AUC on this subset is not meaningful either"
        )

    auc_surf, _ = oof_auc(feat[SURFACE_COLS].values, y, groups)
    result["auc_SURFACE_alone"] = auc_surf

    # existing V (rob1e Gemma-4 bank; 15 SURFACE columns, all 7,008 rows)
    d = np.load(V_BANK_PATH, allow_pickle=True)
    v_ids = np.asarray(d["ids"]).astype(str)
    V = d["V"]
    v_names = list(d["v_names"])
    v_map = {i: row for i, row in zip(v_ids, V)}
    feat_ids = feat["id"].astype(str).values
    matched = np.array([i in v_map for i in feat_ids])
    n_matched = int(matched.sum())
    result["existing_V_bank"] = {
        "path": str(V_BANK_PATH.relative_to(REPO_ROOT)), "n_features": len(v_names),
        "v_names": v_names, "n_matched_ids": n_matched, "n_total": n,
        "note": "rob1e_cw Gemma-4-scored bank; the SURFACE 15-column V module "
                "(datasets/creative-writing/... via methods/taste_decomposition/"
                "closure/cw_community); all rows matched by construction (same population).",
    }
    if n_matched == n:
        Vmat = np.vstack([v_map[i] for i in feat_ids])
        auc_v, _ = oof_auc(Vmat, y, groups)
        result["auc_V_alone"] = auc_v
        Vexec = np.hstack([Vmat, feat[EXEC_COLS].fillna(0).values])
        auc_vexec, _ = oof_auc(Vexec, y, groups)
        result["auc_V_plus_EXEC"] = auc_vexec
    else:
        result["existing_V_bank"]["note"] += " id mismatch -- (iv)/(v) skipped"

    # alternate V bank (cw_ext_scores.npz, 6,600 rows, eval+test only) for reference
    if V_BANK_ALT_PATH.exists():
        d2 = np.load(V_BANK_ALT_PATH, allow_pickle=True)
        alt_ids = np.asarray(d2["ids"]).astype(str)
        result["alt_V_bank_reference"] = {
            "path": str(V_BANK_ALT_PATH.relative_to(REPO_ROOT)),
            "n_rows": int(len(alt_ids)),
            "note": "eval+test only (no train rows); not used for the readout above, "
                    "reported for cross-reference against rob1e_cw only",
        }

    funnel_path = OUT / "funnel.json"
    if funnel_path.exists():
        import json
        result["funnel"] = json.loads(funnel_path.read_text())

    save_json(OUT / "readout.json", result)
    print(f"[{CELL}] auc_EXEC_alone={auc_exec} auc_SURFACE_alone={auc_surf} "
          f"auc_V_alone={result.get('auc_V_alone')} auc_V_plus_EXEC={result.get('auc_V_plus_EXEC')}")


if __name__ == "__main__":
    main()
