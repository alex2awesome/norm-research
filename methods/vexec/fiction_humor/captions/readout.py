#!/usr/bin/env python3
"""READOUT for caption_finalist. No checkable constraint exists for this
cell (funnel.json: "none stated"), so EXEC-alone / EXEC-restricted /
V+EXEC are degenerate by construction and reported as such -- this script
still runs the full harness for consistency with the other three cells and
still computes V-alone (existing V bank) as a reference point.

Existing V: datasets/humor/caption_multiy/cap_scores_shard{0..4}.npz (16
SURFACE V columns). ids are `doc_id = f"{contest}_{sha1(text)[:12]}"`
(verified 2026-09-11: 100% of the population's rows match this scheme,
0/18838 for md5).
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, oof_auc, save_json  # noqa: E402

CELL = "caption_finalist"
POPULATION_PATH = REPO_ROOT / "datasets/humor/caption_multiy/caption_contest_v2.jsonl"
V_BANK_GLOB = str(REPO_ROOT / "datasets/humor/caption_multiy/cap_scores_shard*.npz")


def load_v_bank():
    ids_all, V_all, v_names = [], [], None
    for f in sorted(glob.glob(V_BANK_GLOB)):
        d = np.load(f, allow_pickle=True)
        ids_all.append(np.asarray(d["doc_id"]).astype(str))
        V_all.append(d["V"])
        if v_names is None:
            v_names = list(d["v_names"])
    ids = np.concatenate(ids_all)
    V = np.concatenate(V_all, axis=0)
    # de-dupe on first occurrence (18,853 rows across shards vs 18,838 in the
    # jsonl population -- 15 duplicate doc_ids from hash collisions/reruns)
    seen = {}
    for i, row_id in enumerate(ids):
        seen.setdefault(row_id, i)
    keep_idx = np.array(list(seen.values()))
    return ids[keep_idx], V[keep_idx], v_names


def main():
    OUT = out_dir(CELL)
    feat = pd.read_parquet(OUT / "features.parquet")
    df_text = pd.read_json(POPULATION_PATH, lines=True)
    feat["doc_id"] = (df_text["contest"].astype(str) + "_" +
                       df_text["text"].map(lambda t: hashlib.sha1(str(t).encode("utf-8")).hexdigest()[:12]))
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_rows": n, "n_groups": int(feat["group"].nunique()),
        "cv": "GroupKFold(n_splits=5), group=contest",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": ["share_constraints_satisfied"], "surface_cols_used": ["n_constraints_detected"],
        "note": "no checkable constraint exists for this cell (see funnel.json) -- "
                "EXEC columns are constant/all-NaN by construction.",
        "auc_EXEC_alone": None,
        "auc_EXEC_restricted_to_applicable": None,
        "restricted_to_applicable": {"n_rows": 0},
        "auc_SURFACE_alone": None,
    }

    v_ids, V, v_names = load_v_bank()
    v_map = {i: row for i, row in zip(v_ids, V)}
    feat_ids = feat["doc_id"].astype(str).values
    matched = np.array([i in v_map for i in feat_ids])
    n_matched = int(matched.sum())
    result["existing_V_bank"] = {
        "path": "datasets/humor/caption_multiy/cap_scores_shard*.npz",
        "n_features": len(v_names), "v_names": v_names, "n_matched_ids": n_matched, "n_total": n,
    }
    if n_matched == n:
        Vmat = np.vstack([v_map[i] for i in feat_ids])
        auc_v, _ = oof_auc(Vmat, y, groups)
        result["auc_V_alone"] = auc_v
        result["auc_V_plus_EXEC"] = auc_v  # EXEC contributes nothing (no checkable rows)
    else:
        result["existing_V_bank"]["note"] = f"only {n_matched}/{n} ids matched"

    funnel_path = OUT / "funnel.json"
    if funnel_path.exists():
        result["funnel"] = json.loads(funnel_path.read_text())

    save_json(OUT / "readout.json", result)
    print(f"[{CELL}] auc_V_alone={result.get('auc_V_alone')} (EXEC: none stated -- see funnel.json)")


if __name__ == "__main__":
    main()
