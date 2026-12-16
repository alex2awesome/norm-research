#!/usr/bin/env python3
"""ROB-1d — the empirical "infinite-capacity judge" bound.

Stacks ALL judges' criterion-score matrices (the Gemma-4-31B record + the six
ROB-1b sweep judges) into one articulated arm per cell and refits the identical
out-of-fold ladder. If a seven-family panel cannot beat the single record judge
by more than seed noise, judge-choice headroom for the A arm is empirically
bounded — the panel is a strictly richer instrument than ANY single judge.

Arms reported: record-only (reference), mean-ensemble (per-criterion mean over
judges), stack-ensemble (all judges' columns concatenated).
Runs locally on the synced bank matrices. Usage: python rob1_ensemble_judge.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import layer1_gemma_cells as L  # noqa: E402
import scaleupC_layer1 as SC  # noqa: E402
import so_votes_layer1 as SV  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
JUDGES = ["gemma4_record", "qwen14b", "phi4", "llama31_8b", "llama31_70b",
          "gemma2_9b", "mistral7b"]


def load_dir(d):
    Xs, ids = [], []
    for f in sorted(glob.glob(os.path.join(d, "*_shard*.npz"))):
        z = np.load(f, allow_pickle=True)
        Xs.append(z["X"])
        ids.append(z["ids"].astype(str))
    return np.vstack(Xs), np.concatenate(ids)


def main():
    out_all = {}
    for cell in ("mathse_bounty", "so_bounty"):
        # reference frame = the record ladder artifacts (ids/y/groups/V arm)
        meta, A_rec, V, groups, shard, ids = SC.load_scaleupC_bank(
            cell, out=Path(REPO) / f"outputs/va_gemma_banks_{cell}")
        y = np.array(meta["ys"]["bounty"], dtype=float).astype(int)
        ids = np.array([str(i) for i in ids])
        mats = {"gemma4_record": (A_rec, ids)}
        pos = {i: k for k, i in enumerate(ids)}
        for j in JUDGES[1:]:
            d = os.path.join(REPO, f"outputs/rob1_{j}_banks_{cell}")
            Xj, idj = load_dir(d)
            assert set(idj) == set(ids), f"{cell}/{j}: id set mismatch"
            order = np.empty(len(ids), dtype=int)
            for k, i in enumerate(idj):
                order[pos[i]] = k
            mats[j] = (Xj[order], ids)

        # impute NAs per judge with column means (the frozen ladder convention
        # is fold-safe imputation inside the estimator; for stacking we impute
        # once here and let the fold-internal standardization handle the rest)
        def imp(X):
            X = X.astype(float).copy()
            mu = np.nanmean(X, axis=0)
            bad = np.isnan(X)
            X[bad] = np.take(mu, np.where(bad)[1])
            return X

        stack = np.column_stack([imp(mats[j][0]) for j in JUDGES])
        meanens = np.nanmean(np.stack([mats[j][0] for j in JUDGES]), axis=0)
        meanens = imp(meanens)

        folds = L.outer_folds(len(y), groups, n_splits=5)
        res = {}
        for name, A in (("record", imp(A_rec)), ("mean_ens", meanens),
                        ("stack_ens", stack)):
            M = np.column_stack([V, A])
            lin_auc, _ = L.linear_oof_family1(M, y, groups, folds)
            gbm = [L.gbm_oof_family1(M, y, groups, folds, s)["oof"]
                   for s in L.GBM_SEEDS]
            nl = np.mean(gbm, axis=0)
            res[name] = {"VA_linear": float(lin_auc),
                         "VA_nl": float(roc_auc_score(y, nl)),
                         "n_features": int(M.shape[1])}
            print(f"[{cell}:{name}] linear {lin_auc:.4f} | nl "
                  f"{res[name]['VA_nl']:.4f} | feats {M.shape[1]}", flush=True)
        out_all[cell] = res
    p = os.path.join(HERE, "results", "rob1_ensemble_judge.json")
    json.dump(out_all, open(p, "w"), indent=1)
    print(f"saved -> {p}\nENSEMBLE_JUDGE_DONE")


if __name__ == "__main__":
    main()
