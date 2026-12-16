#!/usr/bin/env python3
"""Standardized group-bootstrap CIs for every cell with a *_va_oof.npz.

For each cell: 95% percentile CIs (3000 group-resampled draws) for the V, A,
and VA out-of-fold AUCs, plus the paired deltas A-V and VA-V computed on the
SAME draw (so delta CIs respect row pairing). Groups = the cell's declared
grouping unit (question / subreddit-pseudo-group / etc., as stored in the npz).

Output: results/standard_cis_B3000.json + a markdown table on stdout.
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
B = 3000
SEED = 20260903


def cell_cis(path):
    z = np.load(path, allow_pickle=True)
    y = z["y"].astype(int)
    groups = np.array([str(g) for g in z["groups"]])
    arms = {k: z[k] for k in ("V_nl", "A_nl", "VA_nl") if k in z.files}
    uniq = np.unique(groups)
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(SEED)
    stats = {k: [] for k in arms}
    stats["A-V"] = []
    stats["VA-V"] = []
    for _ in range(B):
        gs = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in gs])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals = {}
        for k, p in arms.items():
            vals[k] = roc_auc_score(yy, p[idx])
            stats[k].append(vals[k])
        if "A_nl" in vals and "V_nl" in vals:
            stats["A-V"].append(vals["A_nl"] - vals["V_nl"])
        if "VA_nl" in vals and "V_nl" in vals:
            stats["VA-V"].append(vals["VA_nl"] - vals["V_nl"])
    out = {"n": int(len(y)), "n_groups": int(len(uniq))}
    for k, v in stats.items():
        if not v:
            continue
        a = np.array(v)
        key = k.replace("_nl", "")
        out[key] = {"point": float(roc_auc_score(y, arms[k])) if k in arms else None,
                    "lo": float(np.percentile(a, 2.5)),
                    "hi": float(np.percentile(a, 97.5))}
    return out


def main():
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    table = {}
    for f in sorted(glob.glob(os.path.join(R, "*_va_oof.npz"))):
        cell = os.path.basename(f).replace("_va_oof.npz", "")
        if only and not any(o in cell for o in only):
            continue
        try:
            table[cell] = cell_cis(f)
            c = table[cell]
            row = " | ".join(
                f"{k} {c[k]['point']:.3f} [{c[k]['lo']:.3f},{c[k]['hi']:.3f}]"
                for k in ("V", "A", "VA") if k in c and c[k]["point"] is not None)
            dv = c.get("VA-V")
            dtxt = f" | dVA-V [{dv['lo']:+.3f},{dv['hi']:+.3f}]" if dv else ""
            print(f"{cell:44s} n={c['n']:6d} g={c['n_groups']:5d}  {row}{dtxt}",
                  flush=True)
        except Exception as e:
            print(f"{cell}: FAILED {e}", flush=True)
    with open(os.path.join(R, "standard_cis_B3000.json"), "w") as fh:
        json.dump(table, fh, indent=1)
    print(f"\nsaved {len(table)} cells -> results/standard_cis_B3000.json\nSTANDARD_CIS_DONE")


if __name__ == "__main__":
    main()
