#!/usr/bin/env python3
"""Placebo residualisation: how much of the dense-decay 'Residual AUC (all K)' drop is
first-stage ESTIMATION NOISE rather than removed nuisance signal.

For each cell, the nuisance block's rows are permuted within groups (singleton groups
permuted jointly), so N keeps its own covariance and group-level structure but has
no row-level relation to the dense score; the archived cross-fitted OLS partial-out
(fusion/f2_dense_decay.residual_auc_oof, same GroupKFold(5)) and the GBT partial-out
are then applied to the permuted block and the residual's AUC is read.  Under this
null the only thing residualisation can do is inject prediction noise; the AUC drop
it produces is the noise floor of the design, to be compared with the archived drop.

Also reports var(residual)/var(dense) for the real and placebo residuals (a partial-out
that REMOVES variance shrinks this ratio below 1; one that injects noise pushes it
above 1) and the OOF R2 of dense on N (linear / GBT) for reference.

CPU only.  Usage: python3 placebo_residual.py --cell ALL
Output: results/nuisance_probes_2026-09-11/placebo_residual_<cell>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nuisance_probes as NP  # noqa: E402

N_PERM = 20
N_PERM_GBT = 10


def perm_rows_within_groups(N, groups, rng):
    idx = NP.perm_within_groups(np.arange(len(N)), groups, rng)
    return N[idx]


def run_cell(cell):
    t0 = time.time()
    outp = NP.OUT / f"placebo_residual_{cell}.json"
    if outp.exists():
        print(f"[{cell}] exists, skipping", flush=True)
        return
    dense, y, groups, N, names, meta = NP.load_inputs(cell)
    folds = NP.folds_for(y, groups)
    auc0 = float(roc_auc_score(y, dense))
    r_lin = NP.linear_residual_oof(dense, N, folds)
    auc_lin = float(roc_auc_score(y, r_lin))
    g_pred = NP.oof_predict("gbt", "reg", N, dense, folds, groups)
    r_gbt = dense - g_pred
    auc_gbt = float(roc_auc_score(y, r_gbt))
    # two-stage (r_lin - h(N -> r)) real readouts, nested exactly as in nuisance_probes
    R_tr, _r = NP.nested_residuals(dense, N, folds, groups)
    h_gbt = NP._dirB_predict("gbt", N, R_tr, r_lin, folds, groups)
    h_mlp = NP._dirB_predict("mlp", N, R_tr, r_lin, folds, groups)
    auc_2s_gbt = float(roc_auc_score(y, r_lin - h_gbt))
    auc_2s_mlp = float(roc_auc_score(y, r_lin - h_mlp))
    rng = np.random.default_rng(20260911)
    pl_lin, pl_gbt, vr_lin, vr_gbt, pl_2s_gbt, pl_2s_mlp = [], [], [], [], [], []
    for p in range(N_PERM):
        Np = perm_rows_within_groups(N, groups, rng)
        rp = NP.linear_residual_oof(dense, Np, folds)
        pl_lin.append(float(roc_auc_score(y, rp)))
        vr_lin.append(float(rp.var() / dense.var()))
        if p < N_PERM_GBT:
            rg = dense - NP.oof_predict("gbt", "reg", Np, dense, folds, groups, seed=p)
            pl_gbt.append(float(roc_auc_score(y, rg)))
            vr_gbt.append(float(rg.var() / dense.var()))
            # two-stage placebo: subtract an h fit on a row-permuted block (same
            # complexity, no row-level information) from the REAL r_lin
            hp = NP._dirB_predict("gbt", Np, R_tr, r_lin, folds, groups, seed=p)
            pl_2s_gbt.append(float(roc_auc_score(y, r_lin - hp)))
            if p < N_PERM_GBT // 2:
                hm = NP._dirB_predict("mlp", Np, R_tr, r_lin, folds, groups, seed=p)
                pl_2s_mlp.append(float(roc_auc_score(y, r_lin - hm)))
    pl_lin, pl_gbt = np.array(pl_lin), np.array(pl_gbt)
    pl_2s_gbt, pl_2s_mlp = np.array(pl_2s_gbt), np.array(pl_2s_mlp)
    out = {
        "cell": cell, "n_E": int(len(y)), "K": int(N.shape[1]),
        "n_groups": int(len(np.unique(groups))),
        "dense_auc": auc0,
        "residual_auc_linear_allK": auc_lin,
        "residual_auc_gbt_allK": auc_gbt,
        "drop_linear": auc0 - auc_lin, "drop_gbt": auc0 - auc_gbt,
        "placebo_linear": {"auc_mean": float(pl_lin.mean()), "auc_sd": float(pl_lin.std()),
                           "drop_mean": float(auc0 - pl_lin.mean()),
                           "drop_p95": float(auc0 - np.percentile(pl_lin, 5)),
                           "n_perm": N_PERM},
        "placebo_gbt": {"auc_mean": float(pl_gbt.mean()), "auc_sd": float(pl_gbt.std()),
                        "drop_mean": float(auc0 - pl_gbt.mean()),
                        "drop_p95": float(auc0 - np.percentile(pl_gbt, 5)),
                        "n_perm": N_PERM_GBT},
        "two_stage": {
            "auc_rlin_minus_gbt": auc_2s_gbt, "auc_rlin_minus_mlp": auc_2s_mlp,
            "placebo_gbt": {"auc_mean": float(pl_2s_gbt.mean()), "auc_sd": float(pl_2s_gbt.std()),
                            "n_perm": int(len(pl_2s_gbt))},
            "placebo_mlp": {"auc_mean": float(pl_2s_mlp.mean()), "auc_sd": float(pl_2s_mlp.std()),
                            "n_perm": int(len(pl_2s_mlp))},
            "excess_drop_gbt_vs_placebo": float(pl_2s_gbt.mean() - auc_2s_gbt),
            "excess_drop_mlp_vs_placebo": float(pl_2s_mlp.mean() - auc_2s_mlp),
            "reading": "real two-stage AUC minus placebo two-stage AUC = the part of the "
                       "two-stage drop attributable to nuisance information rather than to "
                       "the noise of subtracting a non-informative fit"},
        "var_ratio": {"real_linear": float(r_lin.var() / dense.var()),
                      "real_gbt": float(r_gbt.var() / dense.var()),
                      "placebo_linear_mean": float(np.mean(vr_lin)),
                      "placebo_gbt_mean": float(np.mean(vr_gbt))},
        "oof_R2_dense_on_N": {
            "linear": NP.score("reg", dense, NP.oof_predict("linear", "reg", N, dense, folds, groups)),
            "gbt": NP.score("reg", dense, g_pred)},
        "share_of_linear_drop_matched_by_placebo":
            (None if auc0 - auc_lin <= 0 else float((auc0 - pl_lin.mean()) / (auc0 - auc_lin))),
        "reading": ("placebo drop = AUC cost of residualising on a nuisance block with no "
                    "row-level relation to the dense score (same K, same folds): the "
                    "estimation-noise floor of the archived linear partial-out"),
        "runtime_sec": time.time() - t0,
    }
    outp.write_text(json.dumps(out, indent=1))
    print(f"[{cell}] dense {auc0:.4f} | lin resid {auc_lin:.4f} (drop {auc0-auc_lin:+.4f}) "
          f"placebo-lin {pl_lin.mean():.4f}±{pl_lin.std():.4f} (drop {auc0-pl_lin.mean():+.4f}) | "
          f"gbt resid {auc_gbt:.4f} placebo-gbt {pl_gbt.mean():.4f} | var ratio real {out['var_ratio']['real_linear']:.3f} "
          f"placebo {out['var_ratio']['placebo_linear_mean']:.3f} | R2 dense~N lin {out['oof_R2_dense_on_N']['linear']:+.3f} "
          f"gbt {out['oof_R2_dense_on_N']['gbt']:+.3f} | 2-stage gbt {auc_2s_gbt:.4f} vs placebo "
          f"{pl_2s_gbt.mean():.4f}; mlp {auc_2s_mlp:.4f} vs placebo {pl_2s_mlp.mean():.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="ALL")
    a = ap.parse_args()
    for c in (NP.CELLS if a.cell == "ALL" else [a.cell]):
        try:
            run_cell(c)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[{c}] FAILED: {e}", flush=True)
    print("PLACEBO_DONE", flush=True)
