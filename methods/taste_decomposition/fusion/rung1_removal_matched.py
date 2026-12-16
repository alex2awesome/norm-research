#!/usr/bin/env python3
"""RUNG 1 ADDENDUM C — criterion removal at matched induced gap (2026-09-11).

Reviewer point p.10a: the criterion-removal experiment is unsurprising if
removing predictive features reduces selection accuracy; this addendum tests
what it adds beyond the relationship between prediction quality and
selection quality.

Design: the dose-response (ADDENDUM B) ablated the bank to RANDOM k-subsets.
Here, for the same k ladder, we ablate three ways and compare regret at the
SAME induced gap:
  top   : REMOVE the k most predictive criteria (univariate |AUC-.5| on the
          E frame; keep the rest)
  bottom: remove the k least predictive criteria (keep the rest)
  random: remove k random criteria (N_REPS draws)
If selection quality were a function of prediction quality alone, regret
would sit on one curve against the induced gap regardless of WHICH criteria
were removed.  A separation between "top" and "random" at matched gap means
selection quality depends on which stated criteria are present, i.e. the
lost articulated signal is concentrated where selections are decided.
Also records the full-model edge on the swapped groups (dense_wins/bank_wins)
per arm, which tells whether the full model's advantage routes through the
removed criteria.

Conventions inherited verbatim from rung1_dose_response.py / rung1_selection_regret.py
(E frame, fit_arm stack, seed-0 OOF, decidable-group / pairwise fallback).
CPU only. Usage: python3 rung1_removal_matched.py [--cell C ...]
"""
from __future__ import annotations
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec); sys.modules[alias] = m; spec.loader.exec_module(m); return m

DR = _mod(HERE / "rung1_dose_response.py", "rung1_dose_response_rm")
R1, F2, fit_arm = DR.R1, DR.F2, DR.fit_arm
K_LADDER = (4, 8, 16, 32)   # number of criteria REMOVED
N_REPS = 3

def univariate_importance(bank, y):
    imp = np.zeros(bank.shape[1])
    for j in range(bank.shape[1]):
        col = bank[:, j]; ok = np.isfinite(col)
        if ok.sum() < 20 or len(np.unique(y[ok])) < 2 or np.nanstd(col) == 0: imp[j] = 0; continue
        imp[j] = abs(roc_auc_score(y[ok], col[ok]) - .5)
    return imp

def run_cell(cell, seed=20260911):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _n, _j = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y); t = np.asarray(dense, float); p = bank.shape[1]
    gidx = R1.group_indices(np.asarray(groups))
    dec = [np.array(ix) for ix in gidx.values() if len(ix) >= 2 and 0 < y[ix].sum() < len(ix)]
    pairwise = len(dec) <= 1
    stats = ((lambda b_: DR.pairwise_stats(y, b_, t)) if pairwise else (lambda b_: DR.grouped_stats(dec, y, b_, t)))
    auc_dense = float(roc_auc_score(y, t))
    imp = univariate_importance(bank, y); order = np.argsort(-imp)
    rng = np.random.default_rng(seed)
    points = []
    def fit(cols, arm, k, rep=0):
        r = fit_arm(meta["family"], bank[:, cols], dense, y, groups, gbm_seeds=(0,))
        b = r["_oof_VA_nl0"]; auc_k = float(r["VA_nl_seeds"][0]); s = stats(b)
        gap = (auc_dense - auc_k) / (auc_dense - .5)
        pt = dict(arm=arm, k_removed=int(k), rep=rep, n_kept=int(len(cols)), auc_bank=auc_k, gap=float(gap), **s)
        points.append(pt)
        print(f"  [{cell}] {arm:6s} k={k:>3d} rep={rep} kept={len(cols)} auc={auc_k:.3f} gap={gap:+.3f} regret={s['regret']:+.4f} swap={s['swap_rate']:.2f}", flush=True)
    fit(np.arange(p), "full", 0)
    for k in [k for k in K_LADDER if k < p - 2]:
        fit(np.sort(order[k:]), "top", k)
        fit(np.sort(order[:p - k]), "bottom", k)
        for rep in range(N_REPS):
            fit(np.sort(rng.choice(p, p - k, replace=False)), "random", k, rep)
    out = dict(cell=cell, design="rung1 ADDENDUM C: removal at matched gap (top/bottom/random), 2026-09-11; conventions of rung1_dose_response.py, gbm seed-0",
               mode="pairwise" if pairwise else "grouped", n_E=int(len(y)), n_criteria=int(p), auc_dense=auc_dense,
               importance=imp.tolist(), k_ladder=[k for k in K_LADDER if k < p - 2], points=points, runtime_sec=time.time() - t0)
    (RESULTS / f"rung1_removal_matched_{cell}.json").write_text(json.dumps(out, indent=1))
    print(f"[{cell}] done {len(points)} points {out['runtime_sec']:.0f}s", flush=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", nargs="*", default=sorted(R1.REL_GAP)); a = ap.parse_args()
    for c in a.cell:
        if (RESULTS / f"rung1_removal_matched_{c}.json").exists(): print(f"[{c}] exists, skip"); continue
        try: run_cell(c)
        except Exception as e: print(f"[{c}] FAILED {type(e).__name__}: {e}", flush=True)
    print("RUNG1_REMOVAL_MATCHED_DONE", flush=True)

if __name__ == "__main__":
    main()
