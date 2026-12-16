#!/usr/bin/env python3
"""Goodhart-direction ladder: per-item dump of the articulation ladder (2026-11-08).

Reruns the within-task dose-response refits of rung1_dose_response.py
(random k-criteria subsets of the bank, k in 4, 8, 16, 32, 64, all) and saves
the held-out score of EVERY item under every ladder model, so the direction of
each articulated model VA_k can be compared with the full model's direction.

Pass 1 replays the original ladder exactly (seed 20260827, 3 draws per k), so
its AUCs must match results/rung1_dose_response_<task>.json.  Pass 2 adds 3
more draws per k from a separate stream (seed 20261108) for power.

Per task, results/goodhart_ladder/<task>.npz holds
  y, groups, T (dense scores on the same rows),
  VA  (n x P)  held-out VA_k scores, seed-0 GBM, one column per ladder point,
  VAT (n x P)  held-out VA_k + T scores from the same fit,
and <task>.points.json the ladder points (k, draw, pass, columns, AUCs).
The full-bank point (k = all) carries the full VAT used as the full model.

CPU only.  Usage: python3 goodhart_ladder_dump.py --cell C [--no-extra]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "goodhart_ladder"


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


DR = _mod(HERE / "rung1_dose_response.py", "rung1_dose_response_gl")
R1, F2, fit_arm = DR.R1, DR.F2, DR.fit_arm
K_LADDER, N_REPS = DR.K_LADDER, DR.N_REPS


def save(cell, base, pts, VA, VAT):
    tmp = OUT / f"{cell}.tmp.npz"
    np.savez_compressed(tmp, VA=np.column_stack(VA), VAT=np.column_stack(VAT), **base)
    os.replace(tmp, OUT / f"{cell}.npz")
    (OUT / f"{cell}.points.json").write_text(json.dumps(pts, indent=1))


def run_cell(cell, extra=True):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _nuis, _join = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y)
    t = np.asarray(dense, float)
    p = bank.shape[1]
    base = dict(y=y, groups=np.asarray(groups).astype(str),
                ids=np.asarray(ids_E).astype(str), T=t)
    ks = [k for k in K_LADDER if k < p] + [p]
    plan = []
    rng = np.random.default_rng(20260827)          # pass 1: the original ladder
    for k in ks:
        for rep in range(N_REPS if k < p else 1):
            cols = (np.sort(rng.choice(p, k, replace=False)) if k < p
                    else np.arange(p))
            plan.append((1, k, rep, cols))
    if extra:
        rng2 = np.random.default_rng(20261108)     # pass 2: three more draws
        for k in ks[:-1]:
            for rep in range(N_REPS, 2 * N_REPS):
                plan.append((2, k, rep, np.sort(rng2.choice(p, k, replace=False))))
    pts, VA, VAT = [], [], []
    for (ps, k, rep, cols) in plan:
        r = fit_arm(meta["family"], bank[:, cols], dense, y, groups, gbm_seeds=(0,))
        VA.append(r["_oof_VA_nl0"]); VAT.append(r["_oof_VAT_nl0"])
        pts.append(dict(pass_=ps, k=int(k), rep=int(rep), cols=cols.tolist(),
                        auc_VA=float(r["VA_nl_seeds"][0]),
                        auc_VAT=float(r["VAT_nl_seeds"][0]),
                        auc_T=float(roc_auc_score(y, t)), n_criteria=int(p),
                        family=meta["family"]))
        save(cell, base, pts, VA, VAT)
        print(f"  [{cell}] pass{ps} k={k:>3d} rep={rep} VA={pts[-1]['auc_VA']:.3f} "
              f"VAT={pts[-1]['auc_VAT']:.3f} | {time.time() - t0:.0f}s", flush=True)
    print(f"[{cell}] done: {len(pts)} points, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs="+", required=True)
    ap.add_argument("--no-extra", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for cell in args.cell:
        run_cell(cell, extra=not args.no_extra)


if __name__ == "__main__":
    main()
