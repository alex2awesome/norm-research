#!/usr/bin/env python3
"""RUNG 1 ADDENDUM B — within-task regret dose-response (2026-08-27).

Motivation: the cross-task gap-vs-regret correlation is underpowered (n=11
cells, heterogeneous group designs; Spearman .15 n.s., EIV slope +.20 n.s.,
per-swap-cost slope +.70 with LR p=.04 but permutation p=.16 — see
scratchpad regret_reanalysis/regret_robustness, logged in notes). The
within-task design removes every between-task confound: ablate the bank to
random subsets of k criteria, re-run the frozen selection test per subset,
and trace regret as a function of the induced gap inside one cell.

Conventions inherited from rung1_selection_regret.py (design frozen
2026-08-21 §1 + ADDENDUM A): same E-frame, same fit_arm stack, seed-0 OOF
bank vector for decisions, same decidable-group / pairwise-fallback stats.
One deviation, for compute: gbm_seeds=(0,) instead of (0,1,2) — decisions
already use seed 0; the AUC recorded here is seed-0, labeled as such.

CPU only.  Usage: python3 rung1_dose_response.py [--cell C ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


R1 = _mod(HERE / "rung1_selection_regret.py", "rung1_selection_regret_dr")
F2 = R1.F2
fit_arm = R1.fit_arm

K_LADDER = (4, 8, 16, 32, 64)
N_REPS = 3


def grouped_stats(dec_groups, y, b, t):
    hb = hd = swaps = d_win = b_win = 0
    for ix in dec_groups:
        pb, pd = ix[np.argmax(b[ix])], ix[np.argmax(t[ix])]
        hb += y[pb]; hd += y[pd]
        if pb != pd:
            swaps += 1
            if y[pd] == 1 and y[pb] == 0: d_win += 1
            if y[pb] == 1 and y[pd] == 0: b_win += 1
    n = len(dec_groups)
    return dict(regret=(hd - hb) / n, swap_rate=swaps / n,
                dense_wins=d_win, bank_wins=b_win, n_decidable=n)


def pairwise_stats(y, b, t):
    s = R1.pair_stats(y, b, t)
    return dict(regret=s["regret"], swap_rate=s["swap_rate"],
                dense_wins=s["dense_wins_on_disagree"],
                bank_wins=s["bank_wins_on_disagree"],
                n_decidable=s["n_pairs"])


def run_cell(cell, seed=20260827):
    t_start = time.time()
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _nuis, _join = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y)
    t = np.asarray(dense, float)
    p = bank.shape[1]

    gidx = R1.group_indices(np.asarray(groups))
    dec = [np.array(ix) for ix in gidx.values()
           if len(ix) >= 2 and 0 < y[ix].sum() < len(ix)]
    pairwise = len(dec) <= 1
    stats = ((lambda b_: pairwise_stats(y, b_, t)) if pairwise
             else (lambda b_: grouped_stats(dec, y, b_, t)))

    from sklearn.metrics import roc_auc_score
    auc_dense = float(roc_auc_score(y, t))
    rng = np.random.default_rng(seed)
    points = []
    ks = [k for k in K_LADDER if k < p] + [p]
    for k in ks:
        for rep in range(N_REPS if k < p else 1):
            cols = np.sort(rng.choice(p, k, replace=False)) if k < p \
                   else np.arange(p)
            r = fit_arm(meta["family"], bank[:, cols], dense, y, groups,
                        gbm_seeds=(0,))
            b = r["_oof_VA_nl0"]
            auc_k = float(r["VA_nl_seeds"][0])
            s = stats(b)
            gap_k = (auc_dense - auc_k) / (auc_dense - .5)
            points.append(dict(k=int(k), rep=rep, auc_bank=auc_k,
                               gap=float(gap_k), **s))
            print(f"  [{cell}] k={k:>3d} rep={rep} auc={auc_k:.3f} "
                  f"gap={gap_k:+.3f} regret={s['regret']:+.4f} "
                  f"swap={s['swap_rate']:.2f}", flush=True)
    out = dict(cell=cell,
               design="rung1 ADDENDUM B: within-task dose-response, "
                      "2026-08-27; conventions of rung1_selection_regret.py, "
                      "gbm seed-0 only",
               mode="pairwise" if pairwise else "grouped",
               n_E=int(len(y)), n_criteria=int(p), auc_dense=auc_dense,
               k_ladder=ks, n_reps=N_REPS, points=points,
               runtime_sec=time.time() - t_start)
    (RESULTS / f"rung1_dose_response_{cell}.json").write_text(
        json.dumps(out, indent=2))
    print(f"[{cell}] done: {len(points)} points, "
          f"{out['runtime_sec']:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs="*", default=sorted(R1.REL_GAP))
    args = ap.parse_args()
    for cell in args.cell:
        try:
            run_cell(cell)
        except Exception as e:
            print(f"[{cell}] FAILED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
