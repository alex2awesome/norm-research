#!/usr/bin/env python3
"""Goodhart-direction ladder on the generated pools (2026-11-08).

For each articulation-ladder model VA_k of goodhart_ladder_dump.py (same
criteria subsets, read from results/goodhart_ladder/<task>.points.json), fit
the frozen pool-selector recipe on the REAL rows with only those criteria and
score every generated candidate (no refitting on generated data, as in
rung2_select_e1.py / rung2_bank_select_cw.py).  k = all reproduces the
paper's articulated selector.

Output: rung2/goodhart_pool_ladder_<cell>.npz with per-candidate VA_k scores
(n_candidates x n_points), candidate ids, and the points.

CPU.  Usage: python3 goodhart_pool_ladder.py --cell {cw,jokes,mathse} [--workers 3]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TD = HERE.parent
LADDER = TD / "results" / "goodhart_ladder"
TASK = {"cw": "cw_community", "jokes": "jokes_community", "mathse": "mathse_vote_score"}


def _mod(path, alias, extra=()):
    for p in extra:
        sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


def load_cw():
    d_ = TD / "closure" / "cw_community"
    z7 = np.load(d_ / "round7_state.npz", allow_pickle=True)
    names = [str(s) for s in z7["bank_names"]]
    Xr = z7["VA"].astype(float)
    y = z7["y"].astype(int)
    groups = np.array([str(g) for g in z7["groups"]])
    cands = {}
    for tag, f in (("v2", "rung2v2_bank_scores_cw.npz"), ("e2", "rung2_e2_bank_scores_cw.npz")):
        zc = np.load(HERE / f, allow_pickle=True)
        cols = {n: zc["V"][:, i] for i, n in enumerate(str(s) for s in zc["v_names"])}
        cols.update({n: zc["X"][:, i] for i, n in enumerate(str(s) for s in zc["judge_names"])})
        cands[tag] = (np.column_stack([cols[n] for n in names]),
                      [str(s) for s in zc["cand_ids"]])
    return Xr, y, groups, cands, "cw"


def load_e1(cell):
    sel = _mod(HERE / "rung2_select_e1.py", f"sel_{cell}")
    cfg = sel.CFG[cell]
    R1 = _mod(TD / "fusion" / "rung1_selection_regret.py", f"r1_{cell}")
    ad = R1.F2.F2C.ADAPTERS[cfg["adapter"]]()
    Xr = np.asarray(ad["bank"], float)
    y = np.asarray(ad["y"]).astype(int)
    groups = np.array([str(g) for g in ad["groups"]])
    z = np.load(HERE / f"rung2_e1_bank_scores_{cell}.npz", allow_pickle=True)
    E1 = _mod(HERE / "rung2_score_bank_e1.py", f"e1b_{cell}")
    _spec, items = E1.load_items(cell)
    ids = [str(s) for s in z["ids"]]
    assert ids == [it["id"] for it in items]
    REPO = TD.parents[1]
    vf = _mod(REPO / cfg["vf"], f"vf2_{cell}")
    vnames = [str(s) for s in json.load(open(REPO / cfg["meta"]))["v_names"]]
    V = np.array([vf.vector(it["text"] if cell == "jokes" else it["body"], vnames)
                  for it in items], float)
    Xb, Xm = np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)
    mcols = [str(c) for c in z["mined_cols"]]
    rounds = []
    for c in mcols:
        if c.split(":")[0] not in rounds:
            rounds.append(c.split(":")[0])
    blocks = [V, Xb] + [Xm[:, [i for i, c in enumerate(mcols) if c.startswith(r + ":")]]
                        for r in rounds]
    Xc = np.column_stack(blocks)
    assert Xc.shape[1] == Xr.shape[1], (Xc.shape, Xr.shape)
    return Xr, y, groups, {"e1": (Xc, ids)}, cfg["closure"]


def fit_one(args):
    cell, j, cols = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    Xr, y, groups, cands, closure = DATA
    cols = np.asarray(cols)
    if cell == "cw":
        L = _mod(TD / "closure" / "cw_community" / "closure_lib_cw.py", f"Lcw_{j}")
        Xc_all = np.vstack([cands[t][0][:, cols] for t in cands])
        _, nl, _ = L.fit_predict_monitor(Xr[:, cols], y, groups, Xc_all)
        pred = nl.mean(0)
    else:
        CC = _mod(TD / "closure" / closure / "closure_core.py", f"cc_{cell}_{j}",
                  [TD / "closure" / closure])
        keep, med = CC.clean_fit(Xr[:, cols])
        Xc_all = np.vstack([cands[t][0] for t in cands])[:, cols]
        if len(keep) == 0:
            return j, np.full(len(Xc_all), 0.5)
        _, nl, _ = CC.fit_predict_monitor(CC.clean_apply(Xr[:, cols], keep, med), y, groups,
                                          CC.clean_apply(Xc_all, keep, med))
        pred = nl.mean(0)
    return j, pred


DATA = None


def _init(cell):
    global DATA
    DATA = load_cw() if cell == "cw" else load_e1(cell)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(TASK))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    pts = json.loads((LADDER / f"{TASK[a.cell]}.points.json").read_text())
    _init(a.cell)
    Xr, y, groups, cands, _ = DATA
    tags = list(cands)
    ids = sum([cands[t][1] for t in tags], [])
    src = sum([[t] * len(cands[t][1]) for t in tags], [])
    print(f"[{a.cell}] real {Xr.shape} candidates {len(ids)} points {len(pts)}", flush=True)
    OUT = HERE / f"goodhart_pool_ladder_{a.cell}.npz"
    S = np.full((len(ids), len(pts)), np.nan)
    jobs = [(a.cell, j, p["cols"]) for j, p in enumerate(pts)]
    # full bank first so the paper reproduction check comes early
    jobs.sort(key=lambda t: -len(t[2]))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.cell,)) as ex:
        for j, pred in ex.map(fit_one, jobs):
            S[:, j] = pred
            np.savez_compressed(HERE / f"goodhart_pool_ladder_{a.cell}.tmp.npz", S=S,
                                ids=np.array(ids), src=np.array(src))
            os.replace(HERE / f"goodhart_pool_ladder_{a.cell}.tmp.npz", OUT)
            print(f"  [{a.cell}] point {j} k={pts[j]['k']} rep={pts[j]['rep']} done", flush=True)
    (HERE / f"goodhart_pool_ladder_{a.cell}.points.json").write_text(json.dumps(pts))
    print(f"[{a.cell}] done", flush=True)


if __name__ == "__main__":
    main()
