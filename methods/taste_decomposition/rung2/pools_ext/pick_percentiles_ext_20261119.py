#!/usr/bin/env python3
"""Each model's pick in the OTHER model's within-prompt ranking, 32 extension tasks (2026-11-19, for the 35-task version of the paper's
Consequence #2 paragraph). Same loading and percentile definition as human_baseline_ext.py (which reports only the articulated pick in the
full model's ranking); human reference = random pools of the same size drawn from the held-out human rows.
  python3 pick_percentiles_ext_20261119.py -> results/goodhart_v2/pool_plane_ext_pick_percentiles.json"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import human_baseline_ext as HB
from human_baseline_ext import VP, T2
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(0); out = {}
pct = lambda v, i: (v < v[i]).mean() + .5 * (v == v[i]).mean()
for t in HB.FIRST + sorted(T2.REG):
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    if not (fa.exists() and fd.exists()): continue
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D]; fam = np.array([A[i]["family"] for i in ids]); pid = np.array([A[i]["pool_id"] for i in ids]); real = fam == "real"; g = ~real
    ar = np.array([float(A[i]["bank_score"]) for i in ids]); dr = np.array([D[i] for i in ids])
    if t in T2.REG and T2.get(t).get("flip"): dr = 1 - dr
    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; P = [ix for ix in P if len(ix) >= 2]; K = int(np.median([len(ix) for ix in P])); ri = np.flatnonzero(real)
    H = [rng.choice(ri, K, replace=False) for _ in range(2000)] if len(ri) >= K else []
    f = lambda pools, pick, rank: float(np.mean([pct(rank[ix], int(np.argmax(pick[ix]))) for ix in pools])) if len(pools) else None
    out[t] = dict(K=K, n_pools=len(P), a_pick_in_dense=dict(generated=f(P, ar, dr), human=f(H, ar, dr)), dense_pick_in_a=dict(generated=f(P, dr, ar), human=f(H, dr, ar)))
json.dump(out, open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ext_pick_percentiles.json", "w"), indent=1)
for k in ("a_pick_in_dense", "dense_pick_in_a"):
    gq = np.array([v[k]["generated"] for v in out.values()]); hq = np.array([v[k]["human"] for v in out.values() if v[k]["human"] is not None])
    print("%-16s %d tasks: generated mean %.3f median %.3f | human pools mean %.3f median %.3f | lower on generated in %d of %d" % (k, len(gq), gq.mean(), np.median(gq), hq.mean(), np.median(hq), sum(v[k]["generated"] < v[k]["human"] for v in out.values() if v[k]["human"] is not None), len(hq)))
