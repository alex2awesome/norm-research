#!/usr/bin/env python3
"""Selection pressure on generated text for every task of the pool extension (the quantity of panel c of fig_goodhart).

As rung2/goodhart_v2_pools_genonly.py ("pressure_generated"): n candidates are drawn at random from ALL generated candidates
of the task (across prompts, open models), the articulated model keeps its best, and the readout is the tacit value of that
pick minus the mean over the candidates, for n = 2 .. 256 (order-statistic weights, no sampling). The same on the task's
held-out human reference items. Axes as readout_ext.py. Bootstrap over prompts (generated) and over items (human).

  python3 pressure_ext.py  -> ../../results/goodhart_v2/pool_plane_ext_pressure.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2
from goodhart_v2_analysis import pick_weights, NS
csv.field_size_limit(10 ** 9)
RES = HERE.parent.parent / "results" / "goodhart_v2"; rng = np.random.default_rng(23); B = 300
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {}
for t in json.load(open(RES / "pool_plane_ext.json")):
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    if not (fa.exists() and fd.exists()): continue
    d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    rows = [r for r in csv.DictReader(open(fa)) if r["id"] in d and r["family"] in ("real", "qwen14b", "phi4")]
    A = np.array([float(r["bank_score"]) for r in rows]); D = np.array([d[r["id"]] for r in rows])
    if t in T2.REG and T2.get(t).get("flip"): D = 1 - D
    fam = np.array([r["family"] for r in rows]); pid = np.array([r["pool_id"] for r in rows]); real = fam == "real"; g = ~real
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    val = lambda ix, n: float(pick_weights(A[ix], n) @ tau[ix] - tau[ix].mean())
    gi, hi = np.flatnonzero(g), np.flatnonzero(real); P = [np.flatnonzero(g & (pid == u)) for u in np.unique(pid[g])]
    e = dict(n_generated=int(g.sum()), n_human=int(real.sum()), generated={}, human={})
    bg = [np.concatenate([P[j] for j in rng.integers(0, len(P), len(P))]) for _ in range(B)]; bh = [hi[rng.integers(0, len(hi), len(hi))] for _ in range(B)]
    for n in NS:
        e["generated"][str(n)] = dict(tau=val(gi, n), ci=ci([val(ix, n) for ix in bg]))
        e["human"][str(n)] = dict(tau=val(hi, n), ci=ci([val(ix, n) for ix in bh]))
    out[t] = e
    print("%-32s gen %4d human %3d | generated: n=2 %+.2f  n=16 %+.2f  n=256 %+.2f | human: n=2 %+.2f  n=16 %+.2f  n=256 %+.2f" % (
        t, e["n_generated"], e["n_human"], *(e["generated"][k]["tau"] for k in ("2", "16", "256")), *(e["human"][k]["tau"] for k in ("2", "16", "256"))), flush=True)
json.dump(dict(ns=[int(n) for n in NS], tasks=out), open(RES / "pool_plane_ext_pressure.json", "w"), indent=1)
for k in ("2", "16", "64", "256"):
    gv = np.array([e["generated"][k]["tau"] for e in out.values()]); hv = np.array([e["human"][k]["tau"] for e in out.values()])
    print("best of %3s: generated median %+.2f (negative in %d of %d, interval below zero in %d) | human median %+.2f (negative in %d) | generated below human in %d" % (
        k, np.median(gv), (gv < 0).sum(), len(gv), sum(e["generated"][k]["ci"][1] < 0 for e in out.values()), np.median(hv), (hv < 0).sum(), (gv < hv).sum()))
