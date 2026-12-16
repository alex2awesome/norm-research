#!/usr/bin/env python3
"""Generator size ladder: selection pressure per generator (the quantity of fig_goodhart_pressure, one curve per generator).

For each ladder task and generator: n candidates are drawn at random from the generator's candidates of the task (first 50
prompts, about 300 texts), the articulated model keeps its best, and the readout is the tacit value of that pick minus the
mean candidate, n = 2 .. 256 (order-statistic weights, as rung2/goodhart_v2_pools_genonly.py). The same for the task's
held-out human reference items. Axes as sizes_readout.py.
  python3 sizes_pressure.py -> ../../results/goodhart_v2/pool_plane_sizes_pressure.json
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import gen_spec as G
from goodhart_v2_analysis import pick_weights, NS
from sizes_readout_lib import TASKS, FAM, load
out = dict(ns=[int(n) for n in NS], families={f: dict(line=v[0], position=v[1], label=v[2]) for f, v in FAM.items()}, generated={}, human={})
for t, ps in TASKS.items():
    d = load(t)
    if d is None: continue
    keep = {p["pool_id"] for p in G.load_pools(ps)[:50]}; A, tau, fam, pid, real = d["A"], d["tau"], d["fam"], d["pid"], d["real"]
    val = lambda ix: [float(pick_weights(A[ix], n) @ tau[ix] - tau[ix].mean()) for n in NS]
    out["human"][t] = dict(n=int(real.sum()), tau=val(np.flatnonzero(real)))
    for f in sorted(set(fam) - {"real"}):
        if f not in FAM: continue
        ix = np.flatnonzero((fam == f) & np.isin(pid, list(keep)))
        if len(ix) >= 200: out["generated"].setdefault(f, {})[t] = dict(n=int(len(ix)), tau=val(ix))
json.dump(out, open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_sizes_pressure.json", "w"), indent=1)
print("generators:", len(out["generated"]), "| tasks per generator:", sorted({len(v) for v in out["generated"].values()}))
for f, v in sorted(out["generated"].items(), key=lambda kv: (FAM[kv[0]][0], FAM[kv[0]][1])):
    M = np.mean([e["tau"] for e in v.values()], 0); print("%-9s %-13s n=2 %+.2f  8 %+.2f  32 %+.2f  128 %+.2f  256 %+.2f" % (FAM[f][0], FAM[f][2], M[0], M[2], M[4], M[6], M[7]))
H = np.mean([e["tau"] for e in out["human"].values()], 0); print("human items (nine tasks)   n=2 %+.2f  8 %+.2f  32 %+.2f  128 %+.2f  256 %+.2f" % (H[0], H[2], H[4], H[6], H[7]))
