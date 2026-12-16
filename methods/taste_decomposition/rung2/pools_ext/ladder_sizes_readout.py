#!/usr/bin/env python3
"""Readout of ladder_sizes.py: the tacit value of the pick of an articulated model that uses k criteria, per generator.

Plane as sizes_readout.py (a = the FULL articulated model's score, tau = dense score not explained by a, units of the task's
held-out human rows). Within each prompt (first 50 pools, one generator, six candidates): the candidate that the articulated
model refitted on k criteria scores highest -> its tau and a minus the prompt mean; mean over prompts and over the three
draws of k criteria. "all" = the full articulated model (the headline of sizes_readout.py).
  python3 ladder_sizes_readout.py -> ../../results/goodhart_v2/pool_plane_sizes_ladder.json
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import gen_spec as G
from sizes_readout_lib import TASKS, FAM, load
LAD = HERE / "ladder"; KS = (4, 8, 16, 32)                                    # the counts every one of the nine tasks has (p = 38 .. 171)
out = dict(ks=[str(k) for k in KS] + ["all"], p={}, auc={}, generated={})
for t, ps in TASKS.items():
    f = LAD / f"ladder_sizes_{t}.npz"
    if not f.exists(): print("missing", t); continue
    z = np.load(f, allow_pickle=True); meta = json.load(open(LAD / f"ladder_sizes_{t}.json")); d = load(t); pts = meta["points"]
    pos = {str(i): k for k, i in enumerate(z["ids"])}; ids = d["ids"]; has = np.array([str(i) in pos for i in ids]); VA = np.full((len(ids), z["VA"].shape[1]), np.nan)
    VA[has] = z["VA"][[pos[str(i)] for i in ids[has]]]; a, tau, A, fam, pid = d["a"], d["tau"], d["A"], d["fam"], d["pid"]; keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]
    out["p"][t] = meta["p"]; out["auc"][t] = {str(k): float(np.mean([p["auc_VA"] for p in pts if p["k"] == k])) for k in KS}
    for g in FAM:
        m = (fam == g) & np.isin(pid, keep) & has; P = [np.flatnonzero(m & (pid == u)) for u in np.unique(pid[m])]; P = [q for q in P if len(q) >= 4]
        if len(P) < 20: continue
        pick = lambda s: [float(np.mean([x[q][s[q] == s[q].max()].mean() - x[q].mean() for q in P])) for x in (tau, a)]
        e = {}
        for k in KS:
            v = np.mean([pick(VA[:, j]) for j, p in enumerate(pts) if p["k"] == k], 0); e[str(k)] = dict(tau=float(v[0]), a=float(v[1]))
        v = pick(A); e["all"] = dict(tau=v[0], a=v[1]); out["generated"].setdefault(g, {})[t] = e
json.dump(out, open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_sizes_ladder.json", "w"), indent=1)
CLOSED = {f for f in FAM if FAM[f][0] in ("Claude", "OpenAI")}
print("tasks:", len(out["p"]), "| criteria per task:", out["p"]); print("articulated AUC on human rows, median over tasks:", {k: round(float(np.median([v[k] for v in out["auc"].values()])), 3) for k in out["ks"][:-1]})
print("\n%-9s %-13s %s" % ("line", "model", "   ".join("%5s" % k for k in out["ks"])))
for f in sorted(out["generated"], key=lambda f: (FAM[f][0], FAM[f][1])):
    print("%-9s %-13s %s" % (FAM[f][0], FAM[f][2], "   ".join("%+.2f" % np.mean([e[k]["tau"] for e in out["generated"][f].values()]) for k in out["ks"])))
for nm, sel in (("open-weight generators", [f for f in out["generated"] if f not in CLOSED]), ("closed-weight generators", [f for f in out["generated"] if f in CLOSED])):
    print("%-23s %s   | criteria gain %s" % (nm, "   ".join("%+.2f" % np.mean([np.mean([e[k]["tau"] for e in out["generated"][f].values()]) for f in sel]) for k in out["ks"]),
          "  ".join("%.2f" % np.mean([np.mean([e[k]["a"] for e in out["generated"][f].values()]) for f in sel]) for k in out["ks"])))
