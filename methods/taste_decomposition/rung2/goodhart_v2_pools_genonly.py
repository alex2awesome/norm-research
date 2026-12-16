#!/usr/bin/env python3
"""Goodhart v2, step 4: within-prompt picks among GENERATED candidates only (no real
items in the pool, so real/generated composition cannot move the readout), with the
mirror test.  Axes as in goodhart_v2_pools.py (reference = real items of the pool set):
  tau   = dense score not explained by the articulated score
  alpha = articulated score not explained by the dense score
Readouts per prompt pool, relative to the pool's mean: tau of the articulated model's
pick, alpha of the dense model's pick, their difference; the ladder VA_k; and best-of-n
across prompts.  Bootstrap over pools.
"""
import csv, json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "fusion"))
import goodhart_pool_readout as GP, goodhart_v2_pools as VP
from goodhart_v2_analysis import pick_weights, NS
rng = np.random.default_rng(5)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {}
for name, cfg in GP.SETS.items():
    z = np.load(HERE / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True)
    pts = json.load(open(HERE / f"goodhart_pool_ladder_{cfg['cell']}.points.json"))
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    ids, src = [str(i) for i in z["ids"]], [str(s) for s in z["src"]]
    rowmap = {i: r for r, (i, s) in enumerate(zip(ids, src)) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(HERE / cfg["dense"][0]))}
    rows = list({r[cfg["key"]]: r for r in csv.DictReader(open(HERE / cfg["pool"])) if r["family"] != "llama8b"
                 and r[cfg["key"]] in dense and r[cfg["key"]] in rowmap}.values())
    Sk = np.array([z["S"][rowmap[r[cfg["key"]]]] for r in rows]); A = Sk[:, jall]
    D = np.array([dense[r[cfg["key"]]] for r in rows])
    real = np.array([r["family"] == "real" for r in rows]); pid = np.array([r[cfg["pid"]] for r in rows])
    cond = np.array([r["condition"] for r in rows])
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a
    tau = (r1 - r1[real].mean()) / r1[real].std()
    b2 = np.cov(a[real], zd[real])[0, 1] / zd[real].var(); r2 = a - b2 * zd
    alpha = (r2 - r2[real].mean()) / r2[real].std()
    res = {}
    for lab, mask in (("gen_only", ~real), ("gen_no_hightemp", (~real) & (cond != "hightemp")), ("real_only", real)):
        P = [np.flatnonzero((pid == u) & mask) for u in np.unique(pid)]; P = [ix for ix in P if len(ix) >= 2]
        if not P: continue
        def pick(score, val):
            return np.array([val[ix][score[ix] == score[ix].max()].mean() - val[ix].mean() for ix in P])
        bm = lambda d: dict(mean=float(d.mean()), ci=ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1500)]))
        vt, da = pick(A, tau), pick(D, alpha)
        e = dict(n_pools=len(P), size=float(np.median([len(ix) for ix in P])),
                 VA_pick=dict(a=bm(pick(A, a)), tau=bm(vt)), dense_pick=dict(a=bm(pick(D, a)), tau=bm(pick(D, tau)), alpha=bm(da)),
                 tau_minus_alpha=bm(vt - da))
        ks = sorted({p["k"] for p in pts})
        e["ladder"] = {k: dict(a=float(np.mean([pick(Sk[:, j], a).mean() for j, p in enumerate(pts) if p["k"] == k])),
                               tau=float(np.mean([pick(Sk[:, j], tau).mean() for j, p in enumerate(pts) if p["k"] == k])))
                       for k in ks}
        res[lab] = e
    g = ~real
    res["pressure_generated"] = {n: dict(VA_pick_tau=float(pick_weights(A[g], n) @ tau[g] - tau[g].mean()),
                                         dense_pick_alpha=float(pick_weights(D[g], n) @ alpha[g] - alpha[g].mean()),
                                         VA_pick_a=float(pick_weights(A[g], n) @ a[g] - a[g].mean()),
                                         dense_pick_a=float(pick_weights(D[g], n) @ a[g] - a[g].mean()),
                                         dense_pick_tau=float(pick_weights(D[g], n) @ tau[g] - tau[g].mean())) for n in NS}
    out[name] = res
    e = res["gen_only"]
    print(name, "VA pick (a,tau)", round(e["VA_pick"]["a"]["mean"], 2), round(e["VA_pick"]["tau"]["mean"], 2),
          "dense pick (a,tau)", round(e["dense_pick"]["a"]["mean"], 2), round(e["dense_pick"]["tau"]["mean"], 2))
json.dump(out, open(HERE.parent / "results" / "goodhart_v2" / "pool_plane_genonly.json", "w"), indent=1)
