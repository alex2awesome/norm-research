#!/usr/bin/env python3
"""Human baseline for the first three generated-text pools (stories, jokes, Math.SE answers), as human_baseline_ext.py:
the articulated model's pick among 12 generated candidates of one prompt against the same pick among 12 human items
of the pool set drawn at random, on the same scores. Also the dense model's within-pool percentile of that pick,
and the same pick among the human items that share a prompt (stories, Math.SE).

  python3 human_baseline_first3.py  -> ../../results/goodhart_v2/pool_plane_first3_human_baseline.json
"""
import csv, json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; R2 = HERE.parent
sys.path.insert(0, str(R2)); sys.path.insert(0, str(R2.parent / "fusion"))
import goodhart_pool_readout as GP, goodhart_v2_pools as VP
csv.field_size_limit(10 ** 9)
rng = np.random.default_rng(17); NP_, B, K = 4000, 300, 12
out = {}


def pools_stat(M, score, tau, zd):
    top = M[np.arange(len(M)), np.argmax(score[M], 1)]
    return float((tau[top] - tau[M].mean(1)).mean()), float(((zd[M] < zd[top][:, None]).mean(1) + .5 * (zd[M] == zd[top][:, None]).mean(1)).mean())


for name, cfg in GP.SETS.items():
    if name == "CW150":
        continue
    z = np.load(R2 / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True); pts = json.load(open(R2 / f"goodhart_pool_ladder_{cfg['cell']}.points.json"))
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    ids, src = [str(i) for i in z["ids"]], [str(s) for s in z["src"]]; rowmap = {i: r for r, (i, s) in enumerate(zip(ids, src)) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(R2 / cfg["dense"][0]))}
    rows = list({r[cfg["key"]]: r for r in csv.DictReader(open(R2 / cfg["pool"])) if r["family"] != "llama8b" and r[cfg["key"]] in dense and r[cfg["key"]] in rowmap}.values())
    A = np.array([z["S"][rowmap[r[cfg["key"]]]] for r in rows])[:, jall]; D = np.array([dense[r[cfg["key"]]] for r in rows])
    real = np.array([r["family"] == "real" for r in rows]); pid = np.array([r[cfg["pid"]] for r in rows]); cond = np.array([r["condition"] for r in rows])
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    res = dict(n_real=int(real.sum()), r_human=float(np.corrcoef(a[real], zd[real])[0, 1]))
    for lab, mask in (("generated", ~real), ("generated_no_hightemp", (~real) & (cond != "hightemp")), ("human_same_prompt", real)):
        P = [np.flatnonzero((pid == u) & mask) for u in np.unique(pid[mask])]; P = [ix for ix in P if len(ix) >= 2]
        if len(P) < 20:
            continue
        dt = np.array([tau[ix][np.argmax(A[ix])] - tau[ix].mean() for ix in P]); pc = np.array([(zd[ix] < zd[ix][np.argmax(A[ix])]).mean() + .5 * (zd[ix] == zd[ix][np.argmax(A[ix])]).mean() for ix in P])
        aw = np.concatenate([a[ix] - a[ix].mean() for ix in P]); zw = np.concatenate([zd[ix] - zd[ix].mean() for ix in P])
        bs = [(dt[s].mean(), pc[s].mean()) for s in (rng.integers(0, len(P), len(P)) for _ in range(B))]
        res[lab] = dict(n_pools=len(P), size=float(np.median([len(ix) for ix in P])), tau=[float(dt.mean()), float(np.percentile([x[0] for x in bs], 2.5)), float(np.percentile([x[0] for x in bs], 97.5))],
                        dense_pct=[float(pc.mean()), float(np.percentile([x[1] for x in bs], 2.5)), float(np.percentile([x[1] for x in bs], 97.5))], r_within=float(np.corrcoef(aw, zw)[0, 1]), _bs=bs)
    ri = np.flatnonzero(real)
    for k in sorted({K, int(res.get("human_same_prompt", {}).get("size", K))}):
        h = pools_stat(np.array([rng.choice(ri, k, replace=False) for _ in range(NP_)]), A, tau, zd)
        hb = [pools_stat(rs[rng.integers(0, len(rs), (NP_ // 2, k))], A, tau, zd) for rs in (ri[rng.integers(0, len(ri), len(ri))] for _ in range(B))]
        res[f"human_random_{k}"] = dict(tau=[h[0], float(np.percentile([x[0] for x in hb], 2.5)), float(np.percentile([x[0] for x in hb], 97.5))], dense_pct=[h[1], float(np.percentile([x[1] for x in hb], 2.5)), float(np.percentile([x[1] for x in hb], 97.5))])
        if k == K:
            g = res["generated"]; ex = np.array([x[0] for x in g["_bs"]]) - np.array([x[0] for x in hb]); ep = np.array([x[1] for x in g["_bs"]]) - np.array([x[1] for x in hb])
            res["excess_tau"] = [g["tau"][0] - h[0], float(np.percentile(ex, 2.5)), float(np.percentile(ex, 97.5))]; res["excess_pct"] = [g["dense_pct"][0] - h[1], float(np.percentile(ep, 2.5)), float(np.percentile(ep, 97.5))]
    # generated candidates sub-sampled to the size of the human same-prompt pools
    if "human_same_prompt" in res:
        k = int(res["human_same_prompt"]["size"]); P = [np.flatnonzero((pid == u) & ~real) for u in np.unique(pid[~real])]
        sub = np.array([rng.choice(ix, k, replace=False) for ix in P if len(ix) >= k for _ in range(20)]); s = pools_stat(sub, A, tau, zd); res[f"generated_at_size_{k}"] = dict(tau=s[0], dense_pct=s[1])
    for v in res.values():
        if isinstance(v, dict): v.pop("_bs", None)
    out[name] = res
json.dump(out, open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_first3_human_baseline.json", "w"), indent=1)
f = lambda v: "%+.2f [%+.2f,%+.2f]" % tuple(v)
for n, r in out.items():
    print(f"== {n}: human items {r['n_real']}, r(models) human {r['r_human']:+.2f}, generated within prompt {r['generated']['r_within']:+.2f}")
    for k, v in r.items():
        if isinstance(v, dict) and "tau" in v:
            print("   %-24s %s" % (k, ("pools %4d size %2d  tau %s  dense pct %.2f" % (v["n_pools"], v["size"], f(v["tau"]), v["dense_pct"][0])) if "n_pools" in v else ("tau %s  dense pct %s" % (f(v["tau"]) if isinstance(v["tau"], list) else "%+.2f" % v["tau"], ("%.2f" % v["dense_pct"][0]) if isinstance(v["dense_pct"], list) else "%.2f" % v["dense_pct"]))))
    print("   excess tau (generated - human random, 12):", f(r["excess_tau"]), "  excess pct:", f(r["excess_pct"]))
