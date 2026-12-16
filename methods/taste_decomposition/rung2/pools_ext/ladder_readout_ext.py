#!/usr/bin/env python3
"""Readout of the criteria ladder (ladder_ext.py) and of the verifiable / judged split (vsplit_ext.py), per task.

Plane as readout_ext.py: a = the FULL articulated model's score, tau = dense score not explained by a, both in units of the
held-out human rows. Within each prompt pool of generated candidates (open models):
  ladder   the pick of the articulated model refitted on k criteria -> its (a, tau) minus the pool mean; mean over the draws of k
  angle    direction of a score among generated candidates: regress its normal scores on standardized (a, tau);
           angle = atan2(w_tau, w_a), 0 = the full articulated model, 90 = tacit only (rung2/goodhart_v2_direction_regress.py)
  vsplit   the same pick readout for the model refitted on the verifiable block only and on the judged criteria only
  python3 ladder_readout_ext.py  -> ../../results/goodhart_v2/pool_plane_ext_ladder.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, rankdata
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2
csv.field_size_limit(10 ** 9)
RES = HERE.parent.parent / "results" / "goodhart_v2"; LAD = HERE / "ladder"; rng = np.random.default_rng(31)
ns = lambda s: norm.ppf(rankdata(s) / (len(s) + 1)); ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = {}
for f in sorted(LAD.glob("ladder_*.json")):
    meta = json.load(open(f)); t = meta["task"]; z = np.load(LAD / f"ladder_{t}.npz", allow_pickle=True)
    d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(HERE / f"dense_scores_{t}__open.csv"))}
    rows = [r for r in csv.DictReader(open(HERE / f"select_scores_{t}__open.csv")) if r["id"] in d and r["family"] in ("real", "qwen14b", "phi4")]
    A = np.array([float(r["bank_score"]) for r in rows]); D = np.array([d[r["id"]] for r in rows])
    if t in T2.REG and T2.get(t).get("flip"): D = 1 - D
    fam = np.array([r["family"] for r in rows]); pid = np.array([r["pool_id"] for r in rows]); real = fam == "real"; g = ~real
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    pos = {str(i): k for k, i in enumerate(z["ids"])}; ix = np.array([pos[r["id"]] for r in rows]); VA = z["VA"][ix]; VAT = z["VAT"][ix]
    P = [np.flatnonzero(g & (pid == u)) for u in np.unique(pid[g])]; P = [q for q in P if len(q) >= 2]
    def pick(score):
        v = np.array([[a[q][score[q] == score[q].max()].mean() - a[q].mean(), tau[q][score[q] == score[q].max()].mean() - tau[q].mean()] for q in P]); return v.mean(0)
    Z = np.column_stack([(a[g] - a[g].mean()) / a[g].std(), (tau[g] - tau[g].mean()) / tau[g].std(), np.ones(g.sum())])
    def direction(score):
        w, *_ = np.linalg.lstsq(Z, ns(score[g]), rcond=None); return np.array([w[0], w[1]])
    ang = lambda w: float(np.degrees(np.arctan2(w[1], w[0])))
    pts = meta["points"]; ks = sorted({p["k"] for p in pts}); lad = {}
    for k in ks:
        js = [j for j, p in enumerate(pts) if p["k"] == k]; full = k == meta["p"]
        pk = pick(A) if full else np.mean([pick(VA[:, j]) for j in js], 0)
        wva = direction(A) if full else np.mean([direction(VA[:, j]) for j in js], 0)
        e = dict(a=float(pk[0]), tau=float(pk[1]), angle_VA=ang(wva), auc_VA=None if full else float(np.mean([pts[j]["auc_VA"] for j in js])))
        if meta["fused"]:
            ok = [j for j in js if np.isfinite(VAT[g, j]).all()]
            if ok: e["angle_VAT"] = ang(np.mean([direction(VAT[:, j]) for j in ok], 0))
        lad[str(k)] = e
    res = dict(p=meta["p"], fused=meta["fused"], fused_note=meta.get("fused_note", ""), ladder=lad, dense_angle=ang(direction(zd)))
    fv = LAD / f"vsplit_{t}.npz"
    if fv.exists():
        zv = np.load(fv, allow_pickle=True); vm = json.load(open(LAD / f"vsplit_{t}.json")); pv = {str(i): k for k, i in enumerate(zv["ids"])}; iv = np.array([pv[r["id"]] for r in rows])
        U = np.array([q[0] for q in P]); uniq = np.unique(pid[U])
        def boot(score):
            v = np.array([tau[q][score[q] == score[q].max()].mean() - tau[q].mean() for q in P]); return [float(v.mean())] + ci([v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)])
        sV, sA = zv["V"][iv], zv["A"][iv]
        res["vsplit"] = dict(nV=vm["nV"], auc_V=vm["auc_V"], auc_A=vm["auc_A"], V=dict(a=float(pick(sV)[0]), tau=boot(sV), angle=ang(direction(sV))),
                             A=dict(a=float(pick(sA)[0]), tau=boot(sA), angle=ang(direction(sA))), full=dict(a=float(pick(A)[0]), tau=boot(A)))
    out[t] = res
json.dump(out, open(RES / "pool_plane_ext_ladder.json", "w"), indent=1)
print(f"{len(out)} tasks; fused model available for {sum(r['fused'] for r in out.values())}")
print("criteria given    tasks   articulated gain (median)   tacit value (median)   negative   articulated AUC (median)   fused angle (median, tasks)")
for k in ("4", "8", "16", "32", "64", "all"):
    E = [(r["ladder"][str(r["p"])] if k == "all" else r["ladder"].get(k)) for r in out.values()]; E = [e for e in E if e]
    fa = [e["angle_VAT"] for e in E if "angle_VAT" in e]; au = [e["auc_VA"] for e in E if e["auc_VA"]]
    print("%-16s %5d %18.2f %24.2f %12s %18s %20s" % (k, len(E), np.median([e["a"] for e in E]), np.median([e["tau"] for e in E]), f"{sum(e['tau'] < 0 for e in E)}/{len(E)}",
          ("%.3f" % np.median(au)) if au else "(full)", ("%.0f deg, %d" % (np.median(fa), len(fa))) if fa else "."))
print("dense model's direction: median %.0f deg; articulated at 4 criteria: median %.0f deg" % (np.median([r["dense_angle"] for r in out.values()]), np.median([r["ladder"]["4"]["angle_VA"] for r in out.values() if "4" in r["ladder"]])))
V = {t: r["vsplit"] for t, r in out.items() if "vsplit" in r}
if V:
    print(f"\nverifiable block only against judged criteria only ({len(V)} tasks): tacit value of the pick")
    for nm in ("V", "A", "full"):
        tv = np.array([v[nm]["tau"][0] for v in V.values()]); print("  %-5s mean %+.2f  median %+.2f  negative %d/%d  interval below zero %d  above zero %d" % (nm, tv.mean(), np.median(tv), (tv < 0).sum(), len(tv), sum(v[nm]["tau"][2] < 0 for v in V.values()), sum(v[nm]["tau"][1] > 0 for v in V.values())))
