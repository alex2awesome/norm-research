#!/usr/bin/env python3
"""Goodhart v2, step 5: rung-matched comparison VA_k vs VAT_k (2026-11-09).

VAT_k = the fused model at rung k: boosted head on [the k criteria of VA_k, dense score T].
(A) Real items, 11 ladder tasks: held-out VA_k and VAT_k from goodhart_ladder (seed 0):
    AUC of each, the gap, and the human lift of the best-of-16 pick.
(B) Generated candidates (stories 402, jokes, Math.SE; Llama dropped; generated only, per prompt):
    VA_k = the ladder selector already scored; VAT_k = boosted head fit on the task's real
    held-out rows [k criteria, T] and applied to [k criteria, dense score] of each candidate.
    Readouts: cross-rank both ways between VA_k and VAT_k; tacit value (fixed full-bank axes)
    of each pick; agreement.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = Path(__file__).resolve().parent; TD = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(TD / "fusion"))
import goodhart_pool_readout as GP, goodhart_v2_pools as VP, goodhart_pool_ladder as PL
import goodhart_v2_analysis as GA
LAD = TD / "results" / "goodhart_ladder"; OUT = TD / "results" / "goodhart_v2"
rng = np.random.default_rng(9)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def real_part():
    out = {}
    for f in sorted(LAD.glob("*.points.json")):
        t = f.name.replace(".points.json", "")
        z = np.load(LAD / f"{t}.npz", allow_pickle=True); pts = json.loads(f.read_text())
        y = z["y"].astype(int); res = {}
        for k in sorted({p["k"] for p in pts}):
            js = [j for j, p in enumerate(pts) if p["k"] == k]
            lift = lambda s: float(GA.pick_weights(s, 16) @ y - y.mean())
            res[k] = dict(auc_VA=float(np.mean([pts[j]["auc_VA"] for j in js])),
                          auc_VAT=float(np.mean([pts[j]["auc_VAT"] for j in js])),
                          lift16_VA=float(np.mean([lift(z["VA"][:, j]) for j in js])),
                          lift16_VAT=float(np.mean([lift(z["VAT"][:, j]) for j in js])))
        out[t] = dict(auc_T=pts[0]["auc_T"], lift16_T=float(GA.pick_weights(z["T"], 16) @ y - y.mean()), rungs=res)
    return out


def gen_part(name):
    cfg = GP.SETS[name]; cell = cfg["cell"]
    # real held-out rows with T, bank in ladder column order
    R1 = PL._mod(TD / "fusion" / "rung1_selection_regret.py", f"r1rm_{cell}"); F2 = R1.F2
    meta, ids_E, y, groups, T, _ = F2.load_E(cfg["task"])
    bank, _n, _j = F2.align(cfg["task"], F2.F2C.ADAPTERS[cfg["task"]](), ids_E, y, groups)
    y = np.asarray(y); T = np.asarray(T, float)
    Xr, _y, _g, cands, _ = PL.load_cw() if cell == "cw" else PL.load_e1(cell)
    Xc, cid = cands[cfg["src"]]
    pts = json.load(open(HERE / f"goodhart_pool_ladder_{cell}.points.json"))
    z = np.load(HERE / f"goodhart_pool_ladder_{cell}.npz", allow_pickle=True)
    srow = {i: r for r, (i, s) in enumerate(zip(map(str, z["ids"]), map(str, z["src"]))) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(HERE / cfg["dense"][0]))}
    rows = list({r[cfg["key"]]: r for r in csv.DictReader(open(HERE / cfg["pool"])) if r["family"] != "llama8b"
                 and r[cfg["key"]] in dense and r[cfg["key"]] in srow}.values())
    cpos = {c: i for i, c in enumerate(cid)}
    keys = [r[cfg["key"]] for r in rows]
    XC = Xc[[cpos[c] for c in keys]]; D = np.array([dense[c] for c in keys])
    S = z["S"][[srow[c] for c in keys]]
    real = np.array([r["family"] == "real" for r in rows]); pid = np.array([r[cfg["pid"]] for r in rows])
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    a = VP.ecdf_z(S[real, jall], S[:, jall]); zd = VP.ecdf_z(D[real], D)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a
    tau = (r1 - r1[real].mean()) / r1[real].std()
    P = [np.flatnonzero((pid == u) & ~real) for u in np.unique(pid)]; P = [ix for ix in P if len(ix) >= 2]
    def per_pool(sel, ref=None, val=None):
        o = []
        for ix in P:
            s = sel[ix]; top = ix[s == s.max()]
            if val is not None: o.append(val[top].mean() - val[ix].mean())
            else:
                r = ref[ix]; o.append(np.mean([(r < ref[t]).mean() + .5 * (r == ref[t]).mean() for t in top]))
        return np.array(o)
    res = {}
    for k in sorted({p["k"] for p in pts}):
        acc = []
        for j in [j for j, p in enumerate(pts) if p["k"] == k]:
            cols = np.array(pts[j]["cols"])
            m = HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=.06, max_iter=400, early_stopping=True,
                                               validation_fraction=.1, n_iter_no_change=20, random_state=0)
            m.fit(np.column_stack([bank[:, cols], T]), y)
            vat = m.predict_proba(np.column_stack([XC[:, cols], D]))[:, 1]; va = S[:, j]
            acc.append(np.array([per_pool(vat, ref=va), per_pool(va, ref=vat), per_pool(va, val=tau), per_pool(vat, val=tau),
                                 per_pool(va, val=a), per_pool(vat, val=a),
                                 np.array([float(np.argmax(va[ix]) == np.argmax(vat[ix])) for ix in P])]))
        A = np.mean(acc, 0)                                     # 7 x pools
        asym = A[0] - A[1]
        bs = [asym[rng.integers(0, len(asym), len(asym))].mean() for _ in range(2000)]
        res[k] = dict(VATk_pick_on_VAk=float(A[0].mean()), VAk_pick_on_VATk=float(A[1].mean()), asym=float(asym.mean()),
                      asym_ci=ci(bs), tau_VAk=float(A[2].mean()), tau_VATk=float(A[3].mean()),
                      a_VAk=float(A[4].mean()), a_VATk=float(A[5].mean()), agree=float(A[6].mean()))
    return dict(n_pools=len(P), rungs=res)


if __name__ == "__main__":
    R = real_part(); T = sorted(R)
    ks = ["k4", "k8", "k16", "k32", "k64", "all"]
    print("REAL, 11 tasks (median): rung | AUC VA_k | AUC VAT_k | gap | lift16 VA_k | lift16 VAT_k")
    for i, lab in enumerate(ks):
        g = lambda key: np.median([list(R[t]["rungs"].values())[i][key] for t in T])
        print(f"  {lab:>4} {g('auc_VA'):.3f} {g('auc_VAT'):.3f} {g('auc_VAT') - g('auc_VA'):+.3f}  {g('lift16_VA'):+.3f} {g('lift16_VAT'):+.3f}")
    print("  dense alone: AUC", round(float(np.median([R[t]["auc_T"] for t in T])), 3), "lift16", round(float(np.median([R[t]["lift16_T"] for t in T])), 3))
    G = {}
    for name in ("CW402", "jokes", "mathse"):
        G[name] = gen_part(name); print(f"GENERATED {name} ({G[name]['n_pools']} prompts)")
        for k, r in G[name]["rungs"].items():
            print(f"  k={k:>3} VAT_k pick on VA_k {r['VATk_pick_on_VAk']:.3f} | VA_k pick on VAT_k {r['VAk_pick_on_VATk']:.3f} | asym {r['asym']:+.3f} "
                  f"[{r['asym_ci'][0]:+.3f},{r['asym_ci'][1]:+.3f}] | tacit of pick VA_k {r['tau_VAk']:+.2f} VAT_k {r['tau_VATk']:+.2f} | "
                  f"rubric value VA_k {r['a_VAk']:+.2f} VAT_k {r['a_VATk']:+.2f} | same pick {r['agree']:.2f}", flush=True)
    json.dump(dict(real=R, generated=G), open(OUT / "rung_matched.json", "w"), indent=1)
