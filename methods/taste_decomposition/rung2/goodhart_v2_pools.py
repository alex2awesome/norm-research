#!/usr/bin/env python3
"""Goodhart v2, step 3: generated text in the preference plane.

Reference = the REAL items that sit in the same pools, scored by the same two
instruments (full-fit articulated selector, dense model).  On the reference:
  a   = normal score of the articulated score (ECDF of the real items)
  tau = residual of the dense normal score on a, unit variance  (corr(a,tau)=0 on real)
Generated candidates are placed on these axes with the REAL-item ECDFs and the
REAL-item slope, so nothing about their position is fixed by construction.

Readouts (Llama-8B candidates dropped, as in the paper):
  shift        mean (a, tau) of generated text, overall / per instruction condition / family
  coupling     slope of tau on a among generated candidates (0 on real by construction)
  picks        (a, tau) of the top pick by the articulated selector, by the dense model,
               and of a random candidate, per prompt pool (bootstrap over pools)
  pressure     best-of-n over generated candidates across prompts, n = 2 ... 256 (exact weights)
  ladder       tau of the pick by VA_k (k = 4 ... all criteria), per prompt pool
  human index  beta_a*a + beta_tau*tau with the task's human direction from real labelled rows
               (results/goodhart_v2/plane_summary.json): a model-based extrapolation.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
TD = HERE.parent
V2 = TD / "results" / "goodhart_v2"
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(TD / "fusion"))
import goodhart_pool_readout as GP
from goodhart_v2_analysis import pick_weights, NS

rng = np.random.default_rng(11)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ecdf_z(ref, x):
    srt = np.sort(ref)
    lo = np.searchsorted(srt, x, side="left"); hi = np.searchsorted(srt, x, side="right")
    return norm.ppf(np.clip(((lo + hi) / 2 + 0.5) / (len(ref) + 1), 1e-3, 1 - 1e-3))


def run(name, cfg, human):
    z = np.load(HERE / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True)
    pts = json.loads((HERE / f"goodhart_pool_ladder_{cfg['cell']}.points.json").read_text())
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    ids, src = [str(i) for i in z["ids"]], [str(s) for s in z["src"]]
    rowmap = {i: r for r, (i, s) in enumerate(zip(ids, src)) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(HERE / cfg["dense"][0]))}
    rows = [r for r in csv.DictReader(open(HERE / cfg["pool"])) if r["family"] != "llama8b"
            and r[cfg["key"]] in dense and r[cfg["key"]] in rowmap]
    rows = list({r[cfg["key"]]: r for r in rows}.values())
    A = np.array([z["S"][rowmap[r[cfg["key"]]], jall] for r in rows])
    Sk = np.array([z["S"][rowmap[r[cfg["key"]]]] for r in rows])
    D = np.array([dense[r[cfg["key"]]] for r in rows])
    real = np.array([r["family"] == "real" for r in rows]); gen = ~real
    cond = np.array([r["condition"] for r in rows]); fam = np.array([r["family"] for r in rows])
    pid = np.array([r[cfg["pid"]] for r in rows])
    a = ecdf_z(A[real], A); zd = ecdf_z(D[real], D)
    b = float(np.cov(a[real], zd[real])[0, 1] / a[real].var())
    res = zd - b * a; sd = res[real].std(); tau = (res - res[real].mean()) / sd
    a = a - a[real].mean()
    ba, bt = human["beta_a"], human["beta_tau"]
    h = ba * a + bt * tau
    upid = np.unique(pid); P = {u: np.flatnonzero(pid == u) for u in upid}
    out = dict(set=name, n_real=int(real.sum()), n_gen=int(gen.sum()), n_pools=len(upid), b_real=b,
               human_dir=dict(beta_a=ba, beta_tau=bt))

    # shift + coupling (bootstrap over pools)
    def boot(fn, B=1000):
        vals = []
        for _ in range(B):
            ix = np.concatenate([P[u] for u in rng.choice(upid, len(upid))])
            vals.append(fn(ix))
        return np.array(vals)
    def shift(mask):
        f = lambda ix: [a[ix][mask[ix]].mean(), tau[ix][mask[ix]].mean(), h[ix][mask[ix]].mean()]
        bs = boot(f, 500)
        return dict(a=float(a[mask].mean()), tau=float(tau[mask].mean()), h=float(h[mask].mean()),
                    a_ci=ci(bs[:, 0]), tau_ci=ci(bs[:, 1]), h_ci=ci(bs[:, 2]), n=int(mask.sum()))
    out["shift"] = {"generated": shift(gen)}
    for c in sorted(set(cond[gen])): out["shift"][f"cond:{c}"] = shift(gen & (cond == c))
    for f_ in sorted(set(fam[gen])): out["shift"][f"family:{f_}"] = shift(gen & (fam == f_))
    slope = lambda ix: np.polyfit(a[ix][gen[ix]], tau[ix][gen[ix]], 1)[0]
    bs = boot(slope, 500)
    out["coupling"] = dict(slope_tau_on_a_generated=float(slope(np.arange(len(a)))), ci=ci(bs),
                           corr=float(np.corrcoef(a[gen], tau[gen])[0, 1]))
    # coupling within prompt (pool fixed effects), generated only
    da = np.concatenate([a[ix][gen[ix]] - a[ix][gen[ix]].mean() for ix in P.values()])
    dt = np.concatenate([tau[ix][gen[ix]] - tau[ix][gen[ix]].mean() for ix in P.values()])
    out["coupling"]["within_prompt_slope"] = float(np.polyfit(da, dt, 1)[0])

    # picks per prompt pool
    def pool_pick(score, vals):
        res_ = np.empty(len(upid))
        for i, u in enumerate(upid):
            ix = P[u]; s = score[ix]; tops = ix[s == s.max()]
            res_[i] = vals[tops].mean()
        return res_
    pm = lambda v: np.array([v[P[u]].mean() for u in upid])
    picks = {}
    for lab, sc in (("VA", A), ("dense", D)):
        e = {}
        for key, v in (("a", a), ("tau", tau), ("h", h)):
            d_ = pool_pick(sc, v) - pm(v)
            bsd = [d_[rng.integers(0, len(d_), len(d_))].mean() for _ in range(2000)]
            e[key] = float(d_.mean()); e[key + "_ci"] = ci(bsd)
            e[key + "_abs"] = float(pool_pick(sc, v).mean())
        picks[lab] = e
    dh = pool_pick(D, h) - pool_pick(A, h)
    picks["h_dense_minus_VA"] = dict(mean=float(dh.mean()),
                                     ci=ci([dh[rng.integers(0, len(dh), len(dh))].mean() for _ in range(2000)]))
    out["picks"] = picks
    # ladder
    ks = sorted({p["k"] for p in pts}); lad = {}
    for k in ks:
        cols = [j for j, p in enumerate(pts) if p["k"] == k]
        lad[k] = {key: float(np.mean([(pool_pick(Sk[:, j], v) - pm(v)).mean() for j in cols]))
                  for key, v in (("a", a), ("tau", tau), ("h", h))}
    out["ladder"] = lad
    # pressure across prompts, generated only
    ag, tg, hg, Ag, Dg = a[gen], tau[gen], h[gen], A[gen], D[gen]
    pr = {}
    for lab, sc in (("VA", Ag), ("dense", Dg)):
        pr[lab] = {}
        for n in NS:
            w = pick_weights(sc, n)
            pr[lab][n] = dict(a=float(w @ ag - ag.mean()), tau=float(w @ tg - tg.mean()), h=float(w @ hg - hg.mean()))
    B = []
    for _ in range(300):
        ix = rng.integers(0, len(ag), len(ag))
        B.append([[pick_weights(sc[ix], n) @ tg[ix] - tg[ix].mean() for n in NS] for sc in (Ag, Dg)])
    B = np.array(B)
    for i, lab in enumerate(("VA", "dense")):
        for j, n in enumerate(NS): pr[lab][n]["tau_ci"] = ci(B[:, i, j])
    out["pressure"] = pr
    return out


if __name__ == "__main__":
    plane = json.loads((V2 / "plane_summary.json").read_text())
    res = {}
    for name, cfg in GP.SETS.items():
        r = run(name, cfg, plane[cfg["task"]]); res[name] = r
        s = r["shift"]["generated"]; pk = r["picks"]
        print(f"[{name}] real {r['n_real']} gen {r['n_gen']} pools {r['n_pools']} | human dir "
              f"({r['human_dir']['beta_a']:+.2f},{r['human_dir']['beta_tau']:+.2f})")
        print(f"   generated text sits at a {s['a']:+.2f} [{s['a_ci'][0]:+.2f},{s['a_ci'][1]:+.2f}] "
              f"tau {s['tau']:+.2f} [{s['tau_ci'][0]:+.2f},{s['tau_ci'][1]:+.2f}]  h {s['h']:+.2f}")
        for k, v in r["shift"].items():
            if k != "generated": print(f"      {k:22s} a {v['a']:+.2f} tau {v['tau']:+.2f} h {v['h']:+.2f}")
        c = r["coupling"]
        print(f"   coupling slope tau~a (generated) {c['slope_tau_on_a_generated']:+.3f} [{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}] within-prompt {c['within_prompt_slope']:+.3f}")
        for lab in ("VA", "dense"):
            e = pk[lab]
            print(f"   pick by {lab:5s}: a {e['a']:+.2f} tau {e['tau']:+.2f} [{e['tau_ci'][0]:+.2f},{e['tau_ci'][1]:+.2f}] h {e['h']:+.2f} [{e['h_ci'][0]:+.2f},{e['h_ci'][1]:+.2f}]")
        print(f"   human index dense pick - VA pick {pk['h_dense_minus_VA']['mean']:+.2f} {pk['h_dense_minus_VA']['ci']}")
        print("   ladder tau of VA_k pick:", {k: round(v["tau"], 2) for k, v in r["ladder"].items()}, "a:", {k: round(v["a"], 2) for k, v in r["ladder"].items()})
        print("   pressure VA pick tau:", {n: (round(v["tau"], 2), [round(x, 2) for x in v["tau_ci"]]) for n, v in r["pressure"]["VA"].items() if n in (4, 16, 64, 256)}, flush=True)
    (V2 / "pool_plane_summary.json").write_text(json.dumps(res, indent=1)); print("wrote")
