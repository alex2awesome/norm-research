#!/usr/bin/env python3
"""Two follow-ups to the Goodhart-direction ladder (2026-11-09).

(A) LEAK CHECK.  The ladder's rows E are the dense-held-out rows = mining slice M
    (labels seen while criteria were proposed) + MONITOR (never seen by mining).
    Recompute the conditional-preference readout (human positive rate of the
    articulated model's top 10% minus the rest, within full-model deciles) on
    MONITOR rows only and on M rows only, VA_all and its twin.

(B) POOL SIZE.  Cross-model percentile rank as a function of pool size n.
    Real items (human labels): random pools of n held-out items, selectors
    VA_all and the dense model T; readouts = where each pick lands on the other
    ranking, the asymmetry, each pick's human positive rate, and the same
    percentiles under a bivariate-Gaussian null with the observed correlation
    (symmetric by construction).  Item bootstrap for CIs.
    Generated candidates: pools of n drawn across prompts within a pool set
    (Llama-8B dropped), same cross-rank readouts, no human labels.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
TD = HERE.parent
LAD = TD / "results" / "goodhart_ladder"
sys.path.insert(0, str(HERE))
import goodhart_ladder_analysis as GA

SIZES = (2, 4, 8, 14, 32, 64, 128, 256)
N_POOLS, N_BOOT = 600, 100
rng = np.random.default_rng(20261109)


def load(task):
    z = np.load(LAD / f"{task}.npz", allow_pickle=True)
    pts = json.loads((LAD / f"{task}.points.json").read_text())
    j = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    return z, pts, j


# ---------------------------------------------------------------- (A)
SPLITS = {"jokes_community": ("jokes_community/jokes_community_splits.json", "id"),
          "mathse_vote_score": ("mathse_vote/mathse_vote_splits.json", "id"),
          "mathse_accepted_verdict": ("mathse_accepted/mathse_accepted_splits.json", "id"),
          "press_verdict": ("press_verdict/press_verdict_splits.json", "id"),
          "peer_verdict": ("peer_verdict/peer_verdict_splits.json", "id"),
          "peer_revealed": ("peer_revealed/peer_revealed_splits.json", "id"),
          "nc_responded": ("nc_responded/nc_responded_splits.json", "doc_id")}


def beta(s, y, F, r, n_tie=20):
    Fbin = np.minimum((rankdata(F, method="ordinal") - 1) * 10 // len(F), 9).astype(int)
    w = np.zeros(len(y))
    for _ in range(n_tie):
        w += GA.top_mask(s, 0.1, r)
    w /= n_tie
    num = den = 0.0
    for b in range(10):
        m = Fbin == b
        wt, wr = w[m], 1 - w[m]
        if wt.sum() < 1e-9 or wr.sum() < 1e-9:
            continue
        num += wt.sum() * ((wt * y[m]).sum() / wt.sum() - (wr * y[m]).sum() / wr.sum())
        den += wt.sum()
    return 100 * num / den


def leak():
    out = {}
    for task, (f, key) in SPLITS.items():
        z, pts, j = load(task)
        y, T, va, vat = z["y"].astype(int), z["T"], z["VA"][:, j], z["VAT"][:, j]
        F = vat if GA.auc_fast(y, vat) >= GA.auc_fast(y, T) else T
        rows = json.load(open(TD / "closure" / f))["rows"]
        sp = {str(r[key]): r["split"] for r in rows}
        split = np.array([sp.get(str(i), "?") for i in z["ids"]])
        zF = GA.nscore(F)
        sig = GA.fit_twin(zF, y, GA.auc_fast(y, va), rng.standard_normal((8, len(y))))
        res = {"split_counts": {k: int(v) for k, v in zip(*np.unique(split, return_counts=True))}}
        for name, m in (("all", np.ones(len(y), bool)), ("monitor", split == "monitor"),
                        ("mining", split != "monitor")):
            if m.sum() < 100 or y[m].min() == y[m].max():
                res[name] = None; continue
            bv = beta(va[m], y[m], F[m], rng)
            bt = np.mean([beta(zF[m] + sig * rng.standard_normal(m.sum()), y[m], F[m], rng, 1)
                          for _ in range(30)])
            # item bootstrap of VA - twin on this subset
            idx0 = np.flatnonzero(m); bs = []
            for _ in range(200):
                ix = rng.choice(idx0, len(idx0))
                if y[ix].min() == y[ix].max(): continue
                bs.append(beta(va[ix], y[ix], F[ix], rng, 3) -
                          beta(zF[ix] + sig * rng.standard_normal(len(ix)), y[ix], F[ix], rng, 1))
            res[name] = dict(n=int(m.sum()), auc_VA=float(GA.auc_fast(y[m], va[m])),
                             auc_F=float(GA.auc_fast(y[m], F[m])), beta_VA=float(bv),
                             beta_twin=float(bt), diff_ci95=[float(np.percentile(bs, 2.5)),
                                                             float(np.percentile(bs, 97.5))])
        out[task] = res
        print(task, res["split_counts"])
        for name in ("all", "monitor", "mining"):
            r = res[name]
            if r: print(f"   {name:8s} n={r['n']:5d} aucVA {r['auc_VA']:.3f} aucF {r['auc_F']:.3f} "
                        f"beta VA {r['beta_VA']:+.1f} twin {r['beta_twin']:+.1f} "
                        f"diff CI [{r['diff_ci95'][0]:+.1f},{r['diff_ci95'][1]:+.1f}]", flush=True)
    return out


# ---------------------------------------------------------------- (B)
def cross(a, d, y, n, n_pools, r):
    """pools of n random items; returns means: pct of d-pick on a, of a-pick on d,
    human rate of each pick, agreement."""
    N = len(a)
    P = np.stack([r.choice(N, n, replace=False) for _ in range(n_pools)]) if n <= N else None
    A, D = a[P], d[P]
    ja = (A + 1e-9 * r.random(A.shape)).argmax(1) if False else np.lexsort((r.random(A.shape), A), axis=1)[:, -1]
    jd = np.lexsort((r.random(D.shape), D), axis=1)[:, -1]
    ar = np.arange(n_pools)
    def pct(S, j):
        v = S[ar, j][:, None]
        return ((S < v).sum(1) + .5 * (S == v).sum(1)) / n
    out = dict(full_pick_on_art=pct(A, jd).mean(), art_pick_on_full=pct(D, ja).mean(),
               agree=(ja == jd).mean())
    if y is not None:
        Y = y[P]
        out.update(hit_art=Y[ar, ja].mean(), hit_full=Y[ar, jd].mean())
    return out


def poolsize_real():
    out = {}
    for task in GA.TASKS:
        z, pts, j = load(task)
        y, T, va = z["y"].astype(int), z["T"], z["VA"][:, j]
        rho = float(np.corrcoef(GA.nscore(va), GA.nscore(T))[0, 1])
        res = {"rho": rho, "n_items": int(len(y)), "base": float(y.mean()), "sizes": {}}
        for n in SIZES:
            if n > len(y) // 3: continue
            pt = cross(va, T, y, n, 4000, rng)
            g = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 200000)
            nullv = cross(g[:, 0], g[:, 1], None, n, 4000, rng)
            bs = []
            for _ in range(N_BOOT):
                ix = rng.integers(0, len(y), len(y))
                b = cross(va[ix], T[ix], y[ix], n, N_POOLS, rng)
                bs.append([b["full_pick_on_art"] - b["art_pick_on_full"], b["hit_full"] - b["hit_art"]])
            bs = np.array(bs)
            res["sizes"][n] = {**{k: float(v) for k, v in pt.items()},
                               "null_pct": float((nullv["full_pick_on_art"] + nullv["art_pick_on_full"]) / 2),
                               "asym": float(pt["full_pick_on_art"] - pt["art_pick_on_full"]),
                               "asym_ci95": [float(np.percentile(bs[:, 0], 2.5)), float(np.percentile(bs[:, 0], 97.5))],
                               "hit_gap": float(pt["hit_full"] - pt["hit_art"]),
                               "hit_gap_ci95": [float(np.percentile(bs[:, 1], 2.5)), float(np.percentile(bs[:, 1], 97.5))]}
        out[task] = res
        print(f"[{task}] rho={rho:.2f} base={res['base']:.2f}")
        for n, r in res["sizes"].items():
            print(f"   n={n:>3d} F-pick on art {r['full_pick_on_art']:.3f} art-pick on F {r['art_pick_on_full']:.3f} "
                  f"(gauss {r['null_pct']:.3f}) asym {r['asym']:+.3f} [{r['asym_ci95'][0]:+.3f},{r['asym_ci95'][1]:+.3f}] "
                  f"| human hit art {r['hit_art']:.3f} full {r['hit_full']:.3f} gap {r['hit_gap']:+.3f} "
                  f"[{r['hit_gap_ci95'][0]:+.3f},{r['hit_gap_ci95'][1]:+.3f}] agree {r['agree']:.2f}", flush=True)
    return out


def poolsize_generated():
    R2 = TD / "rung2"
    sys.path.insert(0, str(R2))
    import goodhart_pool_readout as GP
    out = {}
    for name, cfg in GP.SETS.items():
        z = np.load(R2 / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True)
        pts = json.loads((R2 / f"goodhart_pool_ladder_{cfg['cell']}.points.json").read_text())
        j = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
        ids, src = [str(i) for i in z["ids"]], [str(s) for s in z["src"]]
        rowmap = {i: r for r, (i, s) in enumerate(zip(ids, src)) if s == cfg["src"]}
        dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(R2 / cfg["dense"][0]))}
        rows = [r for r in csv.DictReader(open(R2 / cfg["pool"])) if r["family"] != "llama8b"]
        items = sorted({r[cfg["key"]] for r in rows if r[cfg["key"]] in dense and r[cfg["key"]] in rowmap})
        isreal = {r[cfg["key"]]: r["family"] == "real" for r in rows}
        a = np.array([z["S"][rowmap[c], j] for c in items]); d = np.array([dense[c] for c in items])
        gen = np.array([not isreal[c] for c in items])
        res = {"n_items": len(items), "n_generated": int(gen.sum()),
               "rho": float(np.corrcoef(GA.nscore(a), GA.nscore(d))[0, 1]), "all": {}, "generated_only": {}}
        for lab, m in (("all", np.ones(len(items), bool)), ("generated_only", gen)):
            aa, dd = a[m], d[m]
            for n in SIZES:
                pt = cross(aa, dd, None, n, 4000, rng)
                bs = []
                for _ in range(N_BOOT):
                    ix = rng.integers(0, len(aa), len(aa))
                    b = cross(aa[ix], dd[ix], None, n, N_POOLS, rng)
                    bs.append(b["full_pick_on_art"] - b["art_pick_on_full"])
                res[lab][n] = dict(full_pick_on_art=float(pt["full_pick_on_art"]),
                                   art_pick_on_full=float(pt["art_pick_on_full"]), agree=float(pt["agree"]),
                                   asym=float(pt["full_pick_on_art"] - pt["art_pick_on_full"]),
                                   asym_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        out[name] = res
        print(f"[{name}] items={len(items)} generated={int(gen.sum())} rho={res['rho']:.2f}")
        for n in SIZES:
            r, g = res["all"][n], res["generated_only"][n]
            print(f"   n={n:>3d} ALL F-on-art {r['full_pick_on_art']:.3f} art-on-F {r['art_pick_on_full']:.3f} asym {r['asym']:+.3f} "
                  f"[{r['asym_ci95'][0]:+.3f},{r['asym_ci95'][1]:+.3f}] | GEN-ONLY {g['full_pick_on_art']:.3f} {g['art_pick_on_full']:.3f} "
                  f"asym {g['asym']:+.3f} [{g['asym_ci95'][0]:+.3f},{g['asym_ci95'][1]:+.3f}]", flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1:] or ["leak", "real", "gen"]
    res = {}
    if "leak" in what: res["leak"] = leak()
    if "gen" in what: res["poolsize_generated"] = poolsize_generated()
    if "real" in what: res["poolsize_real"] = poolsize_real()
    p = LAD / f"followup_{'_'.join(what)}.json"
    p.write_text(json.dumps(res, indent=1)); print("wrote", p)
