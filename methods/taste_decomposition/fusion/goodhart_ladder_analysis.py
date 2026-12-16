#!/usr/bin/env python3
"""Goodhart-direction readouts on the articulation ladder (2026-11-08).

Input: results/goodhart_ladder/<task>.npz from goodhart_ladder_dump.py.

Full model F = the better of T and the full-bank VAT (paper convention
full = max(T, VAT)), held-out scores on the same rows.  Articulated
reference A = the full-bank VA (the most articulated model).

For every ladder model VA_k we build its TWIN: the normal scores of F plus
Gaussian noise, with the noise scale set so the twin's AUC equals VA_k's
(mean over N_TWIN noise draws).  The twin points exactly where F points but
carries only VA_k's accuracy -- the "perfectly aligned" articulated model.
Every difference between VA_k and its twin is off-axis behaviour.

Readouts per ladder point (VA_k and its twin side by side):
  rho      Spearman(score, F) over items                         (direction)
  beta     within-F-decile difference in human positive rate between the
           selector's top 10% and the rest, in points            (Goodhart)
  prec_q   human positive rate in the selector's top q, q in Q    (pressure)
  xA_q     mean normal score of A among the selector's top q     (rubric value)
Ties in a selector's scores are broken at random (averaged over N_TIE draws).
Group bootstrap (N_BOOT, resampling the task's groups) gives per-task CIs for
VA_k minus twin, pooled over the draws at each k.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata, spearmanr

HERE = Path(__file__).resolve().parent
DIR = HERE.parent / "results" / "goodhart_ladder"
TASKS = ["cw_community", "hashtagwars_verdict", "jokes_community",
         "mathse_accepted_verdict", "mathse_vote_score", "nc_outcome",
         "nc_responded", "peer_curation", "peer_revealed", "peer_verdict",
         "press_verdict"]
Q = (0.5, 0.2, 0.1, 0.05, 0.02)
N_TWIN, N_TIE, N_BOOT = 30, 10, 500
SEED = 20261108


def auc_fast(y, s):
    r = rankdata(s)
    npos = y.sum()
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def nscore(s):
    return norm.ppf(rankdata(s) / (len(s) + 1))


def fit_twin(zF, y, target, eps):
    """sigma such that mean AUC(zF + sigma*eps_m) == target."""
    if target >= auc_fast(y, zF):
        return 0.0
    if target <= 0.5:
        return np.inf
    lo, hi = 0.0, 50.0
    for _ in range(30):
        mid = (lo + hi) / 2
        a = np.mean([auc_fast(y, zF + mid * e) for e in eps])
        lo, hi = (mid, hi) if a > target else (lo, mid)
    return (lo + hi) / 2


def top_mask(s, q, rng):
    """Boolean mask of the top ceil(q n) items, ties broken at random."""
    n = len(s)
    m = int(np.ceil(q * n))
    order = np.lexsort((rng.random(n), -s))
    out = np.zeros(n, bool)
    out[order[:m]] = True
    return out


def selection_stats(s, y, zA, Fbin, rng, n_tie=N_TIE):
    """Per-item weights for each readout, averaged over tie draws.
    Returns dict of item-level vectors so a group bootstrap can reuse them."""
    w = {q: np.zeros(len(y)) for q in Q}
    for _ in range(n_tie):
        for q in Q:
            w[q] += top_mask(s, q, rng)
    return {q: w[q] / n_tie for q in Q}


def readouts(W, y, zA, Fbin, idx=None):
    """W: {q: item weight in top q}.  idx: bootstrap row index (with repeats)."""
    if idx is not None:
        y, zA, Fbin = y[idx], zA[idx], Fbin[idx]
        W = {q: W[q][idx] for q in W}
    out = {}
    for q in Q:
        wq = W[q]
        out[f"prec_{q}"] = float((wq * y).sum() / wq.sum())
        out[f"xA_{q}"] = float((wq * zA).sum() / wq.sum())
    # beta: within-F-decile difference, top 10% vs rest, weighted over bins by
    # the selector's top mass in that bin
    wt = W[0.1]
    num = den = 0.0
    for b in np.unique(Fbin):
        m = Fbin == b
        wt_b, wr_b = wt[m], 1 - wt[m]
        if wt_b.sum() < 1e-9 or wr_b.sum() < 1e-9:
            continue
        d = (wt_b * y[m]).sum() / wt_b.sum() - (wr_b * y[m]).sum() / wr_b.sum()
        num += wt_b.sum() * d
        den += wt_b.sum()
    out["beta"] = float(100 * num / den) if den > 0 else np.nan
    return out


def task_readouts(task):
    z = np.load(DIR / f"{task}.npz", allow_pickle=True)
    pts = json.loads((DIR / f"{task}.points.json").read_text())
    y = z["y"].astype(int)
    groups = z["groups"]
    T, VA, VAT = z["T"], z["VA"], z["VAT"]
    p_all = max(p["k"] for p in pts)
    j_all = [j for j, p in enumerate(pts) if p["k"] == p_all][0]
    auc_T, auc_VAT = auc_fast(y, T), auc_fast(y, VAT[:, j_all])
    F = VAT[:, j_all] if auc_VAT >= auc_T else T
    F_name = "VAT" if auc_VAT >= auc_T else "T"
    zF, zA = nscore(F), nscore(VA[:, j_all])
    Fbin = np.minimum((rankdata(F, method="ordinal") - 1) * 10 // len(F), 9).astype(int)
    rng = np.random.default_rng(SEED)
    eps = rng.standard_normal((N_TWIN, len(y)))
    base = float(y.mean())

    # group bootstrap index sets, shared by every selector (paired)
    ug = np.unique(groups)
    rows_of = {g: np.flatnonzero(groups == g) for g in ug}
    boots = [np.concatenate([rows_of[g] for g in rng.choice(ug, len(ug))])
             for _ in range(N_BOOT)]

    full_W = selection_stats(F, y, zA, Fbin, rng)
    full = readouts(full_W, y, zA, Fbin)
    full.update(rho=1.0, auc=float(max(auc_T, auc_VAT)))

    rows = []
    for j, p in enumerate(pts):
        s = VA[:, j]
        a = auc_fast(y, s)
        sig = fit_twin(zF, y, a, eps[:8])
        W_va = selection_stats(s, y, zA, Fbin, rng)
        r_va = readouts(W_va, y, zA, Fbin)
        r_va["rho"] = float(spearmanr(s, F).statistic)
        # twin: average its item weights over noise draws
        Wt = {q: np.zeros(len(y)) for q in Q}
        rho_t, auc_t = [], []
        for e in eps[:N_TWIN]:
            tw = zF + (sig if np.isfinite(sig) else 1e6) * e
            Wi = selection_stats(tw, y, zA, Fbin, rng, n_tie=1)
            for q in Q:
                Wt[q] += Wi[q] / N_TWIN
            rho_t.append(spearmanr(tw, F).statistic)
            auc_t.append(auc_fast(y, tw))
        r_tw = readouts(Wt, y, zA, Fbin)
        r_tw["rho"] = float(np.mean(rho_t))
        rows.append(dict(task=task, k=p["k"], rep=p["rep"], pass_=p["pass_"],
                         is_all=p["k"] == p_all, auc_VA=float(a),
                         auc_twin=float(np.mean(auc_t)), sigma=float(sig),
                         VA=r_va, twin=r_tw, _W_va=W_va, _W_tw=Wt))

    # per-k bootstrap of (VA - twin), pooled over draws at that k
    ks = sorted({r["k"] for r in rows})
    per_k = []
    for k in ks:
        rk = [r for r in rows if r["k"] == k]
        keys = ["beta"] + [f"prec_{q}" for q in Q]
        point = {key: float(np.mean([r["VA"][key] - r["twin"][key] for r in rk]))
                 for key in keys}
        point["rho"] = float(np.mean([r["VA"]["rho"] - r["twin"]["rho"] for r in rk]))
        bs = {key: [] for key in keys}
        for idx in boots:
            if y[idx].min() == y[idx].max():
                continue
            for key in keys:
                bs[key].append(np.mean([
                    readouts(r["_W_va"], y, zA, Fbin, idx)[key] -
                    readouts(r["_W_tw"], y, zA, Fbin, idx)[key] for r in rk]))
        ci = {key: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
              for key, v in bs.items()}
        per_k.append(dict(k=k, is_all=k == ks[-1], n_draws=len(rk),
                          auc_VA=float(np.mean([r["auc_VA"] for r in rk])),
                          VA={key: float(np.mean([r["VA"][key] for r in rk]))
                              for key in rk[0]["VA"]},
                          twin={key: float(np.mean([r["twin"][key] for r in rk]))
                                for key in rk[0]["twin"]},
                          VA_minus_twin=point, ci95=ci))
    for r in rows:
        r.pop("_W_va"); r.pop("_W_tw")
    return dict(task=task, n=int(len(y)), n_groups=int(len(ug)), base_rate=base,
                F=F_name, auc_T=float(auc_T), auc_VAT_all=float(auc_VAT),
                n_criteria=int(p_all), full=full, per_k=per_k, points=rows)


def main():
    import sys
    tasks = sys.argv[1:] or TASKS
    out = {}
    for t in tasks:
        if not (DIR / f"{t}.npz").exists():
            print(f"[{t}] missing"); continue
        out[t] = task_readouts(t)
        pk = out[t]["per_k"]
        print(f"[{t}] F={out[t]['F']} base={out[t]['base_rate']:.2f} "
              f"full prec@.1={out[t]['full']['prec_0.1']:.3f}")
        for r in pk:
            d, c = r["VA_minus_twin"], r["ci95"]
            print(f"   k={r['k']:>3d} aucVA={r['auc_VA']:.3f} "
                  f"rho {r['VA']['rho']:.2f}/{r['twin']['rho']:.2f} "
                  f"beta {r['VA']['beta']:+5.1f}/{r['twin']['beta']:+5.1f} "
                  f"[{c['beta'][0]:+.1f},{c['beta'][1]:+.1f}] "
                  f"prec.1 {r['VA']['prec_0.1']:.3f}/{r['twin']['prec_0.1']:.3f} "
                  f"prec.02 {r['VA']['prec_0.02']:.3f}/{r['twin']['prec_0.02']:.3f} "
                  f"xA.1 {r['VA']['xA_0.1']:.2f}/{r['twin']['xA_0.1']:.2f}", flush=True)
    name = "summary.json" if len(tasks) == len(TASKS) else f"summary_{'_'.join(tasks)}.json"
    (DIR / name).write_text(json.dumps(out, indent=1))
    print("wrote", DIR / name)


if __name__ == "__main__":
    main()
