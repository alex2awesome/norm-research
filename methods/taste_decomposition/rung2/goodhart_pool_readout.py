#!/usr/bin/env python3
"""Goodhart-direction readout on the generated pools (2026-11-08).

Inputs: goodhart_pool_ladder_<cell>.npz (per-candidate VA_k scores, same
criteria subsets as the real-item ladder), the pools' dense (full-channel)
scores, and results/goodhart_ladder/<task>.npz (held-out real-item scores).

Pools: the paper's sets (CW150 = cw v2, CW402 = cw e2, jokes, Math.SE), the
dense model's own family (llama8b) dropped, as in the paper's readouts.

For every ladder point VA_k:
  full_pct  where VA_k's top pick sits on the dense (full) ranking of its pool
  art_pct   where it sits on the full-bank articulated ranking (VA_all)
            (percentile rank, .5 = random pick; ties at the top averaged)
TWIN_k = normal scores of the dense model + Gaussian noise, the noise scale set
on the REAL items so AUC(twin) = AUC(VA_k) against human labels, i.e. a
proxy exactly as accurate on real data as VA_k but pointing where the full
model points.  Same readouts for the twin (mean over N_TWIN draws).

The twin's noise lives on the real dense-score scale: generated candidates are
mapped onto it through the empirical CDF of T on the real held-out rows.

The same readouts on REAL-item pseudo-pools (sets of real held-out items, same
size as the generated pools; full channel = T) give the shortfall that the
direction difference alone produces.  Generated pools are about half as spread
on the dense scale as random real sets, which handicaps any noisy selector, so
the primary real comparison is SPREAD-MATCHED: each pseudo-pool is drawn from a
window of the real dense scale whose width matches the generated pools' mean
within-pool SD.  Random pseudo-pools are kept as a secondary readout.  The
generated-minus-real contrast isolates what generating candidates (optimization
pressure off the human distribution) adds.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
TD = HERE.parent
LAD = TD / "results" / "goodhart_ladder"
N_TWIN, N_BOOT, N_PSEUDO, SEED = 200, 2000, 3000, 20261108
SETS = {
    "CW150": dict(cell="cw", task="cw_community", src="v2", pool="rung2v2_pool_cw.csv",
                  dense=("rung2_dense_scores_cw_full_v2.csv", "dense_full_v2_prob"), key="cand_id",
                  pid="prompt_id"),
    "CW402": dict(cell="cw", task="cw_community", src="e2", pool="rung2_e2_pool_cw.csv",
                  dense=("rung2_dense_scores_cw_full_e2.csv", "dense_full_e2_prob"), key="cand_id",
                  pid="prompt_id"),
    "jokes": dict(cell="jokes", task="jokes_community", src="e1",
                  pool="rung2_e1_bank_selector_scores_jokes.csv",
                  dense=("rung2_e1_dense_scores_jokes.csv", "dense_prob"), key="id", pid="pool_id"),
    "mathse": dict(cell="mathse", task="mathse_vote_score", src="e1",
                   pool="rung2_e1_bank_selector_scores_mathse.csv",
                   dense=("rung2_e1_dense_scores_mathse.csv", "dense_prob"), key="id", pid="pool_id"),
}


def auc_fast(y, s):
    r = rankdata(s)
    npos = y.sum()
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def nscore(s):
    return norm.ppf(rankdata(s) / (len(s) + 1))


def fit_sigma(z, y, target, eps):
    if target >= auc_fast(y, z):
        return 0.0
    if target <= 0.5:
        return np.inf
    lo, hi = 0.0, 50.0
    for _ in range(30):
        mid = (lo + hi) / 2
        a = np.mean([auc_fast(y, z + mid * e) for e in eps])
        lo, hi = (mid, hi) if a > target else (lo, mid)
    return (lo + hi) / 2


def pct_of_pick(sel, ref, pools):
    """Per pool: percentile of sel's top pick on ref's ranking (ties at the top
    of sel averaged).  pools: list of index arrays."""
    out = np.empty(len(pools))
    for i, ix in enumerate(pools):
        s, r = sel[ix], ref[ix]
        tops = np.flatnonzero(s == s.max())
        out[i] = np.mean([(r < r[t]).mean() + 0.5 * (r == r[t]).mean() for t in tops])
    return out


def pct_batch(sel_draws, ref, P, mask):
    """Vectorised over noise draws for padded pools P (n_pools x m, -1 pad)."""
    D = sel_draws[:, P]                               # draws x pools x m
    D = np.where(mask[None], D, -np.inf)
    pick = P[np.arange(P.shape[0])[None, :], D.argmax(2)]   # draws x pools
    R = ref[P]                                        # pools x m
    rp = ref[pick]                                    # draws x pools
    less = ((R[None] < rp[..., None]) & mask[None]).sum(2)
    eq = ((R[None] == rp[..., None]) & mask[None]).sum(2)
    n = mask.sum(1)[None]
    return (less + 0.5 * eq) / n                      # draws x pools


def pad(pools):
    m = max(len(p) for p in pools)
    P = np.full((len(pools), m), 0)
    M = np.zeros((len(pools), m), bool)
    for i, p in enumerate(pools):
        P[i, :len(p)] = p
        M[i, :len(p)] = True
    return P, M


def run_set(name, cfg, rng):
    z = np.load(HERE / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True)
    pts = json.loads((HERE / f"goodhart_pool_ladder_{cfg['cell']}.points.json").read_text())
    S, ids_all, src = z["S"], [str(i) for i in z["ids"]], [str(s) for s in z["src"]]
    rowmap = {i: r for r, (i, s) in enumerate(zip(ids_all, src)) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]])
             for r in csv.DictReader(open(HERE / cfg["dense"][0]))}
    pool_rows = [r for r in csv.DictReader(open(HERE / cfg["pool"])) if r["family"] != "llama8b"]
    by = {}
    for r in pool_rows:
        cid = r[cfg["key"]]
        if cid in dense and cid in rowmap:
            by.setdefault(r[cfg["pid"]], []).append(cid)
    items = sorted({c for v in by.values() for c in v})
    pos = {c: i for i, c in enumerate(items)}
    pools = [np.array([pos[c] for c in v]) for _, v in sorted(by.items())]
    Sx = S[[rowmap[c] for c in items]]
    dx = np.array([dense[c] for c in items])
    jall = [j for j, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    art = Sx[:, jall]
    P, M = pad(pools)
    sizes = np.array([len(p) for p in pools])

    # real-item side: held-out scores of the same ladder points on the task's E rows
    zr = np.load(LAD / f"{cfg['task']}.npz", allow_pickle=True)
    rpts = json.loads((LAD / f"{cfg['task']}.points.json").read_text())
    assert [p["cols"] for p in rpts] == [p["cols"] for p in pts], "ladder points differ"
    yR, TR, VAR = zr["y"].astype(int), zr["T"], zr["VA"]
    zT = nscore(TR)
    srt = np.sort(TR)                                  # generated -> real dense scale
    ecdf = (np.searchsorted(srt, dx, side="right") + 0.5) / (len(TR) + 1)
    zd = norm.ppf(np.clip(ecdf, 1e-4, 1 - 1e-4))
    sd_gen = float(np.mean([zd[ix].std() for ix in pools]))
    epsR = rng.standard_normal((8, len(yR)))
    m_ps = int(np.median(sizes))
    PRr = np.stack([rng.choice(len(yR), m_ps, replace=False) for _ in range(N_PSEUDO)])
    order = np.argsort(zT)
    zs = zT[order]
    def windows(h, n):
        out = []
        while len(out) < n:
            c = zT[rng.integers(len(zT))]
            lo, hi = np.searchsorted(zs, c - h), np.searchsorted(zs, c + h)
            if hi - lo >= m_ps:
                out.append(order[lo + rng.choice(hi - lo, m_ps, replace=False)])
        return np.stack(out)

    h = np.sqrt(3) * sd_gen                           # uniform window, then calibrate
    for _ in range(6):                                # so the mean within-pool SD matches
        sd_h = np.mean([zT[ix].std() for ix in windows(h, 600)])
        h *= sd_gen / sd_h
    PRs = windows(h, N_PSEUDO)
    sd_real_matched = float(np.mean([zT[ix].std() for ix in PRs]))
    artR = VAR[:, jall]

    dense_pick = dict(full=float(pct_of_pick(dx, dx, pools).mean()),
                      art=float(pct_of_pick(dx, art, pools).mean()))
    REAL = {"matched": (PRs, np.ones_like(PRs, bool)), "random": (PRr, np.ones_like(PRr, bool))}
    dense_pick_real = {nm: dict(art=float(pct_batch(TR[None], artR, PRx, MRx).mean()))
                       for nm, (PRx, MRx) in REAL.items()}
    rows = []
    for j, p in enumerate(pts):
        sig = fit_sigma(zT, yR, rpts[j]["auc_VA"], epsR)
        sg = sig if np.isfinite(sig) else 1e6
        # generated pools
        va_full = pct_of_pick(Sx[:, j], dx, pools)
        va_art = pct_of_pick(Sx[:, j], art, pools)
        tw = zd[None] + sg * rng.standard_normal((N_TWIN, len(items)))
        tw_full = pct_batch(tw, dx, P, M).mean(0)      # per pool, mean over draws
        tw_art = pct_batch(tw, art, P, M).mean(0)
        # real pseudo-pools (spread-matched = primary, random = secondary)
        twr = zT[None] + sg * rng.standard_normal((40, len(yR)))
        real = {}
        for nm, (PRx, MRx) in REAL.items():
            real[nm] = dict(va_full=pct_batch(VAR[:, j][None], TR, PRx, MRx)[0],
                            va_art=pct_batch(VAR[:, j][None], artR, PRx, MRx)[0],
                            tw_full=pct_batch(twr, TR, PRx, MRx).mean(0),
                            tw_art=pct_batch(twr, artR, PRx, MRx).mean(0))
        rows.append(dict(k=p["k"], rep=p["rep"], is_all=j == jall, auc_VA_real=rpts[j]["auc_VA"],
                         sigma=float(sig),
                         gen=dict(va_full=va_full, va_art=va_art, tw_full=tw_full, tw_art=tw_art),
                         real=real["matched"], real_random=real["random"]))
    ks = sorted({r["k"] for r in rows})
    per_k = []
    for k in ks:
        rk = [r for r in rows if r["k"] == k]
        g = {key: np.mean([r["gen"][key] for r in rk], 0) for key in rk[0]["gen"]}
        rl = {key: np.mean([r["real"][key] for r in rk], 0) for key in rk[0]["real"]}
        rr = {key: np.mean([r["real_random"][key] for r in rk], 0) for key in rk[0]["real"]}
        short_g = g["tw_full"] - g["va_full"]           # per pool
        short_r = rl["tw_full"] - rl["va_full"]         # per pseudo-pool
        bs_g = [short_g[rng.integers(0, len(short_g), len(short_g))].mean() for _ in range(N_BOOT)]
        bs_r = [short_r[rng.integers(0, len(short_r), len(short_r))].mean() for _ in range(N_BOOT)]
        bs_d = np.array(bs_g) - np.array(bs_r)
        per_k.append(dict(
            k=k, is_all=k == ks[-1], n_draws=len(rk),
            auc_VA_real=float(np.mean([r["auc_VA_real"] for r in rk])),
            gen={key: float(v.mean()) for key, v in g.items()},
            real={key: float(v.mean()) for key, v in rl.items()},
            real_random={key: float(v.mean()) for key, v in rr.items()},
            shortfall_real_random=float((rr["tw_full"] - rr["va_full"]).mean()),
            shortfall_gen=float(short_g.mean()),
            shortfall_gen_ci95=[float(np.percentile(bs_g, 2.5)), float(np.percentile(bs_g, 97.5))],
            shortfall_real=float(short_r.mean()),
            shortfall_real_ci95=[float(np.percentile(bs_r, 2.5)), float(np.percentile(bs_r, 97.5))],
            gen_minus_real=float(short_g.mean() - short_r.mean()),
            gen_minus_real_ci95=[float(np.percentile(bs_d, 2.5)), float(np.percentile(bs_d, 97.5))],
        ))
    return dict(set=name, task=cfg["task"], n_pools=len(pools), pool_size_median=m_ps,
                n_items=len(items), sd_within_gen=sd_gen, sd_within_real_matched=sd_real_matched,
                dense_pick=dense_pick, dense_pick_real=dense_pick_real,
                per_k=per_k,
                per_pool_all=dict(va_full=rows[jall]["gen"]["va_full"].tolist(),
                                  tw_full=rows[jall]["gen"]["tw_full"].tolist()))


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    for name, cfg in SETS.items():
        r = run_set(name, cfg, rng)
        out[name] = r
        print(f"[{name}] pools={r['n_pools']} size~{r['pool_size_median']} within-SD gen "
              f"{r['sd_within_gen']:.2f} real-matched {r['sd_within_real_matched']:.2f} | "
              f"dense pick on art: gen {r['dense_pick']['art']:.3f} real-matched "
              f"{r['dense_pick_real']['matched']['art']:.3f}")
        for q in r["per_k"]:
            g, rl = q["gen"], q["real"]
            print(f"   k={q['k']:>3d} auc={q['auc_VA_real']:.3f} GEN full VA {g['va_full']:.3f} "
                  f"twin {g['tw_full']:.3f} short {q['shortfall_gen']:+.3f} | REAL VA "
                  f"{rl['va_full']:.3f} twin {rl['tw_full']:.3f} short {q['shortfall_real']:+.3f} (rand {q['shortfall_real_random']:+.3f})"
                  f" | gen-real {q['gen_minus_real']:+.3f} [{q['gen_minus_real_ci95'][0]:+.3f},"
                  f"{q['gen_minus_real_ci95'][1]:+.3f}] | art VA {g['va_art']:.2f} twin {g['tw_art']:.2f}",
                  flush=True)
    (LAD / "pool_summary.json").write_text(json.dumps(out, indent=1))
    print("wrote", LAD / "pool_summary.json")


if __name__ == "__main__":
    main()
