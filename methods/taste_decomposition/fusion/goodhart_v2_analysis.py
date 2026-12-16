#!/usr/bin/env python3
"""Goodhart v2, step 2: the preference plane and selection pressure, real items.

Plane (per task, held-out rows, normal scores):
  a   = articulated score (full-bank VA, 3-seed OOF)
  tau = tacit remainder   = residual of the dense score T on a (linear), unit variance.
        Uncorrelated with a over the whole task by construction; its value among
        the TOP of a is free, and is the Goodhart test.
Human direction: logistic y ~ a + tau; (beta_a, beta_tau) is where people point.
  tacit share = beta_tau^2 / (beta_a^2 + beta_tau^2).

Selection pressure: best-of-n, n = 2 ... 256, exact (no Monte Carlo): an item of
rank r among N is the best of n draws with probability ((N-r+1)/N)^n - ((N-r)/N)^n;
tied items share their weights.  For selectors VA (rubric), T (dense), VAT (fused):
  d_a, d_tau  where the pick sits in the plane,  lift = human rate of pick - base.
Group bootstrap (resample the task's groups) for CIs.
Ladder (11 tasks): the same for VA_k (k = 4 ... 64 criteria), seed-0 fits.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "results" / "goodhart_v2"
LAD = HERE.parent / "results" / "goodhart_ladder"
NS = (2, 4, 8, 16, 32, 64, 128, 256)
N_BOOT = 400
SEL = ("VA", "T", "VAT")


def nscore(s):
    return norm.ppf(rankdata(s) / (len(s) + 1))


def pick_weights(s, n):
    """P(item is the best of n iid draws from the task), ties share weight."""
    N = len(s)
    r = rankdata(-s, method="ordinal")                      # 1 = best
    w = ((N - r + 1) / N) ** n - ((N - r) / N) ** n
    _, inv = np.unique(s, return_inverse=True)
    sums = np.bincount(inv, w); cnt = np.bincount(inv)
    return (sums / cnt)[inv]


def plane(y, VA, T):
    a, zt = nscore(VA), nscore(T)
    b = float(np.cov(a, zt)[0, 1] / a.var())
    res = zt - b * a
    tau = res / res.std()
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.column_stack([a, tau]), y)
    ba, bt = map(float, lr.coef_[0])
    return a, tau, b, float(res.std()), ba, bt


def curves(y, a, tau, scores):
    out = {}
    base = y.mean()
    for name, s in scores.items():
        out[name] = {}
        for n in NS:
            w = pick_weights(s, n)
            out[name][n] = (float(w @ a), float(w @ tau), float(w @ y - base))
    return out


def task(name):
    z = np.load(V2 / f"{name}.npz", allow_pickle=True)
    y, g = z["y"].astype(int), z["groups"]
    S = {"VA": z["VA"], "T": z["T"], "VAT": z["VAT"]}
    a, tau, b, s_res, ba, bt = plane(y, S["VA"], S["T"])
    pt = curves(y, a, tau, S)
    ladder = None
    lp = LAD / f"{name}.npz"
    if lp.exists():
        lz = np.load(lp, allow_pickle=True); lpts = json.loads((LAD / f"{name}.points.json").read_text())
        if list(lz["ids"]) == list(z["ids"]):
            ladder = {}
            for k in sorted({p["k"] for p in lpts}):
                cols = [j for j, p in enumerate(lpts) if p["k"] == k]
                per = [curves(y, a, tau, {"x": lz["VA"][:, j]})["x"] for j in cols]
                ladder[k] = {n: [float(np.mean([p[n][i] for p in per])) for i in range(3)] for n in NS}
    # group bootstrap
    ug = np.unique(g); rows = {u: np.flatnonzero(g == u) for u in ug}
    rng = np.random.default_rng(7)
    B = {"ba": [], "bt": [], "share": [], "cur": []}
    for _ in range(N_BOOT):
        ix = np.concatenate([rows[u] for u in rng.choice(ug, len(ug))])
        yy = y[ix]
        if yy.min() == yy.max(): continue
        aa, tt, _, _, ba_, bt_ = plane(yy, S["VA"][ix], S["T"][ix])
        c = curves(yy, aa, tt, {k: v[ix] for k, v in S.items()})
        B["ba"].append(ba_); B["bt"].append(bt_); B["share"].append(bt_ ** 2 / (ba_ ** 2 + bt_ ** 2))
        B["cur"].append([[c[s][n] for n in NS] for s in SEL])
    cur = np.array(B["cur"])                                  # boot x sel x n x 3
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    res = dict(task=name, n=int(len(y)), n_groups=int(len(ug)), base=float(y.mean()), b=b,
               beta_a=ba, beta_tau=bt, tacit_share=bt ** 2 / (ba ** 2 + bt ** 2),
               beta_a_ci=ci(B["ba"]), beta_tau_ci=ci(B["bt"]), tacit_share_ci=ci(B["share"]),
               curves={s: {n: dict(d_a=pt[s][n][0], d_tau=pt[s][n][1], lift=pt[s][n][2],
                                   d_a_ci=ci(cur[:, i, j, 0]), d_tau_ci=ci(cur[:, i, j, 1]),
                                   lift_ci=ci(cur[:, i, j, 2]))
                           for j, n in enumerate(NS)} for i, s in enumerate(SEL)},
               gap_lift={n: dict(VAT_minus_VA=pt["VAT"][n][2] - pt["VA"][n][2],
                                 ci=ci(cur[:, 2, j, 2] - cur[:, 0, j, 2]),
                                 T_minus_VA=pt["T"][n][2] - pt["VA"][n][2],
                                 ci_T=ci(cur[:, 1, j, 2] - cur[:, 0, j, 2])) for j, n in enumerate(NS)},
               ladder=ladder)
    return res


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in V2.glob("*.npz"))
    out = {}
    for nm in names:
        r = task(nm); out[nm] = r
        c = r["curves"]
        print(f"[{nm}] n={r['n']} base={r['base']:.2f} human dir: beta_a {r['beta_a']:+.2f} "
              f"beta_tau {r['beta_tau']:+.2f} tacit share {r['tacit_share']:.2f} "
              f"[{r['tacit_share_ci'][0]:.2f},{r['tacit_share_ci'][1]:.2f}]")
        for n in (4, 16, 64, 256):
            print(f"   n={n:>3d} " + " | ".join(
                f"{s}: a {c[s][n]['d_a']:+.2f} tau {c[s][n]['d_tau']:+.2f} "
                f"[{c[s][n]['d_tau_ci'][0]:+.2f},{c[s][n]['d_tau_ci'][1]:+.2f}] lift {c[s][n]['lift']:+.3f}"
                for s in SEL), flush=True)
    (V2 / "plane_summary.json").write_text(json.dumps(out, indent=1))
    print("wrote", V2 / "plane_summary.json")
