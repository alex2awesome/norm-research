#!/usr/bin/env python3
"""Checks on the cross-outcome results of xoutcome_readout.py (science item sets).

  citation   verdict_to_citation: the accept decision is known for 421 of the 520 papers and is "accept" for every one of them,
             so the decision cannot explain the result. Repeated (i) on those 421, (ii) on papers rendered with the verdict
             record's own abstract, (iii) per class (stored / scored now), (iv) per year, and (v) with the continuous
             outcome (within-year citation percentile; Spearman, and partial Spearman given a).
  award      verdict_to_bestpaper, revealed_to_bestpaper: award papers are compared with the sampled non-award papers of the
             SAME venue-year (within-group AUC = share of award / non-award pairs of one venue-year ranked correctly), per venue,
             and with venue-year fixed effects removed from every score (scores centred within venue-year, logistic on a and tau).
  oral       verdict_to_oral, revealed_to_oral: within-year AUC.
Bootstrap over groups (venue-years, or papers), 2,000 draws.

  python3 xoutcome_checks.py  -> ../../results/goodhart_v2/xoutcome_checks.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xoutcome_readout as XR, xoutcome as XO  # noqa: E402
VP = XR.VP
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "xoutcome_checks.json"
rng = np.random.default_rng(20261115); B = 2000


def load(name):
    P = XO.PAIRS[name]; x = P["x"]; L = XO.labels(name); Ar, Dr, _ = XR.reference(x); fl = XR.flip_x(x)
    S = XR.stored_scores(x); Xs, frame_ok, _ = XR.x_scores(x, name); rows = []
    for i, l in L.items():
        sc = S.get(l["key"]) if l["cls"] == "stored" else Xs.get(i)
        if sc is None or (l["cls"] == "frame" and not frame_ok):
            continue
        rows.append(dict(l, id=i, A=sc[0], D=sc[1]))
    if len(rows) < 30:
        return None
    if fl:
        Dr = 1 - Dr
    A = np.array([r["A"] for r in rows]); D = np.array([r["D"] for r in rows]); D = 1 - D if fl else D
    ar, zr = VP.ecdf_z(Ar, Ar), VP.ecdf_z(Dr, Dr); b = float(np.cov(ar, zr)[0, 1] / ar.var()); rr = zr - b * ar
    a, zd = VP.ecdf_z(Ar, A), VP.ecdf_z(Dr, D); tau = (zd - b * a - rr.mean()) / rr.std()
    y = np.array([r["y"] for r in rows], int); y = 1 - y if P["y_flip"] else y
    return rows, y, a, zd, tau


def ci(point, draws):
    d = np.array([v for v in draws if v is not None and not np.isnan(v)], float)
    return [None if point is None or np.isnan(point) else float(point), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) > 50 else [point, None, None]


def boot_groups(g, fn):
    """fn(index array) -> float; bootstrap over the groups in g"""
    ug = np.unique(g); gix = {u: np.flatnonzero(g == u) for u in ug}; pt = fn(np.arange(len(g))); bs = []
    for _ in range(B):
        ix = np.concatenate([gix[u] for u in rng.choice(ug, len(ug))])
        try:
            bs.append(fn(ix))
        except Exception:                            # noqa: BLE001 (a draw without both classes)
            pass
    return ci(pt, bs)


def auc_sub(y, s, m, g):
    m = np.asarray(m, bool)
    return boot_groups(g[m], lambda ix: XR.auc(y[m][ix], s[m][ix])) + [int(m.sum()), int(y[m].sum())]


def within_auc(y, s, g, ix):
    """share of (positive, negative) pairs of one group ranked correctly, pooled over groups; ties count one half"""
    n = c = 0.0; yy, ss, gg = y[ix], s[ix], g[ix]
    order = np.argsort(gg, kind="stable"); yy, ss, gg = yy[order], ss[order], gg[order]
    cuts = np.flatnonzero(np.r_[True, gg[1:] != gg[:-1], True])
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        p, q = ss[lo:hi][yy[lo:hi] == 1], ss[lo:hi][yy[lo:hi] == 0]
        if len(p) and len(q):
            d = p[:, None] - q[None, :]; n += d.size; c += (d > 0).sum() + .5 * (d == 0).sum()
    return c / n if n else np.nan


def centred(v, g):
    out = v.astype(float).copy()
    for u in np.unique(g):
        m = g == u; out[m] -= v[m].mean()
    return out


def fe_logit(y, a, tau, g, ix):
    """logistic of Y on a and tau after centring both within group (approximate fixed effects), standardised coefficients"""
    aa, tt, yy, gg = a[ix], tau[ix], y[ix], g[ix]
    ca, ct = centred(aa, gg), centred(tt, gg); X = np.c_[ca / ca.std(), ct / ct.std(), centred(yy.astype(float) * 0 + 1, gg)]
    # group share of positives as an offset-like covariate keeps the intercept from absorbing between-group base rates
    base = np.array([yy[gg == u].mean() for u in gg]); lo = np.log(np.clip(base, 1e-3, 1 - 1e-3) / (1 - np.clip(base, 1e-3, 1 - 1e-3)))
    beta = XR.logit(np.c_[X[:, :2], (lo - lo.mean()) / (lo.std() + 1e-9)], yy)
    return beta


def spearman(u, v):
    r = lambda x: np.argsort(np.argsort(x)).astype(float)
    return float(np.corrcoef(r(u), r(v))[0, 1])


def partial_spearman(u, v, w):
    r = lambda x: np.argsort(np.argsort(x)).astype(float)
    ru, rv, rw = r(u), r(v), r(w); res = lambda p, q: p - np.polyval(np.polyfit(q, p, 1), q)
    return float(np.corrcoef(res(ru, rw), res(rv, rw))[0, 1])


def citation():
    d = load("verdict_to_citation")
    if d is None:
        return None
    rows, y, a, zd, tau = d; g = np.array([str(r["group"]) for r in rows]); out = {}
    xl = np.array([r.get("x_label") for r in rows], object); src = np.array([r.get("text_source") for r in rows]); cls = np.array([r["cls"] for r in rows])
    yr = np.array([r["year"] for r in rows]); pct = np.array([np.nan if r.get("percentile") is None else float(r["percentile"]) for r in rows])
    out["accept_decision"] = {str(k): int((xl == k).sum()) for k in set(xl)}
    subs = {"all": np.ones(len(y), bool), "decision known (all accepted)": xl == 1, "decision unknown": np.array([v is None for v in xl]),
            "abstract from the verdict record": src == "verdict", "abstract from OpenAlex": src == "openalex", "stored": cls == "stored", "scored now": cls == "fresh"}
    out["auc"] = {k: dict(a=auc_sub(y, a, m, g), dense=auc_sub(y, zd, m, g), tau=auc_sub(y, tau, m, g)) for k, m in subs.items() if m.sum() >= 30 and 0 < y[m].sum() < m.sum()}
    out["auc_tau_by_year"] = {int(u): [XR.auc(y[yr == u], tau[yr == u]), int((yr == u).sum())] for u in np.unique(yr) if 0 < y[yr == u].sum() < (yr == u).sum()}
    out["within_year_auc"] = {k: boot_groups(g, lambda ix, s=s: within_auc(y, s, yr.astype(str), ix)) for k, s in (("a", a), ("dense", zd), ("tau", tau))}
    ok = ~np.isnan(pct)
    out["percentile"] = dict(n=int(ok.sum()), spearman_a=boot_groups(g[ok], lambda ix: spearman(a[ok][ix], pct[ok][ix])), spearman_dense=boot_groups(g[ok], lambda ix: spearman(zd[ok][ix], pct[ok][ix])),
                             spearman_tau=boot_groups(g[ok], lambda ix: spearman(tau[ok][ix], pct[ok][ix])),
                             partial_dense_given_a=boot_groups(g[ok], lambda ix: partial_spearman(zd[ok][ix], pct[ok][ix], a[ok][ix])))
    return out


def award(name, group_key="group"):
    d = load(name)
    if d is None:
        return None
    rows, y, a, zd, tau = d; g = np.array([str(r[group_key]) for r in rows]); venue = np.array([str(r["group"]).rsplit("_", 1)[0].rsplit("|", 1)[0] for r in rows]); out = dict(n=int(len(y)), positives=int(y.sum()), groups=int(len(np.unique(g))))
    out["within_group_auc"] = {k: boot_groups(g, lambda ix, s=s: within_auc(y, s, g, ix)) for k, s in (("a", a), ("dense", zd), ("tau", tau), ("a+dense", a + zd))}
    out["within_group_auc_dense_minus_a"] = boot_groups(g, lambda ix: within_auc(y, zd, g, ix) - within_auc(y, a, g, ix))
    out["within_group_auc_both_minus_a"] = boot_groups(g, lambda ix: within_auc(y, a + zd, g, ix) - within_auc(y, a, g, ix))
    fe = lambda k: boot_groups(g, lambda ix: float(fe_logit(y, a, tau, g, ix)[k]))
    out["fixed_effects_logit"] = dict(beta_a=fe(0), beta_tau=fe(1))
    out["within_group_auc_tau_by_venue"] = {v: [within_auc(y, tau, g, np.flatnonzero(venue == v)), int((venue == v).sum()), int(y[venue == v].sum())] for v in np.unique(venue)}
    return out


if __name__ == "__main__":
    res = dict(citation=citation(), verdict_to_bestpaper=award("verdict_to_bestpaper"), revealed_to_bestpaper=award("revealed_to_bestpaper"))
    for nm in ("verdict_to_oral", "revealed_to_oral"):
        d = load(nm)
        if d:
            rows, y, a, zd, tau = d; g = np.array([str(r["group"]) for r in rows]); yr = np.array([str(r.get("year")) for r in rows])
            res[nm] = dict(n=int(len(y)), within_year_auc={k: boot_groups(g, lambda ix, s=s: within_auc(y, s, yr, ix)) for k, s in (("a", a), ("dense", zd), ("tau", tau))})
    json.dump(res, open(OUT, "w"), indent=1)
    f = lambda v: "   .   " if v is None or v[0] is None else ("%.3f" % v[0] if v[1] is None else "%.3f [%.3f,%.3f]" % tuple(v[:3]))
    c = res["citation"]
    if c:
        print("verdict_to_citation: accept decision of the 520 papers:", c["accept_decision"])
        for k, e in c["auc"].items():
            print(f"   {k:34s} n {e['tau'][3]:4d} (top quartile {e['tau'][4]:3d})  AUC a {f(e['a'])}  dense {f(e['dense'])}  tau {f(e['tau'])}")
        print("   within-year AUC:", {k: f(v) for k, v in c["within_year_auc"].items()})
        print("   AUC of tau by year (AUC, n):", {k: (round(v[0], 2), v[1]) for k, v in c["auc_tau_by_year"].items()})
        p = c["percentile"]; print(f"   citation percentile (n {p['n']}): Spearman a {f(p['spearman_a'])}  dense {f(p['spearman_dense'])}  tau {f(p['spearman_tau'])}  dense given a {f(p['partial_dense_given_a'])}")
    for nm in ("verdict_to_bestpaper", "revealed_to_bestpaper"):
        e = res[nm]
        if e:
            print(f"{nm}: {e['n']} papers, {e['positives']} awards, {e['groups']} venue-years")
            print("   AUC within venue-year:", {k: f(v) for k, v in e["within_group_auc"].items()})
            print("   dense minus a:", f(e["within_group_auc_dense_minus_a"]), "  both minus a:", f(e["within_group_auc_both_minus_a"]))
            print("   logistic with venue-year effects removed: beta a", f(e["fixed_effects_logit"]["beta_a"]), " beta tau", f(e["fixed_effects_logit"]["beta_tau"]))
            print("   tau by venue (AUC within venue-year, papers, awards):", {k: (round(v[0], 2), v[1], v[2]) for k, v in e["within_group_auc_tau_by_venue"].items()})
    for nm in ("verdict_to_oral", "revealed_to_oral"):
        if res.get(nm):
            print(f"{nm}: n {res[nm]['n']}  within-year AUC", {k: f(v) for k, v in res[nm]["within_year_auc"].items()})
