#!/usr/bin/env python3
"""Cross-outcome readout: does the tacit part of task X's models predict outcome Y of the same kind of item?

For each item set of xoutcome.PAIRS whose scores exist, the items are placed on X's preference plane, built as in
readout_ext.py on X's reference rows (the real rows of select/dense_scores_<X>__open.csv; X's held-out rows in
results/goodhart_v2/<X>.npz when X has no open tag):
  a    = normal score of the articulated score against the reference rows      (VP.ecdf_z)
  zd   = normal score of the dense score against the reference rows (1 - p for removal tasks, where label 1 = removed)
  tau  = zd - b * a, b fitted on the reference rows, centred and scaled by the reference residuals
Item scores: stored items take X's stored out-of-fold articulated score and held-out dense score; frame / fresh items take
select_scores_<X>__x_<name>.csv and dense_scores_<X>__x_<name>.csv (kind "x"). Frame items are used only when the select
report shows that they received their out-of-fold score (the select_ext fix); otherwise they are dropped and counted.
Y is read so that 1 = the preferred class (1 - y for removal outcomes, PAIRS y_flip).

Reported with 95% intervals from a bootstrap over the item set's groups (B draws):
  AUC of Y from a, from zd and from tau
  logistic regression of Y on standardised a and tau (coefficients per item-set s.d.), then with the pair's covariates added
  (standardised; missing values median-imputed with a missing indicator; constant columns dropped)
  difference in the rate of Y between the top and the bottom fifth of tau among the items in the middle fifth of a

  python3 xoutcome_readout.py [name ...] [--boot 1000]   -> ../../results/goodhart_v2/xoutcome.json
"""
from __future__ import annotations

import csv, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP  # noqa: E402
import xoutcome as XO  # noqa: E402
csv.field_size_limit(10 ** 9)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "xoutcome.json"
SEED = 20261115


def flip_x(x):
    import tasks2 as T2
    return bool(x in T2.REG and T2.get(x).get("flip"))


def _csv_scores(fa, fd, kinds):
    if not (fa.exists() and fd.exists()):
        return None
    D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd)) if r["kind"] in kinds}
    return {r["id"]: (float(r["bank_score"]), D[r["id"]]) for r in csv.DictReader(open(fa)) if r["kind"] in kinds and r["id"] in D}


def _npz(x):
    f = XO.GV2 / f"{x}.npz"
    if not f.exists():
        return {}
    z = np.load(f, allow_pickle=True); ids = [str(i) for i in z["ids"]]
    from collections import Counter
    c = Counter(ids)
    return {i: (float(va), float(t)) for i, va, t in zip(ids, z["VA"], z["T"]) if c[i] == 1}


def reference(x):
    """-> (A_ref, D_ref, description)"""
    o = _csv_scores(XO.HERE / f"select_scores_{x}__open.csv", XO.HERE / f"dense_scores_{x}__open.csv", ("real",))
    if o:
        v = np.array(list(o.values())); return v[:, 0], v[:, 1], f"open-tag reference rows of {x} (n={len(v)})"
    s = _npz(x); assert s, f"{x}: no reference rows (no open tag, no results/goodhart_v2/{x}.npz)"
    v = np.array(list(s.values())); return v[:, 0], v[:, 1], f"held-out rows of {x} in results/goodhart_v2/{x}.npz (n={len(v)})"


def stored_scores(x):
    s = _npz(x)
    s.update(_csv_scores(XO.HERE / f"select_scores_{x}__open.csv", XO.HERE / f"dense_scores_{x}__open.csv", ("real",)) or {})
    return s


def x_scores(x, name):
    """-> (id -> (A, D) for the x items, frame_ok or None when no report, description)"""
    t = f"x_{name}"
    s = _csv_scores(XO.HERE / f"select_scores_{x}__{t}.csv", XO.HERE / f"dense_scores_{x}__{t}.csv", ("x",))
    if s is None:
        return {}, None, "no x scores yet"
    rx, ro = XO.HERE / f"select_scores_{x}__{t}.report.json", XO.HERE / f"select_scores_{x}__open.report.json"
    ok = None
    if rx.exists() and ro.exists():
        n_frame = sum(1 for i, l in XO.labels(name).items() if l["cls"] == "frame" and i in s)
        ok = json.loads(rx.read_text())["n_real_matched"] >= json.loads(ro.read_text())["n_real_matched"] + n_frame
    return s, ok, f"x scores for {len(s)} items"


# ------------------------------------------------------------------ statistics
def auc(y, s):
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logit(X, y, iters=25):
    """maximum-likelihood logistic regression by Newton steps (intercept added); -> coefficients without the intercept"""
    Z = np.column_stack([np.ones(len(y)), X]); w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (y - p); H = (Z * (p * (1 - p))[:, None]).T @ Z + 1e-8 * np.eye(len(w))
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.full(Z.shape[1] - 1, np.nan)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w[1:]


def mid_contrast(a, tau, y):
    lo, hi = np.quantile(a, [.4, .6]); m = (a >= lo) & (a <= hi)
    if m.sum() < 10:
        return np.nan
    t = tau[m]; q1, q4 = np.quantile(t, [.2, .8]); yt, yb = y[m][t >= q4], y[m][t <= q1]
    return float(yt.mean() - yb.mean()) if len(yt) and len(yb) else np.nan


def covariate_matrix(rows, names):
    cols, kept = [], []
    for c in names:
        v = np.array([np.nan if r.get(c) is None else float(r[c]) for r in rows], float)
        miss = np.isnan(v)
        if miss.all():
            continue
        if miss.any():
            v = np.where(miss, np.nanmedian(v), v)
        if v.std() > 0:
            cols.append((v - v.mean()) / v.std()); kept.append(c)
        if miss.any() and 0 < miss.mean() < 1:
            cols.append((miss - miss.mean()) / miss.std()); kept.append(c + "_missing")
    return (np.column_stack(cols) if cols else np.zeros((len(rows), 0))), kept


def stats(ix, y, a, zd, tau, za, zt, C):
    yy = y[ix]
    out = [auc(yy, a[ix]), auc(yy, zd[ix]), auc(yy, tau[ix])]
    b1 = logit(np.column_stack([za[ix], zt[ix]]), yy); out += list(b1)
    if C.shape[1]:
        b2 = logit(np.column_stack([za[ix], zt[ix], C[ix]]), yy); out += [b2[0], b2[1]]
    else:
        out += [np.nan, np.nan]
    out.append(mid_contrast(a[ix], tau[ix], yy))
    return out


KEYS = ["auc_a", "auc_zd", "auc_tau", "beta_a", "beta_tau", "beta_a_cov", "beta_tau_cov", "mid_a_tau_top_minus_bottom"]


def run(name, B):
    P = XO.PAIRS[name]; x = P["x"]; L = XO.labels(name)
    Ar, Dr, refdesc = reference(x); fl = flip_x(x)
    S = stored_scores(x); Xs, frame_ok, xdesc = x_scores(x, name)
    rows, miss = [], {"stored_without_scores": 0, "x_not_scored_yet": 0, "frame_dropped_no_oof": 0}
    for i, l in L.items():
        if l["cls"] == "stored":
            sc = S.get(l["key"])
            if sc is None:
                miss["stored_without_scores"] += 1; continue
        else:
            sc = Xs.get(i)
            if sc is None:
                miss["x_not_scored_yet"] += 1; continue
            if l["cls"] == "frame" and not frame_ok:
                miss["frame_dropped_no_oof"] += 1; continue
        rows.append(dict(l, id=i, A=sc[0], D=sc[1]))
    res = dict(name=name, x=x, y=P["y"], y_flip=P["y_flip"], reference=refdesc, x_scores=xdesc, frame_oof_fix_seen=frame_ok,
               n_labels=len(L), missing=miss, partial=miss["x_not_scored_yet"] > 0)
    if len(rows) < 30 or len({r["y"] for r in rows}) < 2:
        res["status"] = "too few scored items"; return res
    if fl:
        Dr = 1 - Dr
    A = np.array([r["A"] for r in rows]); D = np.array([r["D"] for r in rows]); D = 1 - D if fl else D
    y = np.array([r["y"] for r in rows], int); y = 1 - y if P["y_flip"] else y
    ar, zr = VP.ecdf_z(Ar, Ar), VP.ecdf_z(Dr, Dr); b = float(np.cov(ar, zr)[0, 1] / ar.var()); rr = zr - b * ar
    a, zd = VP.ecdf_z(Ar, A), VP.ecdf_z(Dr, D); tau = (zd - b * a - rr.mean()) / rr.std()
    za, zt = (a - a.mean()) / a.std(), (tau - tau.mean()) / tau.std()
    C, cov_names = covariate_matrix(rows, P["covariates"])
    g = np.array([str(r["group"]) for r in rows]); ug = np.unique(g); gix = {u: np.flatnonzero(g == u) for u in ug}
    pt = stats(np.arange(len(y)), y, a, zd, tau, za, zt, C)
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        ix = np.concatenate([gix[u] for u in rng.choice(ug, len(ug))])
        if 0 < y[ix].sum() < len(ix):
            bs.append(stats(ix, y, a, zd, tau, za, zt, C))
    bs = np.array(bs, float)
    from collections import Counter
    res.update(status="ok", n=len(y), positives=int(y.sum()), n_groups=len(ug), by_class=dict(Counter(r["cls"] for r in rows)),
               b_reference=b, corr_a_dense_reference=float(np.corrcoef(ar, zr)[0, 1]), corr_a_tau_items=float(np.corrcoef(a, tau)[0, 1]),
               mean_items=dict(a=float(a.mean()), zd=float(zd.mean()), tau=float(tau.mean())), covariates_used=cov_names, boot=len(bs))
    for k, v, col in zip(KEYS, pt, bs.T):
        ok = col[~np.isnan(col)]
        res[k] = dict(est=None if np.isnan(v) else float(v), ci=[float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if len(ok) > 20 else None)
    # the same AUCs by class (stored vs scored now), point estimates only
    res["auc_tau_by_class"] = {c: auc(y[[r["cls"] == c for r in rows]], tau[[r["cls"] == c for r in rows]]) for c in sorted(res["by_class"])}
    return res


def fmt(e, d=2):
    if not e or e.get("est") is None:
        return "    --          "
    c = e.get("ci")
    return f"{e['est']:+.{d}f} [{c[0]:+.{d}f},{c[1]:+.{d}f}]" if c else f"{e['est']:+.{d}f}"


def fa(e):
    if not e or e.get("est") is None:
        return "   --            "
    c = e.get("ci")
    return f"{e['est']:.3f} [{c[0]:.2f},{c[1]:.2f}]" if c else f"{e['est']:.3f}"


def main():
    args = sys.argv[1:]; B = 1000
    if "--boot" in args:
        B = int(args[args.index("--boot") + 1]); args = [a for a in args if a not in ("--boot", str(B))]
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    names = args or [n for n in XO.PAIRS if (XO.OUT / f"{n}.jsonl.gz").exists()]
    for n in names:
        out[n] = run(n, B)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{'item set':22s} {'X':16s} {'n':>5s} {'pos':>5s} {'grp':>5s}  {'AUC a':18s} {'AUC zd':18s} {'AUC tau':18s} "
          f"{'beta a':17s} {'beta tau':17s} {'beta tau | cov':17s} {'mid-a: tau top-bottom':22s}")
    for n in names:
        r = out[n]
        if r.get("status") != "ok":
            print(f"{n:22s} {r['x']:16s} {r.get('status')} {r.get('missing')}"); continue
        flag = " (partial: " + str(r["missing"]["x_not_scored_yet"]) + " not scored yet)" if r["partial"] else ""
        print(f"{n:22s} {r['x']:16s} {r['n']:5d} {r['positives']:5d} {r['n_groups']:5d}  {fa(r['auc_a'])} {fa(r['auc_zd'])} {fa(r['auc_tau'])} "
              f"{fmt(r['beta_a'])} {fmt(r['beta_tau'])} {fmt(r['beta_tau_cov'])} {fmt(r['mid_a_tau_top_minus_bottom'])}{flag}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
