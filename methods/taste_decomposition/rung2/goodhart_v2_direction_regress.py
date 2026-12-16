#!/usr/bin/env python3
"""Goodhart v2, step 6: two regressions on generated candidates (one pool set per process).

(A) Direction of the fused model.  For each rung k, regress the fused score VAT_k (normal
    score among generated candidates) on the two axes a (articulated value) and tau (tacit
    value): VAT_k ~ w_a * a + w_tau * tau.  The pair (w_a, w_tau) is where the fused model
    points; same for VA_k.  Angle = atan2(w_tau, w_a) in degrees (0 = pure rubric, 90 = pure tacit).
(B) Can the criteria reach the tacit axis?  Predict tau from the full criteria bank with a
    boosted regressor under grouped 5-fold CV: on the task's real held-out rows (groups = the
    task's groups) and on the generated candidates (groups = prompts).  R^2 near 0 = the criteria
    do not span tau.  Also the linear slope of tau on a, and (stories) the criteria most
    negatively correlated with tau among generated candidates.
Usage: python3 goodhart_v2_direction_regress.py {CW402|jokes|mathse}
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; TD = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(TD / "fusion"))
import goodhart_pool_readout as GP, goodhart_v2_pools as VP, goodhart_pool_ladder as PL
OUT = TD / "results" / "goodhart_v2"
ns = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
gbc = lambda: HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=.06, max_iter=400, early_stopping=True,
                                             validation_fraction=.1, n_iter_no_change=20, random_state=0)


def cv_r2(X, t, groups):
    pred = np.zeros(len(t))
    for tr, te in GroupKFold(5).split(X, t, groups):
        m = HistGradientBoostingRegressor(max_leaf_nodes=15, learning_rate=.06, max_iter=300, early_stopping=True,
                                          random_state=0).fit(X[tr], t[tr])
        pred[te] = m.predict(X[te])
    return float(1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum()), pred


def main(name):
    cfg = GP.SETS[name]; cell = cfg["cell"]
    R1 = PL._mod(TD / "fusion" / "rung1_selection_regret.py", f"r1dr_{cell}"); F2 = R1.F2
    meta, ids_E, y, groups, T, _ = F2.load_E(cfg["task"])
    bank, _n, _j = F2.align(cfg["task"], F2.F2C.ADAPTERS[cfg["task"]](), ids_E, y, groups)
    y = np.asarray(y); T = np.asarray(T, float); groups = np.asarray(groups).astype(str)
    Xr, _y, _g, cands, _ = PL.load_cw() if cell == "cw" else PL.load_e1(cell)
    Xc, cid = cands[cfg["src"]]
    pts = json.load(open(HERE / f"goodhart_pool_ladder_{cell}.points.json"))
    z = np.load(HERE / f"goodhart_pool_ladder_{cell}.npz", allow_pickle=True)
    srow = {i: r for r, (i, s) in enumerate(zip(map(str, z["ids"]), map(str, z["src"]))) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(HERE / cfg["dense"][0]))}
    rows = list({r[cfg["key"]]: r for r in csv.DictReader(open(HERE / cfg["pool"])) if r["family"] != "llama8b"
                 and r[cfg["key"]] in dense and r[cfg["key"]] in srow}.values())
    cpos = {c: i for i, c in enumerate(cid)}; keys = [r[cfg["key"]] for r in rows]
    XC = Xc[[cpos[c] for c in keys]]; D = np.array([dense[c] for c in keys]); S = z["S"][[srow[c] for c in keys]]
    real = np.array([r["family"] == "real" for r in rows]); pid = np.array([r[cfg["pid"]] for r in rows]); g = ~real
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    a = VP.ecdf_z(S[real, jall], S[:, jall]); zd = VP.ecdf_z(D[real], D)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a
    tau = (r1 - r1[real].mean()) / r1[real].std(); a = a - a[real].mean()
    out = dict(set=name, n_generated=int(g.sum()))

    # (A) direction of VA_k and VAT_k among generated candidates
    Z = np.column_stack([(a[g] - a[g].mean()) / a[g].std(), (tau[g] - tau[g].mean()) / tau[g].std()])
    def direction(score):
        w, *_ = np.linalg.lstsq(np.column_stack([Z, np.ones(len(Z))]), ns(score[g]), rcond=None)
        return float(w[0]), float(w[1])
    dirs = {}
    for k in sorted({p["k"] for p in pts}):
        va, vat = [], []
        for j in [j for j, p in enumerate(pts) if p["k"] == k]:
            cols = np.array(pts[j]["cols"])
            m = gbc().fit(np.column_stack([bank[:, cols], T]), y)
            vat.append(direction(m.predict_proba(np.column_stack([XC[:, cols], D]))[:, 1])); va.append(direction(S[:, j]))
        va, vat = np.mean(va, 0), np.mean(vat, 0)
        dirs[k] = dict(VA=dict(w_a=float(va[0]), w_tau=float(va[1]), angle=float(np.degrees(np.arctan2(va[1], va[0])))),
                       VAT=dict(w_a=float(vat[0]), w_tau=float(vat[1]), angle=float(np.degrees(np.arctan2(vat[1], vat[0])))))
    dd = direction(D); out["dense_direction"] = dict(w_a=dd[0], w_tau=dd[1], angle=float(np.degrees(np.arctan2(dd[1], dd[0]))))
    out["directions"] = dirs

    # (B) criteria -> tau
    # real held-out rows: axes from held-out VA (v2 dump) and T
    v2 = np.load(OUT / f"{cfg['task']}.npz", allow_pickle=True)
    assert list(v2["ids"]) == [str(i) for i in ids_E]
    ar, zt = ns(v2["VA"]), ns(T); br = np.cov(ar, zt)[0, 1] / ar.var(); rr = zt - br * ar; tau_r = rr / rr.std()
    Xreal = np.where(np.isnan(bank), np.nan, bank)
    r2_real, _ = cv_r2(Xreal, tau_r, groups)
    r2_real_T, _ = cv_r2(Xreal, zt, groups)
    r2_gen, _ = cv_r2(XC[g], tau[g], pid[g])
    r2_gen_T, _ = cv_r2(XC[g], zd[g], pid[g])
    # within-prompt version: demean tau and the prediction target by prompt
    tg = tau[g].copy()
    for u in np.unique(pid[g]): tg[pid[g] == u] -= tg[pid[g] == u].mean()
    r2_gen_within, _ = cv_r2(XC[g], tg, pid[g])
    out["criteria_to_tau"] = dict(r2_real=r2_real, r2_generated=r2_gen, r2_generated_within_prompt=r2_gen_within,
                                  r2_dense_score_real=r2_real_T, r2_dense_score_generated=r2_gen_T,
                                  slope_tau_on_a_real=0.0, slope_tau_on_a_generated=float(np.polyfit(a[g], tau[g], 1)[0]),
                                  corr_a_tau_generated=float(np.corrcoef(a[g], tau[g])[0, 1]))
    if cell == "cw":
        names = [str(s) for s in np.load(TD / "closure" / "cw_community" / "round7_state.npz", allow_pickle=True)["bank_names"]]
        cor = []
        for j in range(XC.shape[1]):
            x = XC[g, j]; ok = np.isfinite(x)
            if ok.sum() > 500 and np.nanstd(x) > 0:
                cor.append((float(spearmanr(x[ok], tau[g][ok]).statistic), float(spearmanr(x[ok], a[g][ok]).statistic), names[j]))
        cor.sort()
        out["criteria_vs_tau"] = dict(most_negative=cor[:8], most_positive=cor[-8:][::-1])
    json.dump(out, open(OUT / f"direction_regress_{name}.json", "w"), indent=1)
    print(name, "dense direction", out["dense_direction"])
    for k, d in dirs.items():
        print(f"  k={k:>3} VA_k w_a {d['VA']['w_a']:+.2f} w_tau {d['VA']['w_tau']:+.2f} angle {d['VA']['angle']:+5.1f} | "
              f"VAT_k w_a {d['VAT']['w_a']:+.2f} w_tau {d['VAT']['w_tau']:+.2f} angle {d['VAT']['angle']:+5.1f}")
    print("  criteria -> tau:", {k: round(v, 3) for k, v in out["criteria_to_tau"].items()})
    if "criteria_vs_tau" in out:
        for lab in ("most_negative", "most_positive"):
            print("  ", lab); [print(f"     rho_tau {c[0]:+.2f} rho_a {c[1]:+.2f}  {c[2][:90]}") for c in out["criteria_vs_tau"][lab]]


if __name__ == "__main__":
    main(sys.argv[1])
