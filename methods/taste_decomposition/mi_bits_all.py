#!/usr/bin/env python3
"""MI-in-bits for every cell with OOF arrays. Method: grouped-CV isotonic
(calibration fit on train-groups, applied to held-out groups); if debiased
bits < 0 for any arm (calibration-transfer failure) AND median group size
>= 40, fall back to per-stratum conditional calibration I(s;y|G).
Outputs: per-cell bits (V/A/VA) + method + AUCs; ordering agreement summary;
cross-task Spearman of bit-shares vs AUC-shares."""
import glob, json, os
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RNG = np.random.default_rng(20260909)

def H(p):
    p = np.clip(p, 1e-9, 1-1e-9)
    return -(p*np.log2(p) + (1-p)*np.log2(1-p))

def ce(y, q):
    q = np.clip(q, 1e-9, 1-1e-9)
    return float(np.mean(-(y*np.log2(q) + (1-y)*np.log2(1-q))))

def transfer_bits(y, s, groups):
    ng = len(np.unique(groups))
    gkf = GroupKFold(n_splits=min(5, ng))
    q = np.zeros(len(y))
    for tr, te in gkf.split(s, y, groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1-1e-4)
        iso.fit(s[tr], y[tr]); q[te] = iso.predict(s[te])
    return float(H(np.array([y.mean()]))[0]) - ce(y, q)

def cond_bits(y, s, groups):
    tot, wsum = 0.0, 0
    for g in np.unique(groups):
        m = groups == g
        yg, sg = y[m], s[m]
        if yg.min() == yg.max() or len(yg) < 40: continue
        q = np.zeros(len(yg))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
        for tr, te in skf.split(sg.reshape(-1,1), yg):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1-1e-4)
            iso.fit(sg[tr], yg[tr]); q[te] = iso.predict(sg[te])
        hy = float(H(np.array([yg.mean()]))[0])
        tot += (hy - ce(yg, q)) * len(yg); wsum += len(yg)
    return tot/wsum if wsum else float("nan")

def debiased(fn, y, s, groups, nperm=5):
    b = fn(y, s, groups)
    null = []
    for _ in range(nperm):
        yp = y.copy()
        for g in np.unique(groups):
            m = groups == g; yp[m] = RNG.permutation(yp[m])
        null.append(fn(yp, s, groups))
    return b - float(np.mean(null)), b, float(np.mean(null))

def main():
    table = {}
    for f in sorted(glob.glob(os.path.join(R, "*_va_oof.npz"))):
        cell = os.path.basename(f).replace("_va_oof.npz", "")
        z = np.load(f, allow_pickle=True)
        y = z["y"].astype(int)
        groups = np.array([str(g) for g in z["groups"]])
        arms = {k.replace("_nl",""): z[k] for k in ("V_nl","A_nl","VA_nl") if k in z.files}
        if not arms or y.min() == y.max(): continue
        med_g = int(np.median([np.sum(groups==g) for g in np.unique(groups)]))
        res = {"n": int(len(y)), "n_groups": int(len(np.unique(groups))),
               "med_group_size": med_g}
        method = "transfer"
        vals = {}
        for k, s in arms.items():
            db, raw, null = debiased(transfer_bits, y, s, groups)
            vals[k] = {"bits": db, "raw": raw, "null": null,
                       "auc": float(roc_auc_score(y, s))}
        if any(v["bits"] < 0 for v in vals.values()) and med_g >= 40:
            method = "conditional"
            for k, s in arms.items():
                db, raw, null = debiased(cond_bits, y, s, groups)
                vals[k].update({"bits": db, "raw": raw, "null": null})
        res["method"] = method
        res.update(vals)
        order_auc = sorted(arms, key=lambda k: vals[k]["auc"])
        order_bit = sorted(arms, key=lambda k: vals[k]["bits"])
        res["arm_order_match"] = order_auc == order_bit
        table[cell] = res
        print(f"{cell:42s} [{method:11s}] " +
              " ".join(f"{k}={vals[k]['bits']:+.3f}b" for k in ("V","A","VA") if k in vals) +
              f"  order_match={res['arm_order_match']}", flush=True)

    # cross-task share comparison (cells with V and VA, positive bits)
    xs, ys_ = [], []
    for c, r in table.items():
        if "V" in r and "VA" in r and r["VA"]["bits"] > 0 and r["V"]["bits"] >= 0:
            xs.append((r["V"]["auc"]-.5)/(r["VA"]["auc"]-.5))
            ys_.append(r["V"]["bits"]/r["VA"]["bits"])
    if len(xs) > 5:
        rho = spearmanr(xs, ys_)
        print(f"\ncross-task V-share ranking: AUC-share vs bit-share Spearman "
              f"rho={rho.statistic:+.3f} p={rho.pvalue:.4f} (n={len(xs)})")
    n_match = sum(1 for r in table.values() if r.get("arm_order_match"))
    print(f"arm-order agreement: {n_match}/{len(table)} cells")
    json.dump(table, open(os.path.join(R, "mi_bits_all.json"), "w"), indent=1)
    print("MI_BITS_ALL_DONE")

if __name__ == "__main__":
    main()
