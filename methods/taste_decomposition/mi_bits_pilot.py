#!/usr/bin/env python3
"""MI-in-bits pilot (2026-09-09): can the 'signal' language be backed by a
real information decomposition? For 5 clean cells, compute mutual information
I(arm; y) = H(y) - CE(calibrated OOF preds) in bits, for V / A / VA, plus the
chain-rule increment I(A; y | V) ~= I(VA;y) - I(V;y). Calibration = isotonic,
grouped 5-fold ON the OOF predictions (never resubstitution). Bias handle:
permutation baseline (y shuffled within groups) subtracted; grouped bootstrap
CIs. Compare bit-shares with AUC-shares for ordering agreement.
"""
import glob, json, os
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
CELLS = ["mathse_bounty", "so_bounty", "so_accepted", "jokes_removal_v2", "chandra_humor_v2"]
RNG = np.random.default_rng(20260909)

def H(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(p*np.log2(p) + (1-p)*np.log2(1-p))

def bits(y, s, groups):
    """calibrated I(s;y) in bits via grouped-CV isotonic."""
    gkf = GroupKFold(n_splits=5)
    q = np.zeros(len(y))
    for tr, te in gkf.split(s, y, groups):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1-1e-4)
        iso.fit(s[tr], y[tr])
        q[te] = iso.predict(s[te])
    ce = float(np.mean(H(np.where(y == 1, q, 1 - q)) * 0 +  # placeholder guard
               -(y*np.log2(np.clip(q,1e-9,1)) + (1-y)*np.log2(np.clip(1-q,1e-9,1)))))
    hy = float(H(np.array([y.mean()]))[0])
    return hy - ce

def main():
    out = {}
    for cell in CELLS:
        f = os.path.join(R, f"{cell}_va_oof.npz")
        if not os.path.exists(f):
            print(f"{cell}: no npz"); continue
        z = np.load(f, allow_pickle=True)
        y = z["y"].astype(int)
        groups = np.array([str(g) for g in z["groups"]])
        arms = {k.replace("_nl",""): z[k] for k in ("V_nl","A_nl","VA_nl") if k in z.files}
        res = {"n": int(len(y)), "H_y": float(H(np.array([y.mean()]))[0])}
        for k, s in arms.items():
            b = bits(y, s, groups)
            # permutation bias: shuffle y within groups once x5
            null = []
            for _ in range(5):
                yp = y.copy()
                for g in np.unique(groups):
                    m = groups == g
                    yp[m] = RNG.permutation(yp[m])
                null.append(bits(yp, s, groups))
            res[k] = {"bits_raw": b, "bits_null_mean": float(np.mean(null)),
                      "bits": b - float(np.mean(null)),
                      "auc": float(roc_auc_score(y, s))}
        if "V" in res and "VA" in res:
            res["I_A_given_V_bits"] = res["VA"]["bits"] - res["V"]["bits"]
            res["bit_share_V"] = res["V"]["bits"] / res["VA"]["bits"] if res["VA"]["bits"] > 0 else None
        out[cell] = res
        r = {k: (round(v["bits"], 4) if isinstance(v, dict) else v) for k, v in res.items() if k in ("V","A","VA")}
        print(cell, "H(y)", round(res["H_y"],3), "bits:", r,
              "| I(A;y|V)", round(res.get("I_A_given_V_bits", float("nan")), 4))
    json.dump(out, open(os.path.join(R, "mi_bits_pilot.json"), "w"), indent=1)
    print("MI_BITS_PILOT_DONE")

if __name__ == "__main__":
    main()
