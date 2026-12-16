#!/usr/bin/env python3
"""Information-scale inputs for the Figure-3 variant (2026-09-11): per closure cell, the
debiased transfer bits I(S;y) of the information view (mi_bits_all.py: grouped-CV isotonic
calibration, expected log-loss reduction, within-group label-permutation null) for
  V (verifiable block), VA (full bank), T (dense full model, held-out frame), VAT (bank + T)
with the same E-frame refits as fig3_boot_closure.py. best = max(T, VAT) in bits.
One cell per process. Output: results/fig3_bits/<cell>.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent; OUT = HERE / "results/fig3_bits"; OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("r1", HERE / "fusion/rung1_selection_regret.py"); r1 = importlib.util.module_from_spec(spec); sys.modules["r1"] = r1; spec.loader.exec_module(r1); F2 = r1.F2
spec2 = importlib.util.spec_from_file_location("mib", HERE / "mi_bits_all.py"); MIB = importlib.util.module_from_spec(spec2); sys.modules["mib"] = MIB; spec2.loader.exec_module(MIB)
spec3 = importlib.util.spec_from_file_location("f3b", HERE / "fig3_boot_closure.py"); F3B = importlib.util.module_from_spec(spec3); sys.modules["f3b"] = F3B; spec3.loader.exec_module(F3B)
SEEDS = (0, 1, 2)


def oof(X, y, gkf):
    o = np.zeros(len(y))
    for tr, te in gkf:
        o[te] = np.mean([HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in SEEDS], axis=0)
    return o


def main(cell):
    meta, ids, y, groups, dense, _ = F2.load_E(cell); a = F2.F2C.ADAPTERS[cell](); bank, _n, _j = F2.align(cell, a, ids, y, groups)
    y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups]); T = np.asarray(dense, float)
    nV = F3B.v_block_size(cell, a); Bf = np.nan_to_num(bank, nan=np.nanmedian(bank)); V = Bf[:, :nV]
    gkf = list(GroupKFold(5).split(Bf, y, groups))
    preds = dict(V=oof(V, y, gkf), VA=oof(Bf, y, gkf), T=T, VAT=oof(np.column_stack([Bf, T]), y, gkf))
    out = dict(cell=cell, n=int(len(y)), n_groups=int(len(np.unique(groups))), H_y=float(MIB.H(np.array([y.mean()]))[0]))
    # null: permute labels WITHIN groups when groups are real clusters; when groups are (near-)singletons the
    # within-group permutation is the identity and the debiasing collapses to zero, so permute globally instead
    _, gsz = np.unique(groups, return_counts=True); gnull = groups if np.median(gsz) >= 2 else np.zeros(len(y), dtype=int)
    out["null_mode"] = "within-group" if np.median(gsz) >= 2 else "global (singleton groups)"
    rng = np.random.default_rng(0)
    for k, s in preds.items():
        raw = MIB.transfer_bits(y, s, groups); nulls = []
        for _ in range(5):
            yp = y.copy()
            for g in np.unique(gnull):
                m = gnull == g; yp[m] = rng.permutation(yp[m])
            nulls.append(MIB.transfer_bits(yp, s, groups))
        null = float(np.mean(nulls)); out[f"{k}_bits"] = float(raw - null); out[f"{k}_raw"] = float(raw); out[f"{k}_null"] = null; out[f"{k}_auc"] = float(roc_auc_score(y, s))
    out["best_bits"] = max(out["T_bits"], out["VAT_bits"]); out["best_arm"] = "T" if out["T_bits"] >= out["VAT_bits"] else "VAT"
    json.dump(out, open(OUT / f"{cell}.json", "w"), indent=1)
    print(f"[{cell}] n={len(y)} H(y)={out['H_y']:.3f} | bits V {out['V_bits']:.3f} VA {out['VA_bits']:.3f} T {out['T_bits']:.3f} VAT {out['VAT_bits']:.3f} (best {out['best_arm']}) | auc V {out['V_auc']:.3f} VA {out['VA_auc']:.3f} T {out['T_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1]); print("FIG3_BITS_DONE", flush=True)
