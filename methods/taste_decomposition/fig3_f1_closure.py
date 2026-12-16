#!/usr/bin/env python3
"""F1 version of the Figure-3 inputs (2026-09-11): per closure cell, the same E-frame refits as
fig3_bits_closure.py (V, VA, T, VAT out-of-fold), read as
  F1 at the prevalence-matched threshold (predict exactly as many positives as there are; precision =
  recall = F1 there, a single ranking operating point), and max-F1 over thresholds (optimistic).
Baselines that F1 cannot avoid: all-positive F1 = 2p/(1+p) for positive rate p; random F1 = p.
Also saves the OOF vectors. Output: results/fig3_f1/<cell>.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent; OUT = HERE / "results/fig3_f1"; OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("r1", HERE / "fusion/rung1_selection_regret.py"); r1 = importlib.util.module_from_spec(spec); sys.modules["r1"] = r1; spec.loader.exec_module(r1); F2 = r1.F2
spec3 = importlib.util.spec_from_file_location("f3b", HERE / "fig3_boot_closure.py"); F3B = importlib.util.module_from_spec(spec3); sys.modules["f3b"] = F3B; spec3.loader.exec_module(F3B)
SEEDS = (0, 1, 2)


def oof(X, y, gkf):
    o = np.zeros(len(y))
    for tr, te in gkf:
        o[te] = np.mean([HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in SEEDS], axis=0)
    return o


def f1_prev(y, s):
    k = int(y.sum()); thr = np.sort(s)[::-1][k - 1]; return float(f1_score(y, (s >= thr).astype(int)))


def f1_max(y, s):
    p, r, _ = precision_recall_curve(y, s); f = 2 * p * r / np.maximum(p + r, 1e-12); return float(np.nanmax(f))


def main(cell):
    meta, ids, y, groups, dense, _ = F2.load_E(cell); a = F2.F2C.ADAPTERS[cell](); bank, _n, _j = F2.align(cell, a, ids, y, groups)
    y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups]); T = np.asarray(dense, float)
    nV = F3B.v_block_size(cell, a); Bf = np.nan_to_num(bank, nan=np.nanmedian(bank)); V = Bf[:, :nV]
    gkf = list(GroupKFold(5).split(Bf, y, groups))
    preds = dict(V=oof(V, y, gkf), VA=oof(Bf, y, gkf), T=T, VAT=oof(np.column_stack([Bf, T]), y, gkf))
    p = float(y.mean()); out = dict(cell=cell, n=int(len(y)), pos_rate=p, f1_all_positive=2 * p / (1 + p), f1_random=p)
    for k, s in preds.items():
        out[f"{k}_auc"] = float(roc_auc_score(y, s)); out[f"{k}_f1_prev"] = f1_prev(y, s); out[f"{k}_f1_max"] = f1_max(y, s)
    out["best_arm"] = "T" if out["T_auc"] >= out["VAT_auc"] else "VAT"
    np.savez_compressed(OUT / f"{cell}_oof.npz", y=y, groups=groups, **preds)
    json.dump(out, open(OUT / f"{cell}.json", "w"), indent=1)
    print(f"[{cell}] p={p:.2f} all-pos F1 {out['f1_all_positive']:.3f} | F1@prev V {out['V_f1_prev']:.3f} VA {out['VA_f1_prev']:.3f} T {out['T_f1_prev']:.3f} VAT {out['VAT_f1_prev']:.3f} | AUC V {out['V_auc']:.3f} VA {out['VA_auc']:.3f} T {out['T_auc']:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1]); print("FIG3_F1_DONE", flush=True)
