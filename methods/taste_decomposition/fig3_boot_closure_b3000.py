#!/usr/bin/env python3
"""Bootstrap draws of the Figure-3 shares for one closure cell (2026-09-11: Figure 3
shows one point per bootstrapped sample).

On the cell's E-frame (F2.load_E: dense-held-out rows, groups, dense T) and the adapter's
bank (V block = first block, full bank = V + A_base + mined A-routed rounds) we refit, under
the frozen protocol (GroupKFold-5 by group, 3-seed HistGBM, out-of-fold), three articulated
instruments: V alone, VA (full bank), VAT (full bank + T as one more feature). Then B grouped
bootstrap draws over groups give per-draw AUCs of V, VA, T, VAT, and the two shares
  articulable = (VA - .5) / (best - .5),  verifiable = (V - .5) / (best - .5),  best = max(T, VAT)
The draws are meant as CLOUDS around the master-table points (recentred by the figure
script); the point estimates here are refits on the E-frame and are reported alongside.
One cell per process (closure cells.py collision). Output: results/fig3_boot/<cell>.json"""
import importlib.util, json, sys, os
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent; OUT = HERE / "results/fig3_boot_B3000"; OUT.mkdir(exist_ok=True)
B = int(os.environ.get("FIG3_B", "3000")); SEEDS = (0, 1, 2)
spec = importlib.util.spec_from_file_location("r1", HERE / "fusion/rung1_selection_regret.py"); r1 = importlib.util.module_from_spec(spec); sys.modules["r1"] = r1; spec.loader.exec_module(r1); F2 = r1.F2


def oof(X, y, gkf):
    o = np.zeros(len(y))
    for tr, te in gkf:
        ps = [HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in SEEDS]
        o[te] = np.mean(ps, axis=0)
    return o


def v_block_size(cell, a):
    """Number of V columns at the front of the adapter's bank (V is always the first block)."""
    fixed = {"jokes_community": 27, "mathse_vote_score": 28, "mathse_accepted_verdict": 28, "press_verdict": 88,
             "aops_curation": 24, "code_v3": 36, "peer_verdict": 17}   # t0 meta n_features_raw / closure V banks
    if cell in fixed:
        return fixed[cell]
    F2C = F2.F2C; CL = HERE / "closure"
    if cell == "cw_community":
        z = np.load(CL / "cw_community/round7_state.npz", allow_pickle=True); return sum(1 for n in z["bank_names"] if str(n).startswith("v_"))
    if cell == "bbc_mostread":
        d_ = CL / "bbc_mostread"; R0 = F2C._mod(d_ / "round0_bbc.py", "fig3_bbc_r0", [d_]); SC = F2C._mod(F2C.TD / "scaleupC_layer1.py", "fig3_bbc_sc", [F2C.TD])
        _m, A, V, _g, _s, _i = SC.load_scaleupC_bank("bbc_mostread", out=R0.BANK_OUT); return int(np.asarray(V).shape[1])
    cfg = F2C.GENERIC[cell]; d_ = CL / cfg["dir"]
    if cfg.get("loader") == "lib":
        L = F2C._mod(d_ / "nc_closure_lib.py", "fig3_nc_lib", [d_]); return int(np.asarray(L.load_population()["V"]).shape[1])
    C = F2C._mod(d_ / "cells.py", f"fig3_{cell}_cells", [d_]); d = C.load(cfg["loader_arg"]) if cfg.get("loader_arg") else C.load(); return int(np.asarray(d["V"]).shape[1])


def main(cell):
    meta, ids, y, groups, dense, _ = F2.load_E(cell); a = F2.F2C.ADAPTERS[cell](); bank, _n, _j = F2.align(cell, a, ids, y, groups)
    y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups]); T = np.asarray(dense, float)
    names = list(a["bank_names"])   # V is the first block in every adapter (single-block banks: V columns come first, t0 meta n_features_raw)
    nV = v_block_size(cell, a)
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank)); V = Bf[:, :nV]
    gkf = list(GroupKFold(5).split(Bf, y, groups))
    pV, pVA, pVAT = oof(V, y, gkf), oof(Bf, y, gkf), oof(np.column_stack([Bf, T]), y, gkf)
    point = dict(V=roc_auc_score(y, pV), VA=roc_auc_score(y, pVA), T=roc_auc_score(y, T), VAT=roc_auc_score(y, pVAT))
    rng = np.random.default_rng(0); ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
    draws = []
    for _ in range(B):
        idx = np.concatenate([gidx[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        d = dict(V=roc_auc_score(yb, pV[idx]), VA=roc_auc_score(yb, pVA[idx]), T=roc_auc_score(yb, T[idx]), VAT=roc_auc_score(yb, pVAT[idx]))
        best = max(d["T"], d["VAT"]); a_best = max(d["VA"], best) if d["VA"] > best else d["VA"]
        d["artic_share"] = 100 * (d["VA"] - .5) / (max(best, d["VA"]) - .5); d["verif_share"] = 100 * (d["V"] - .5) / (max(best, d["VA"]) - .5)
        draws.append(d)
    out = dict(cell=cell, n=int(len(y)), n_groups=int(len(ug)), nV=nV, n_bank=int(Bf.shape[1]), B=len(draws), point=point,
               point_shares=dict(artic=100 * (point["VA"] - .5) / (max(point["T"], point["VAT"], point["VA"]) - .5), verif=100 * (point["V"] - .5) / (max(point["T"], point["VAT"], point["VA"]) - .5)),
               draws=draws)
    json.dump(out, open(OUT / f"{cell}.json", "w"))
    print(f"[{cell}] n={len(y)} groups={len(ug)} nV={nV} bank={Bf.shape[1]} | point V {point['V']:.3f} VA {point['VA']:.3f} T {point['T']:.3f} VAT {point['VAT']:.3f} | shares artic {out['point_shares']['artic']:.1f} verif {out['point_shares']['verif']:.1f} | draw sd artic {np.std([d['artic_share'] for d in draws]):.1f} verif {np.std([d['verif_share'] for d in draws]):.1f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1]); print("FIG3_BOOT_DONE")
