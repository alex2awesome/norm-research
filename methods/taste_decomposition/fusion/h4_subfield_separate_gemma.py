#!/usr/bin/env python3
"""H4 v4 — SEPARATE articulated models per subfield, then pooled (2026-09-11;
the separate-models variant of the subfield-mixture test).

Arms on the frozen E-frame, identical GroupKFold-5 folds by group, 3-seed
HistGBM, out-of-fold scores:
  a   pooled bank                      one model for the whole task (ledger replicate)
  b   bank + subfield one-hot          (v3 arm, kept for comparison)
  d1  separate per subfield, GBM       inside each outer fold, one GBM per subfield
                                       level fit ONLY on that level's training rows,
                                       predicting that level's test rows; levels with
                                       < MIN_TRAIN training rows or one class fall back
                                       to the pooled model's prediction for those rows
  d2  separate per subfield, L2-logit  same, with a ridge-logistic head (lower variance)
  d3  shrink: mean(a, d1)              per-subfield model shrunk toward the pooled one
Readouts: pooled AUC and within-subfield (size-weighted) AUC, for T and every arm;
gap = T - arm under each readout; grouped bootstrap (B draws over groups) of the
within-subfield delta (arm - a) for d1, d2, d3. Levels are collapsed to OTHER below
v2's MIN_ROWS exactly as in v2/v3. One cell per process (closure cells.py collision).
Output: results/h4v4_separate_<cell>.json

GEMMA COPY (2026-10-01). Identical to h4_subfield_separate.py except: loads
h4_subfield_v2_gemma.py (-> h4_subfield_press_peer_gemma.py, which defaults
PRESS_A_CACHE to results/press_verdict_A_gemma_base.npz, the 2026-09-29 Gemma
rescoring of the press base bank, honored by closure/press_verdict/cells.py);
writes <H4_OUT_DIR or results>/h4v4_separate_<cell><H4_OUT_SUFFIX or _gemma>.json
with bank provenance."""
import importlib.util, json, sys, os
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
V2 = importlib.util.spec_from_file_location("h4v2_gemma", HERE / "h4_subfield_v2_gemma.py"); M = importlib.util.module_from_spec(V2); sys.modules["h4v2_gemma"] = M; V2.loader.exec_module(M)
F2 = M.F2
MIN_TRAIN = int(os.environ.get("H4_MIN_TRAIN", "40")); B = int(os.environ.get("H4_BOOT", "300")); SEEDS = (0, 1, 2)

def gbm(seed): return HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=seed)
def logit(seed): return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000))

def strat_auc(y, p, sub, mask=None):
    num = den = 0.0
    idx = np.arange(len(y)) if mask is None else np.where(mask)[0]
    for l in set(sub[idx]):
        m = idx[sub[idx] == l]
        if len(m) < 20 or y[m].min() == y[m].max(): continue
        num += len(m) * roc_auc_score(y[m], p[m]); den += len(m)
    return num / den if den else float("nan")

def oof_pooled(X, y, gkf, maker):
    o = np.zeros(len(y))
    for tr, te in gkf:
        ps = [maker(s).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for s in SEEDS]
        o[te] = np.mean(ps, axis=0)
    return o

def oof_separate(X, y, sub, gkf, maker, fallback):
    """one model per subfield level inside each outer fold; fallback rows take the pooled OOF score"""
    o = fallback.copy(); n_fit = n_fb_rows = 0; fitted_levels = set()
    for tr, te in gkf:
        for l in set(sub[te]):
            tr_l = tr[sub[tr] == l]; te_l = te[sub[te] == l]
            if len(tr_l) < MIN_TRAIN or y[tr_l].min() == y[tr_l].max():
                n_fb_rows += len(te_l); continue
            ps = [maker(s).fit(X[tr_l], y[tr_l]).predict_proba(X[te_l])[:, 1] for s in SEEDS]
            o[te_l] = np.mean(ps, axis=0); n_fit += 1; fitted_levels.add(l)
    return o, dict(n_level_fits=n_fit, n_levels_fitted=len(fitted_levels), fallback_row_share=float(n_fb_rows / len(y)))

def main(cell):
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell](); bank, _n, _j = F2.align(cell, a, ids_E, y, groups)
    prov = M.PP.press_bank_provenance() if cell == "press_verdict" else {}
    print(f"[{cell}] bank shape {bank.shape} | {prov}", flush=True)
    y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups]); T = np.asarray(dense, float)
    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    _t, sub, src = M.load_texts_and_subfield(cell, ids_E)
    S, levels, subc = M.onehot(sub)
    gkf = list(GroupKFold(5).split(Bf, y, groups))
    arms = {}
    arms["a_pooled"] = oof_pooled(Bf, y, gkf, gbm)
    arms["b_onehot"] = oof_pooled(np.column_stack([Bf, S]), y, gkf, gbm)
    arms["d1_separate_gbm"], info1 = oof_separate(Bf, y, subc, gkf, gbm, arms["a_pooled"])
    arms["d2_separate_logit"], info2 = oof_separate(Bf, y, subc, gkf, logit, arms["a_pooled"])
    arms["d3_shrink_mean"] = .5 * (arms["a_pooled"] + arms["d1_separate_gbm"])
    def readout(p): return dict(pooled=float(roc_auc_score(y, p)), within=strat_auc(y, p, subc))
    R = {k: readout(v) for k, v in arms.items()}; R["T"] = readout(T)
    gaps = {k: dict(pooled=R["T"]["pooled"] - R[k]["pooled"], within=R["T"]["within"] - R[k]["within"]) for k in arms}
    # grouped bootstrap of the within-subfield delta (arm - a) and of the within gap under each arm
    rng = np.random.default_rng(0); ug = np.unique(groups); gidx = {g: np.where(groups == g)[0] for g in ug}
    boot = {k: [] for k in ("b_onehot", "d1_separate_gbm", "d2_separate_logit", "d3_shrink_mean")}
    for _ in range(B):
        draw = rng.choice(ug, size=len(ug), replace=True); idx = np.concatenate([gidx[g] for g in draw])
        yb, sb = y[idx], subc[idx]; base = strat_auc(yb, arms["a_pooled"][idx], sb)
        for k in boot: boot[k].append(strat_auc(yb, arms[k][idx], sb) - base)
    ci = {k: dict(delta_within=R[k]["within"] - R["a_pooled"]["within"], ci95=[float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
                  p_two_sided=float(2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0)))) for k, v in boot.items()}
    rates = [float(y[subc == l].mean()) for l in levels]
    out = dict(cell=cell, design="H4 v4 separate-per-subfield (2026-09-11)", n=int(len(y)), n_groups=int(len(ug)), subfield_source=src, n_levels=len(levels),
               level_sizes={str(l): int((subc == l).sum()) for l in levels}, rate_range=[min(rates), max(rates)], min_train=MIN_TRAIN,
               separate_gbm=info1, separate_logit=info2, auc=R, gap=gaps, within_delta_vs_pooled=ci,
               bank_shape=list(bank.shape), provenance=prov)
    M.PP.OUT_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(M.PP.OUT_DIR / f"h4v4_separate_{cell}{M.PP.OUT_SUFFIX}.json", "w"), indent=1)
    print(f"[{cell}] levels {len(levels)} fits d1 {info1['n_levels_fitted']}/{len(levels)} fallback {info1['fallback_row_share']:.2f} | "
          + " | ".join(f"{k}: pooled {R[k]['pooled']:.3f} within {R[k]['within']:.3f}" for k in ("T", "a_pooled", "b_onehot", "d1_separate_gbm", "d2_separate_logit", "d3_shrink_mean"))
          + f" | within gap a {gaps['a_pooled']['within']:+.3f} d1 {gaps['d1_separate_gbm']['within']:+.3f} d2 {gaps['d2_separate_logit']['within']:+.3f} d3 {gaps['d3_shrink_mean']['within']:+.3f}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "press_verdict")
    print("H4V4_DONE", flush=True)
