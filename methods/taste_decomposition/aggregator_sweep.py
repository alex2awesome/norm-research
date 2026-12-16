#!/usr/bin/env python3
"""Aggregation-headroom sweep (reviewer point: two MLP configurations failing does not
rule out aggregation limitations). On the two bounty cells (local V+A matrices,
record judge), fit a BROAD family of aggregators on identical grouped 5-fold
OOF splits and report held-out AUC per head. If no head beats the frozen GBM
recipe by more than seed noise, the 'underexpressive aggregator' alternative
is bounded across: linear, L1-linear, degree-2 interactions (top-20 criteria),
GBM at three depths, random forest, extra-trees, tuned MLPs (3 configs),
RBF-SVM (subsampled), and a stacked ensemble of all heads.
Output: results/aggregator_sweep.json"""
import json, os, sys
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              ExtraTreesClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scaleupC_layer1 as SC  # noqa: E402
import so_votes_layer1 as SV  # noqa: E402
REPO = HERE.parents[1]

def heads():
    return {
      "logistic_l2": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
      "logistic_l1": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=.5, penalty="l1", solver="liblinear")),
      "gbm_frozen_d31": HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=.06, max_iter=400, random_state=0),
      "gbm_deep_d63": HistGradientBoostingClassifier(max_leaf_nodes=63, learning_rate=.04, max_iter=800, random_state=0),
      "gbm_shallow_d7": HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=.08, max_iter=600, random_state=0),
      "random_forest": RandomForestClassifier(n_estimators=600, min_samples_leaf=5, n_jobs=-1, random_state=0),
      "extra_trees": ExtraTreesClassifier(n_estimators=600, min_samples_leaf=5, n_jobs=-1, random_state=0),
      "mlp_64": make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-3, early_stopping=True, max_iter=500, random_state=0)),
      "mlp_256_64": make_pipeline(StandardScaler(), MLPClassifier((256, 64), alpha=1e-3, early_stopping=True, max_iter=500, random_state=0)),
      "mlp_512_128_32": make_pipeline(StandardScaler(), MLPClassifier((512, 128, 32), alpha=1e-2, early_stopping=True, max_iter=500, random_state=0)),
    }

def oof(model, X, y, groups, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        imp = SimpleImputer(strategy="mean").fit(X[tr])
        m = model.fit(imp.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(imp.transform(X[te]))[:, 1]
    return p

def main():
    out = {}
    for cell in ("mathse_bounty", "so_bounty"):
        meta, A, V, groups, shard, ids = SC.load_scaleupC_bank(cell, out=REPO / f"outputs/va_gemma_banks_{cell}")
        y = np.array(meta["ys"]["bounty"], dtype=float).astype(int)
        shares = np.array([SV.modal_share(A[:, c]) for c in range(A.shape[1])])
        A = A[:, shares <= SV.COLLAPSE_MODAL_MAX]
        X = np.column_stack([V, A]).astype(float)
        folds = list(GroupKFold(n_splits=5).split(X, y, groups))
        res, preds = {}, {}
        for name, mdl in heads().items():
            p = oof(mdl, X, y, groups, folds); preds[name] = p
            res[name] = float(roc_auc_score(y, p)); print(f"[{cell}] {name:16s} {res[name]:.4f}", flush=True)
        # degree-2 interactions on top-20 (by univariate AUC) criteria + logistic
        uni = np.array([abs(roc_auc_score(y, np.nan_to_num(X[:, j], nan=np.nanmean(X[:, j]))) - .5) for j in range(X.shape[1])])
        top = np.argsort(-uni)[:20]
        Xi = np.nan_to_num(X[:, top], nan=0.0)
        poly = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                             LogisticRegression(max_iter=4000, C=.3))
        p = oof(poly, Xi, y, groups, folds); preds["poly2_top20"] = p
        res["poly2_top20"] = float(roc_auc_score(y, p)); print(f"[{cell}] poly2_top20      {res['poly2_top20']:.4f}", flush=True)
        # RBF-SVM on a 6k subsample of train per fold (cost control)
        rng = np.random.default_rng(0); p = np.zeros(len(y))
        for tr, te in folds:
            sub = rng.choice(tr, size=min(6000, len(tr)), replace=False)
            imp = SimpleImputer(strategy="mean").fit(X[sub]); sc = StandardScaler().fit(imp.transform(X[sub]))
            svm = SVC(C=1.0, gamma="scale", probability=True, random_state=0).fit(sc.transform(imp.transform(X[sub])), y[sub])
            p[te] = svm.predict_proba(sc.transform(imp.transform(X[te])))[:, 1]
        preds["svm_rbf_6k"] = p; res["svm_rbf_6k"] = float(roc_auc_score(y, p)); print(f"[{cell}] svm_rbf_6k       {res['svm_rbf_6k']:.4f}", flush=True)
        # stacked ensemble of all heads (grouped-OOF logistic on OOF preds)
        P = np.column_stack(list(preds.values()))
        ps = oof(LogisticRegression(max_iter=2000), P, y, groups, folds)
        res["stack_all_heads"] = float(roc_auc_score(y, ps)); print(f"[{cell}] stack_all_heads  {res['stack_all_heads']:.4f}", flush=True)
        best = max(res, key=res.get)
        res["_summary"] = {"frozen_gbm": res["gbm_frozen_d31"], "best_head": best,
                           "best_auc": res[best], "gain_over_frozen": res[best] - res["gbm_frozen_d31"],
                           "n": int(len(y)), "n_features": int(X.shape[1])}
        out[cell] = res
        print(f"[{cell}] BEST {best} {res[best]:.4f} (+{res[best]-res['gbm_frozen_d31']:+.4f} over frozen GBM)", flush=True)
    json.dump(out, open(HERE / "results" / "aggregator_sweep.json", "w"), indent=1)
    print("AGGREGATOR_SWEEP_DONE")

if __name__ == "__main__":
    main()
