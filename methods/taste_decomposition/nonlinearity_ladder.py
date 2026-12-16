#!/usr/bin/env python3
"""Nonlinearity ladder (2026-09-09: broaden the aggregation test without
exploding interaction terms). Decomposes where nonlinearity buys anything on
identical grouped 5-fold OOF splits:
  linear  ->  additive nonlinear (spline GAM: per-criterion splines, no
  interactions)  ->  pairwise interactions only (GBM depth-2 trees)  ->
  higher-order (GBM depth-4 / depth-6)  ->  non-parametric (kNN; random
  Fourier features + logistic).
The GAM-vs-GBM increment isolates interaction value with NO enumeration of
terms; the depth ladder bounds interaction ORDER. Cells: mathse_bounty,
so_bounty (record matrices), cw_community (45-criterion honest population).
Output: results/nonlinearity_ladder.json"""
import json, os, sys
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.pipeline import make_pipeline
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scaleupC_layer1 as SC  # noqa: E402
import so_votes_layer1 as SV  # noqa: E402
REPO = HERE.parents[1]

def heads():
    return {
      "1_linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
      "2_additive_spline_gam": make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3),
                                             StandardScaler(), LogisticRegression(max_iter=4000, C=.3)),
      "3_gbm_depth2_pairwise": HistGradientBoostingClassifier(max_depth=2, learning_rate=.06, max_iter=500, random_state=0),
      "4_gbm_depth4": HistGradientBoostingClassifier(max_depth=4, learning_rate=.06, max_iter=500, random_state=0),
      "5_gbm_depth6": HistGradientBoostingClassifier(max_depth=6, learning_rate=.05, max_iter=600, random_state=0),
      "6_gbm_frozen_leaves31": HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=.06, max_iter=400, random_state=0),
      "7_knn_k50": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=50, weights="distance")),
      "8_rff_rbf_logistic": make_pipeline(StandardScaler(), RBFSampler(gamma=.05, n_components=2000, random_state=0),
                                          LogisticRegression(max_iter=3000, C=.5)),
    }

def oof(model, X, y, groups, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        imp = SimpleImputer(strategy="mean").fit(X[tr])
        m = model.fit(imp.transform(X[tr]), y[tr])
        p[te] = m.predict_proba(imp.transform(X[te]))[:, 1]
    return p

def load_cw():
    z = np.load(HERE / "closure/cw_community/cw_ext_scores.npz", allow_pickle=True)
    X = np.column_stack([z["V"], z["X"]]).astype(float)
    y = z["y"].astype(int); groups = np.array([str(g) for g in z["groups"]])
    return X, y, groups

def main():
    out = {}
    cells = []
    for cell in ("mathse_bounty", "so_bounty"):
        meta, A, V, groups, shard, ids = SC.load_scaleupC_bank(cell, out=REPO / f"outputs/va_gemma_banks_{cell}")
        y = np.array(meta["ys"]["bounty"], dtype=float).astype(int)
        shares = np.array([SV.modal_share(A[:, c]) for c in range(A.shape[1])])
        A = A[:, shares <= SV.COLLAPSE_MODAL_MAX]
        cells.append((cell, np.column_stack([V, A]).astype(float), y, np.array([str(g) for g in groups])))
    try:
        cells.append(("cw_community_ext6600", *load_cw()))
    except Exception as e:
        print("cw skipped:", e)
    for cell, X, y, groups in cells:
        folds = list(GroupKFold(n_splits=5).split(X, y, groups))
        res = {}
        for name, mdl in heads().items():
            try:
                p = oof(mdl, X, y, groups, folds); res[name] = float(roc_auc_score(y, p))
            except Exception as e:
                res[name] = None; print(f"[{cell}] {name} FAILED {e}")
            print(f"[{cell}] {name:24s} {res[name]}", flush=True)
        lin, gam = res["1_linear"], res["2_additive_spline_gam"]
        pair, deep = res["3_gbm_depth2_pairwise"], max(v for k, v in res.items() if k.startswith(("4_", "5_", "6_")) and v)
        res["_decomposition"] = {"additive_nonlinearity_gain": (gam - lin) if gam else None,
                                 "pairwise_interaction_gain": (pair - gam) if pair and gam else None,
                                 "higher_order_gain": (deep - pair) if pair else None,
                                 "best_nonparametric": max(res["7_knn_k50"] or 0, res["8_rff_rbf_logistic"] or 0),
                                 "n": int(len(y)), "n_features": int(X.shape[1])}
        print(f"[{cell}] DECOMP {res['_decomposition']}", flush=True)
        out[cell] = res
    json.dump(out, open(HERE / "results" / "nonlinearity_ladder.json", "w"), indent=1)
    print("NONLINEARITY_LADDER_DONE")

if __name__ == "__main__":
    main()
