#!/usr/bin/env python3
"""Out-of-fold criteria-model score for EVERY held-out human row of a second-wave task (2026-11-20, CPU, laptop).

select_ext.py fits the criteria model by grouped 5-fold cross-fitting on the held-out rows (three seeds) but writes the out-of-fold score
only for the 400 reference rows. The recognition readout needs it for all held-out rows, so this script runs the same fit on the same
frame and writes every row. Check: on the reference rows the scores must equal bank_score of select_scores_<task>__open.csv.

  python3 criteria_oof_heldout_20261120.py so_accepted mathse_bounty reedsy_contest
  -> ../../results/goodhart_v2/criteria_oof_heldout_<task>.csv  (id, group, y, criteria_oof)
"""
import csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import select_ext as SE  # noqa: E402
import tasks2 as T2  # noqa: E402
RES = HERE.parents[1] / "results" / "goodhart_v2"
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

for task in sys.argv[1:]:
    T = T2.get(task); fr = T["frame"](); SE._mod(SE.TD / "fusion/rung1_selection_regret.py", "ext_r1")
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    ids = [str(i) for i in fr["ids"]]; groups = np.asarray(fr["groups"]).astype(str); bank = np.asarray(fr["bank"], float)
    y = (1 - np.asarray(fr["y"]).astype(int)) if T.get("flip") else np.asarray(fr["y"]).astype(int)
    Xr = capagg.clean_cols(bank)[0] if fr["family"] == "clean_once" else bank
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((3, len(y)))
    for s in (0, 1, 2):
        for k, (tr, te) in enumerate(folds):
            if fr["family"] == "impute_perfold":
                imp = SimpleImputer(strategy="median", add_indicator=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te])
            else:
                Xtr, Xte = Xr[tr], Xr[te]
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    m = L1._fit_gbm(params, s); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
                sc.append(float(np.mean(au)))
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xtr, y[tr]); oof[s, te] = m.predict_proba(Xte)[:, 1]
        print(f"[{task}] seed {s}: OOF AUC {roc_auc_score(y, oof[s]):.4f}", flush=True)
    va = oof.mean(0); out = RES / f"criteria_oof_heldout_{task}.csv"
    with open(out, "w") as f:
        w = csv.writer(f); w.writerow(["id", "group", "y", "criteria_oof"]); w.writerows([[i, g, int(t), float(v)] for i, g, t, v in zip(ids, groups, y, va)])
    ref = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(HERE / f"select_scores_{task}__open.csv")) if r["pool_id"] == "__ref__"}
    pos = {i: k for k, i in enumerate(ids)}; both = [i for i in ref if i in pos]
    d = np.abs(np.array([ref[i] - va[pos[i]] for i in both])) if both else np.array([np.nan])
    print(f"[{task}] {len(ids)} rows, AUC {roc_auc_score(y, va):.4f}; check against the {len(both)} reference rows of select_scores: largest difference {d.max():.2e} -> {out}", flush=True)
