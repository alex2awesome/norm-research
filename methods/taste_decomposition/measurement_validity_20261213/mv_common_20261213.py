#!/usr/bin/env python3
"""Shared helpers of the measurement-validity checks (2026-12-13). Nothing here writes a file.

  frame(task)        the task's held-out human frame as rung2/pools_ext/ladder_ext.load reads it: bank (V features and criteria,
                     the articulated model's columns), y, groups, family, T_E (full-model probability on the same rows, or None)
  fit_va_oof(...)    ladder_ext.fit_va without the candidate block: the articulated model's recipe of record (grouped five folds,
                     gradient-boosting grid picked on inner grouped folds) -> out-of-fold probability per seed (seeds x rows)
  nscore, spear, sb  normal scores by rank, Spearman correlation, Spearman-Brown
"""
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.stats import norm, rankdata

REPO = Path("/Users/spangher/Projects/stanford-research/norm-research")
TD = REPO / "methods" / "taste_decomposition"; PE = TD / "rung2" / "pools_ext"; OUT = Path(__file__).resolve().parent
for p in (PE, PE.parent, TD / "fusion"):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")


def frame(task):
    import ladder_ext as LE
    return LE.load(task)


def fit_va_oof(bank, y, groups, family, seeds=(0,)):
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    if family == "clean_once":
        Xr, keep = capagg.clean_cols(bank)
        if Xr.shape[1] == 0: return np.full((len(seeds), len(y)), .5)
    else:
        Xr = bank
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros((len(seeds), len(y)))
    for si, s in enumerate(seeds):
        for tr, te in folds:
            if family == "impute_perfold":
                imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te])
            else:
                Xtr, Xte = Xr[tr], Xr[te]
            gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
            for params in L1.GRID:
                au = []
                for itr, ite in inner:
                    if len(np.unique(y[tr][ite])) < 2 or len(np.unique(y[tr][itr])) < 2: continue
                    m = L1._fit_gbm(params, s); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
                sc.append(float(np.mean(au)) if au else 0.5)
            m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], s); m.fit(Xtr, y[tr]); oof[si, te] = m.predict_proba(Xte)[:, 1]
    return oof


def nscore(x):
    x = np.asarray(x, float); return norm.ppf((rankdata(x) - .5) / len(x))


def spear(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def sb(r, k):
    return float(k * r / (1 + (k - 1) * r))
