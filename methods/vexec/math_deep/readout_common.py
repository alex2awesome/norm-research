#!/usr/bin/env python3
"""Shared no-tuning readout: 5-fold GroupKFold OOF AUC with
SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000),
plus per-column univariate AUC / coverage. Same recipe as
methods/vexec/aops/readout.py."""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SPLITS = 5


def oof_auc(X, y, groups, n_splits: int = N_SPLITS) -> Optional[float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[1] == 0:
        return None
    # drop all-NaN columns (imputer would fail)
    keep = ~np.all(np.isnan(X), axis=0)
    X = X[:, keep]
    if X.shape[1] == 0:
        return None
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            return None
        pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), LogisticRegression(max_iter=2000))
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def univariate(df: pd.DataFrame, cols: List[str], y: np.ndarray, min_n: int = 20) -> Dict[str, dict]:
    out = {}
    y = np.asarray(y).astype(int)
    for c in cols:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
        mask = ~np.isnan(v)
        n = int(mask.sum())
        rec = {"n_available": n, "coverage": n / len(df) if len(df) else None}
        if n < min_n or len(np.unique(v[mask])) < 2 or len(np.unique(y[mask])) < 2:
            rec.update({"auc": None, "note": "insufficient variation/coverage"})
        else:
            rec["auc"] = float(roc_auc_score(y[mask], v[mask]))
            rec["mean_pos"] = float(v[mask][y[mask] == 1].mean())
            rec["mean_neg"] = float(v[mask][y[mask] == 0].mean())
            rec["pos_rate_in_covered"] = float(y[mask].mean())
        out[c] = rec
    return out


def arm(df: pd.DataFrame, cols: List[str], y, groups) -> dict:
    cols = [c for c in cols if c in df.columns]
    X = df[cols].apply(pd.to_numeric, errors="coerce").values.astype(float) if cols else np.zeros((len(df), 0))
    return {"columns": cols, "n_columns": len(cols), "auc": oof_auc(X, y, groups) if cols else None}


def arm_matrix(M: np.ndarray, names: List[str], y, groups, extra: Optional[pd.DataFrame] = None, extra_cols: Optional[List[str]] = None) -> dict:
    X = np.asarray(M, dtype=float)
    cols = list(names)
    if extra is not None and extra_cols:
        ec = [c for c in extra_cols if c in extra.columns]
        X = np.hstack([X, extra[ec].apply(pd.to_numeric, errors="coerce").values.astype(float)])
        cols = cols + ec
    return {"n_columns": len(cols), "auc": oof_auc(X, y, groups), "columns_tail": cols[-12:]}


def dump(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else (int(o) if isinstance(o, np.integer) else str(o)))
