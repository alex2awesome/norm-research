#!/usr/bin/env python3
"""Item-level articulability gap: BANK-level validation of the annotator's statements (2026-09-24).

Single stated criteria are weak by design (the paper's own articulated model is a bank, not a
criterion), so the per-statement held-out AUC of item_gap_validate.py understates what the
statements carry jointly. Here the judge's score matrix over all statements of a split (real:
high-tacit vs articulable; placebo: random A vs B) is fed to the paper's kind of aggregator --
logistic regression and a gradient-boosted head, five-fold stratified cross-validation, NaN
handled by median imputation plus an NA indicator -- and the out-of-fold AUC for group
membership is compared between the real and the placebo split. Every statement was derived from
some batch of these same items, so the OOF AUC is optimistic for both splits equally; the
placebo is the control for that.

Usage: python item_gap_validate_bank.py --cell cw_community [--cell ...] --backend codex
Output: outputs/item_gaps/<cell>/annot/validate_bank_<backend>.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(os.environ.get("NR_REPO", Path(__file__).resolve().parents[3]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")  # ITEM_GAPS_OUT=item_gaps_v2 for the 200-item design


def oof_auc(X, y, seed=0):
    med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0.5, med)
    Xi = np.where(np.isnan(X), med, X); Xn = np.isnan(X).astype(float)
    Z = np.hstack([Xi, Xn])
    res = {}
    for name, mk in (("logistic", lambda: LogisticRegression(C=0.5, max_iter=2000)),
                     ("histgb", lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=seed))):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Z, y):
            m = mk().fit(Z[tr], y[tr]); p[te] = m.predict_proba(Z[te])[:, 1]
        res[name] = float(roc_auc_score(y, p))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--backend", default="codex")
    a = ap.parse_args()
    for cell in a.cell:
        ad = OUT / cell / "annot"; out = {"cell": cell, "backend": a.backend, "splits": {}}
        for split in ("real", "placebo"):
            f = ad / f"validate_{a.backend}_{split}_scores.npz"
            if not f.exists():
                out["splits"][split] = {"note": "no scores"}; continue
            z = np.load(f, allow_pickle=True); X = z["X"].astype(float); y = z["inA"].astype(int)
            r = {"n_items": int(len(y)), "n_statements": int(X.shape[1]), "na_rate": float(np.isnan(X).mean())}
            aucs = [oof_auc(X, y, seed=s) for s in (0, 1, 2)]
            for k in ("logistic", "histgb"):
                v = [d[k] for d in aucs]; r[f"oof_auc_{k}"] = {"mean": float(np.mean(v)), "seeds": [round(x, 4) for x in v]}
            out["splits"][split] = r
        rr, pp = out["splits"].get("real", {}), out["splits"].get("placebo", {})
        if "oof_auc_histgb" in rr and "oof_auc_histgb" in pp:
            out["bank_auc_real_minus_placebo"] = {k: round(rr[f"oof_auc_{k}"]["mean"] - pp[f"oof_auc_{k}"]["mean"], 4) for k in ("logistic", "histgb")}
        (ad / f"validate_bank_{a.backend}.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))


if __name__ == "__main__":
    main()
