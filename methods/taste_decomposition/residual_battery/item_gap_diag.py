#!/usr/bin/env python3
"""Item-level gap: why did the tacitness predictors fail on stories and ICLR? (2026-09-24 evening)

For each task: how the annotator's statements behaved (in-batch vs held-out, NA rate), whether the
high-gap and articulable groups are separable from the text by ANY signal (TF-IDF word / char
logistic regression, 5-fold CV), the same for the placebo split (should be chance), single
covariates (length, raw score, declared nuisances), and how much of the text the annotator saw
(share of items over the 2,500-char annotation cap and the 5,000-char judge cap).
CPU. Usage: python item_gap_diag.py [cells...]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")
O = Path("outputs/item_gaps")
CELLS = sys.argv[1:] or ["cw_community", "peer_verdict", "jokes_community", "peer_revealed", "nc_responded", "hashtagwars_verdict"]


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def sep_auc(A, B, analyzer="word", ngram=(1, 2)):
    X = [r["text"] for r in A] + [r["text"] for r in B]; y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    if len(set(y)) < 2 or len(y) < 40:
        return None
    V = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, sublinear_tf=True, max_features=50000)
    Xm = V.fit_transform(X)
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), Xm, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


def cov_auc(A, B, col):
    a = np.array([r.get(col, np.nan) for r in A], float); b = np.array([r.get(col, np.nan) for r in B], float)
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]; x = np.r_[a, b]; m = np.isfinite(x)
    if m.sum() < 40 or len(set(y[m])) < 2:
        return None
    return round(float(abs(roc_auc_score(y[m], x[m]) - .5) + .5), 3)


print("cell | real in-batch/held-out | placebo in-batch/held-out | NA% | tfidf word high~artic | tfidf char | placebo A~B word | len | raw score | >2500ch | >5000ch")
for cell in CELLS:
    d = json.load(open(O / cell / "annot/validate_codex.json"))

    def s(split):
        ps = d["splits"][split]["per_statement"]
        ib = np.array([p["auc_in_batch"] for p in ps if p["auc_in_batch"] is not None]); ho = np.array([p["auc_held_out"] for p in ps if p["auc_held_out"] is not None])
        return ib.mean(), ho.mean(), float(np.mean([p["na_rate"] for p in ps]))

    ri, rh, rna = s("real"); pi, ph, _ = s("placebo")
    A = load(O / cell / "high.jsonl"); B = load(O / cell / "articulable.jsonl"); PA = load(O / cell / "placebo_A.jsonl"); PB = load(O / cell / "placebo_B.jsonl")
    L = np.array([len(r["text"]) for r in A + B])
    items = pd.read_csv(O / cell / "items.csv", dtype={"id": str}).set_index("id")
    cols = [c for c in items.columns if c != "text"]
    for rows in (A, B, PA, PB):
        for r in rows:
            if r["id"] in items.index:
                for c in cols:
                    r[c] = items.loc[r["id"], c]
    print(f"{cell:20s} | {ri:.3f}/{rh:.3f} | {pi:.3f}/{ph:.3f} | {rna:.0%} | {sep_auc(A, B)} | {sep_auc(A, B, 'char_wb', (3, 5))} | {sep_auc(PA, PB)} | {cov_auc(A, B, 'length')} | {cov_auc(A, B, 'raw_score')} | {(L > 2500).mean():.0%} | {(L > 5000).mean():.0%}")
    nuis = [c for c in cols if c.startswith("nuis__")]
    print("    nuisance AUCs high~artic:", {c[6:60]: cov_auc(A, B, c) for c in nuis},
          "| p_T high/artic:", round(float(np.mean([r["p_T"] for r in A])), 2), round(float(np.mean([r["p_T"] for r in B])), 2),
          "| p_VA high/artic:", round(float(np.mean([r["p_VA"] for r in A])), 2), round(float(np.mean([r["p_VA"] for r in B])), 2),
          "| y high/artic:", round(float(np.mean([r["y"] for r in A])), 2), round(float(np.mean([r["y"] for r in B])), 2))
