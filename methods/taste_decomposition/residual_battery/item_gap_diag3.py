#!/usr/bin/env python3
"""Item-level gap, diagnostic 3: which words mark the high-gap items where tacitness is item-legible.
TF-IDF logistic regression high-gap vs matched articulable; top coefficients each way. CPU."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
O = Path("outputs/item_gaps")
for cell in sys.argv[1:] or ["nc_responded", "hashtagwars_verdict", "cw_community"]:
    A = [json.loads(l) for l in open(O / cell / "high.jsonl") if l.strip()]
    B = [json.loads(l) for l in open(O / cell / "articulable.jsonl") if l.strip()]
    X = [r["text"][:4000] for r in A + B]; y = np.r_[np.ones(len(A)), np.zeros(len(B))]
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=30000, stop_words="english")
    Xm = V.fit_transform(X)
    m = LogisticRegression(C=2.0, max_iter=3000).fit(Xm, y)
    f = np.array(V.get_feature_names_out()); c = m.coef_[0]; o = np.argsort(c)
    print(f"== {cell}")
    print("   high-gap markers:   " + ", ".join(f[o[::-1][:18]]))
    print("   articulable markers: " + ", ".join(f[o[:18]]))
    L = np.array([len(r["text"]) for r in A]); LB = np.array([len(r["text"]) for r in B])
    print(f"   median chars high {np.median(L):.0f} vs articulable {np.median(LB):.0f}; y-rate high {np.mean([r['y'] for r in A]):.2f} articulable {np.mean([r['y'] for r in B]):.2f}")
