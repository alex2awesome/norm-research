#!/usr/bin/env python3
"""Item-level gap, diagnostic 2 (2026-09-24 evening): is tacitness item-legible from the text AT ALL?

Three readouts per task, all label-free with respect to the annotator:
  (1) universe-scale: cross-validated (GroupKFold by context) prediction of the per-item gap (bits) and
      of |gap| from the text, by TF-IDF ridge and by bge-large embeddings + ridge; Spearman with the
      truth, and AUC for "top-decile gap vs rest". If the gap cannot be predicted from text, no stated
      property can predict it either, and the null on stories / ICLR is about the items, not the annotator.
  (2) group-scale: bge-large + logistic separability of high-gap vs articulable (and placebo A vs B).
  (3) stories only: thread-position covariates (closure/cw_community/cw_position_covariates.csv) against
      the gap: AUC high vs articulable per column, Spearman(gap, column) over the universe.
Usage (ai_usage env; GPU optional for the encoder): python item_gap_diag2.py [cells...]
Output: outputs/item_gaps/diag2.json + stdout table
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict

warnings.filterwarnings("ignore")
O = Path("outputs/item_gaps")
CELLS = sys.argv[1:] or ["cw_community", "peer_verdict", "jokes_community", "peer_revealed", "nc_responded", "hashtagwars_verdict"]
MAXC = 4000


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


_enc = None


def embed(texts):
    global _enc
    if _enc is None:
        from sentence_transformers import SentenceTransformer
        _enc = SentenceTransformer("BAAI/bge-large-en-v1.5")
    return _enc.encode([t[:MAXC] for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def cv_pred_reg(X, y, groups):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        p[te] = Ridge(alpha=3.0).fit(X[tr], y[tr]).predict(X[te])
    return p


def sep_auc_X(X, y):
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 3)


out = {}
print("cell | n | TFIDF: rho(gap) rho(|gap|) AUC(top-decile) | BGE: rho(gap) rho(|gap|) AUC(top-decile) | BGE group high~artic | BGE placebo A~B")
for cell in CELLS:
    items = pd.read_csv(O / cell / "items.csv", dtype={"id": str, "group": str})
    items = items[np.isfinite(items.gap_bits)].reset_index(drop=True)
    import gzip
    tmap = {}
    with gzip.open(Path("methods/taste_decomposition/fusion/t0_rows") / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            rr = json.loads(line)
            if "id" in rr:
                tmap[str(rr["id"])] = rr["text"]
            if "uid" in rr:
                tmap[str(rr["uid"]).split("|", 1)[-1]] = rr["text"]
    texts = [tmap.get(i, "") for i in items.id]; g = items.gap_bits.to_numpy(float); ag = np.abs(g); grp = items.group.astype(str).to_numpy()
    top = (g >= np.quantile(g, .9)).astype(int)
    r = {"n": int(len(items))}
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=60000)
    Xt = V.fit_transform([t[:MAXC] for t in texts])
    for name, X in (("tfidf", Xt), ("bge", embed(texts))):
        pg = cv_pred_reg(X, g, grp); pa = cv_pred_reg(X, ag, grp)
        r[name] = {"rho_gap": round(float(spearmanr(pg, g).correlation), 3), "rho_absgap": round(float(spearmanr(pa, ag).correlation), 3),
                   "auc_top_decile": round(float(roc_auc_score(top, pg)), 3) if top.sum() > 10 else None}
    A = load(O / cell / "high.jsonl"); B = load(O / cell / "articulable.jsonl"); PA = load(O / cell / "placebo_A.jsonl"); PB = load(O / cell / "placebo_B.jsonl")
    E = embed([x["text"] for x in A + B]); yAB = np.r_[np.ones(len(A)), np.zeros(len(B))]
    EP = embed([x["text"] for x in PA + PB]); yP = np.r_[np.ones(len(PA)), np.zeros(len(PB))]
    r["bge_group_high_vs_artic"] = sep_auc_X(E, yAB) if len(A) > 20 and len(B) > 20 else None
    r["bge_group_placebo"] = sep_auc_X(EP, yP) if len(PA) > 20 and len(PB) > 20 else None
    t, b = r["tfidf"], r["bge"]
    print(f"{cell:20s} | {r['n']} | {t['rho_gap']:+.3f} {t['rho_absgap']:+.3f} {t['auc_top_decile']} | {b['rho_gap']:+.3f} {b['rho_absgap']:+.3f} {b['auc_top_decile']} | {r['bge_group_high_vs_artic']} | {r['bge_group_placebo']}", flush=True)
    if cell == "cw_community":
        cov = pd.read_csv("methods/taste_decomposition/closure/cw_community/cw_position_covariates.csv")
        idc = next(c for c in cov.columns if c.lower() in ("id", "row_id", "item_id", "uid"))
        cov[idc] = cov[idc].astype(str); cov = cov.set_index(idc)
        num = [c for c in cov.columns if pd.api.types.is_numeric_dtype(cov[c]) and c not in items.columns]
        j = items.set_index("id").join(cov[num], how="inner")
        idsA = {x["id"] for x in A}; idsB = {x["id"] for x in B}
        pos = {}
        for c in num:
            x = j[c].to_numpy(float); m = np.isfinite(x)
            if m.sum() < 200:
                continue
            rho = spearmanr(x[m], j.gap_bits.to_numpy(float)[m]).correlation
            inA = j.index.isin(idsA); inB = j.index.isin(idsB); mm = (inA | inB) & m
            auc = float(abs(roc_auc_score(inA[mm], x[mm]) - .5) + .5) if mm.sum() > 40 and 0 < inA[mm].sum() < mm.sum() else None
            pos[c] = {"rho_gap_universe": round(float(rho), 3), "auc_high_vs_artic": None if auc is None else round(auc, 3)}
        r["stories_position_covariates"] = pos
        print("    stories position covariates:", json.dumps(pos), flush=True)
    out[cell] = r
(O / "diag2.json").write_text(json.dumps(out, indent=1))
