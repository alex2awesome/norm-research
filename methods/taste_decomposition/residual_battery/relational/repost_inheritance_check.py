#!/usr/bin/env python3
"""Diagnostic for the joke result of the relational pilot (informs the reading; the measurement stays the judge's):
do the retrieved earlier posts' own vote scores (never shown to the judge) predict the item's label? If an item is a repost of a joke that
did well before, its success could be inherited rather than judged. Reads the same pool as relational_build.py (posts of >= 7 words,
same order) and context_jokes_community.json (pool indices of the 8 similar earlier posts per item).
Arms on the corpus_memory_knn frame: VA | VA + inherited score (log1p of max and mean score of the 8 earlier posts) | VA + relational
(similar) | VA + relational (similar) + inherited score."""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); import corpus_memory_knn as K  # noqa
REPO = HERE.parents[3]; csv.field_size_limit(10 ** 9)
sc = []
with open(REPO / "datasets/humor/reddit_jokes_1m.csv.gz", newline="") as fh:
    for r in csv.DictReader(fh):
        x = (str(r["title"]).strip() + "\n" + ("" if r["selftext"] in ("", "nan", "[removed]", "[deleted]") else str(r["selftext"]).strip())).strip()
        if len(x.split()) < 7: continue
        try: float(r["created_utc"])
        except ValueError: continue
        try: sc.append(float(r["score"]))
        except ValueError: sc.append(np.nan)
sc = np.array(sc); ctx = json.load(open(HERE / "context_jokes_community.json"))
T, y, groups, dense, VA = K.load("jokes_community"); z = np.load(K.F / "jokes_community.npz", allow_pickle=True); ids = [str(i) for i in z["ids"]]
inh = np.full((len(ids), 2), np.nan)
for n, i in enumerate(ids):
    s = ctx[i]["sim"]
    if s: v = np.log1p(np.clip(sc[s], 0, None)); inh[n] = [np.nanmax(v), np.nanmean(v)]
R = np.full((len(ids), 6), np.nan)
for l in open(HERE / "scores_jokes_community.jsonl"):
    r = json.loads(l); _, row, k, cond = r["id"].split("|")
    if cond == "sim": R[int(row), int(k)] = np.nan if r["value"] is None else r["value"]
has = np.isfinite(inh[:, 0]); idx = np.flatnonzero(has); yy, gg = y[idx], groups[idx]; folds = list(GroupKFold(n_splits=5).split(np.zeros(len(yy)), yy, gg))
print(f"rows with context {has.sum()}; AUC of the inherited max score alone {roc_auc_score(yy, inh[idx, 0]):.3f}, mean {roc_auc_score(yy, inh[idx, 1]):.3f}")
for nm, M in (("VA", VA[idx]), ("VA + inherited score", np.column_stack([VA[idx], inh[idx]])), ("VA + relational (similar)", np.column_stack([VA[idx], R[idx]])),
              ("VA + relational + inherited", np.column_stack([VA[idx], R[idx], inh[idx]]))):
    print("%-30s %.3f" % (nm, np.mean([roc_auc_score(yy, K.fit_oof([(M[tr], M[te]) for tr, te in folds], yy, folds, s)) for s in K.SEEDS])))
