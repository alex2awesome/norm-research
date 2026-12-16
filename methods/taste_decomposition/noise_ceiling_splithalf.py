#!/usr/bin/env python3
"""Split-half noise ceilings (2026-09-11; reviewer point p.7b) for the tasks whose
labels are aggregates of repeated per-item judgments on disk:

  peer review (ICLR decisions): each paper has several reviewer recommendations.
    Split reviewers at random into two halves per paper; ceiling = AUC of the
    half-A mean recommendation for the decision, and Spearman(half A, half B)
    across papers with the Spearman-Brown correction to full length.
  (New Yorker caption ratings are retired and are not used.)

Output: results/noise_ceiling_splithalf.json
"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R = "/Users/spangher/Projects/stanford-research/norm-research"
rng = np.random.default_rng(20260911)
out = {}

def sb(r):  # Spearman-Brown to double length
    return 2 * r / (1 + r)

# ---------------- peer review ----------------
rv = pd.read_csv(f"{R}/datasets/peer-review/unified_reviews.csv.gz")
pp = pd.read_csv(f"{R}/datasets/peer-review/unified_papers.csv.gz")
rv = rv[(rv.is_meta_review == False) & rv.recommendation_numeric.notna()]
pp = pp[pp.decision_unified.notna()]
import os
VENUE = os.environ.get("NC_VENUE", "")
if VENUE:
    m = pp.venue_key.astype(str).str.lower().str.contains(VENUE.lower()) | pp.venue.astype(str).str.lower().str.contains(VENUE.lower())
    pp = pp[m]; print("venue filter", VENUE, "->", len(pp), "papers; venues:", pp.venue_key.value_counts().head(6).to_dict())
dec = pp.set_index("paper_id")["decision_unified"].astype(str).str.lower()
ypos = dec.str.contains("accept") & ~dec.str.contains("reject")
grp = rv.groupby("paper_id")["recommendation_numeric"].apply(list)
grp = grp[grp.map(len) >= 2]; grp = grp[grp.index.isin(ypos.index)]
res = []
for b in range(200):
    A, B, Y = [], [], []
    for pid, recs in grp.items():
        recs = np.array(recs, float); perm = rng.permutation(len(recs)); h = len(recs) // 2
        if h == 0: continue
        A.append(recs[perm[:h]].mean()); B.append(recs[perm[h:]].mean()); Y.append(int(ypos[pid]))
    A, B, Y = map(np.array, (A, B, Y))
    res.append((roc_auc_score(Y, A), spearmanr(A, B).correlation, roc_auc_score(Y, (A + B) / 2)))
res = np.array(res)
out["peer_review_decision" + ("_" + VENUE if VENUE else "")] = dict(venue=VENUE or "all", n_papers=int(len(grp)), n_reviews_mean=float(grp.map(len).mean()),
    auc_half=float(res[:, 0].mean()), auc_half_ci=[float(np.percentile(res[:, 0], 2.5)), float(np.percentile(res[:, 0], 97.5))],
    auc_all_reviewers=float(res[:, 2].mean()), splithalf_rho=float(res[:, 1].mean()), spearman_brown_rho=float(sb(res[:, 1].mean())),
    note="half = random half of a paper's non-meta reviews; ceiling = AUC(mean rec of half A -> decision); decision was made with all reviews, so auc_all_reviewers is an upper reference")
KEY="peer_review_decision" + ("_" + VENUE if VENUE else "")
print("peer", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[KEY].items() if k != "note"})

# captions: New Yorker caption-contest ratings are RETIRED (2026-09-11; humor README) — not computed.
OUT=f"{R}/methods/taste_decomposition/results/noise_ceiling_splithalf.json"
prev=json.load(open(OUT)) if os.path.exists(OUT) else {}
prev.update(out); json.dump(prev, open(OUT, "w"), indent=1)
print("NOISE_CEILING_DONE")
