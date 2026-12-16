"""Does the articulability gap sit where the reviewers themselves disagreed?  (ICLR accept)

The earlier attempt joined reviews by normalised title and matched 0.4%.  The frame's ids are
the normalised first 200 characters of the ABSTRACT, and unified_papers carries the abstract,
so the join goes frame id -> paper_id -> unified_reviews, which has a numeric recommendation
per review.  Reviewer disagreement = std of recommendation_numeric over the paper's non-meta
reviews.  Label-independent covariate (it is a property of the reviews, not the decision).

Readout: T (dense, from the frame) and VA (this script's own grouped OOF refit of the bank,
same recipe as corpus_memory_knn.py) within terciles of disagreement, plus unanimous
(std == 0) vs contested (std > 0).  Descriptive; one task; no prereg.
"""
from __future__ import annotations
import gzip, json, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TD = Path(__file__).resolve().parents[1]
ROOT = TD.parents[1]
F = TD / "fusion" / "t0_rows"
R = TD / "results" / "residual_battery"


def norm(s, n=200):
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip())
    return s[:n]


def va_oof(VA, y, groups, seeds=(0, 1, 2)):
    oof = np.zeros(len(y))
    for seed in seeds:
        for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups):
            med = np.nanmedian(VA[tr], axis=0); med = np.where(np.isnan(med), 0.0, med)
            Mtr = np.where(np.isnan(VA[tr]), med, VA[tr]); Mte = np.where(np.isnan(VA[te]), med, VA[te])
            clf = HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.06, max_iter=400, random_state=seed).fit(Mtr, y[tr])
            oof[te] += clf.predict_proba(Mte)[:, 1] / len(seeds)
    return oof


def main():
    z = np.load(F / "peer_verdict.npz", allow_pickle=True)
    ids = np.array([str(i) for i in z["ids"]]); y = z["y"].astype(int); groups = z["groups"].astype(str)
    dense = z["dense"].astype(float); VA = z["VA_raw"].astype(float)
    u = pd.read_csv(ROOT / "datasets/peer-review/unified_papers.csv.gz", usecols=["paper_id", "venue_key", "abstract", "year"])
    u = u[u.venue_key == "iclr"].copy(); u["key"] = u.abstract.map(norm)
    key2pid = u.drop_duplicates("key").set_index("key")["paper_id"]
    pid = pd.Series(ids).map(key2pid)
    print(f"frame rows {len(ids)}; matched to a paper_id: {pid.notna().sum()}")
    rv = pd.read_csv(ROOT / "datasets/peer-review/unified_reviews.csv.gz",
                     usecols=["paper_id", "is_meta_review", "recommendation_numeric"])
    rv = rv[(~rv.is_meta_review.astype(bool)) & rv.paper_id.isin(set(pid.dropna()))]
    agg = rv.groupby("paper_id").recommendation_numeric.agg(["std", "mean", "count"])
    d = pd.DataFrame({"pid": pid, "y": y, "dense": dense}).join(agg, on="pid")
    d["va"] = va_oof(VA, y, groups)
    m = d.dropna(subset=["std"]) ; m = m[m["count"] >= 2]
    print(f"rows with >=2 scored reviews: {len(m)} (mean reviews {m['count'].mean():.2f}); positive rate {m.y.mean():.3f}")
    out = {"n": int(len(m)), "overall": {"T": float(roc_auc_score(m.y, m.dense)), "VA": float(roc_auc_score(m.y, m.va))}}
    out["overall"]["gap"] = out["overall"]["T"] - out["overall"]["VA"]
    print(f"overall: T {out['overall']['T']:.3f} VA {out['overall']['VA']:.3f} gap {out['overall']['gap']:+.3f}")

    def block(name, sub):
        if len(sub) < 60 or sub.y.nunique() < 2:
            return None
        t, v = roc_auc_score(sub.y, sub.dense), roc_auc_score(sub.y, sub.va)
        r = {"n": int(len(sub)), "pos": round(float(sub.y.mean()), 3), "T": round(t, 3), "VA": round(v, 3), "gap": round(t - v, 3),
             "mean_std": round(float(sub["std"].mean()), 3)}
        print(f"  {name:28s} n={r['n']:4d} pos={r['pos']:.2f} T={r['T']:.3f} VA={r['VA']:.3f} gap={r['gap']:+.3f}")
        return r
    print("by reviewer disagreement (std of recommendation):")
    q = m["std"].quantile([1/3, 2/3]).values
    out["terciles"] = [block("low disagreement", m[m["std"] <= q[0]]), block("mid", m[(m["std"] > q[0]) & (m["std"] <= q[1])]),
                       block("high disagreement", m[m["std"] > q[1]])]
    out["unanimous_vs_contested"] = [block("unanimous (std=0)", m[m["std"] == 0]), block("contested (std>0)", m[m["std"] > 0])]
    # the decision margin is a second, related covariate: distance of the mean score from the venue's median
    m = m.copy(); m["margin"] = (m["mean"] - m["mean"].median()).abs()
    q2 = m.margin.quantile([1/3, 2/3]).values
    print("by decision margin (|mean score - median|):")
    out["margin_terciles"] = [block("near the bar", m[m.margin <= q2[0]]), block("mid", m[(m.margin > q2[0]) & (m.margin <= q2[1])]),
                              block("far from the bar", m[m.margin > q2[1]])]
    json.dump(out, open(R / "iclr_disagreement.json", "w"), indent=1)
    print("saved", R / "iclr_disagreement.json")


if __name__ == "__main__":
    main()
