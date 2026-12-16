#!/usr/bin/env python3
"""Pretrained against post-trained drafts, three versions side by side (2026-11-20; task C3 of notes/2026-11-20__overnight_roadmap_for_opus.md).

Same 18 model pairs, same document prompt, nine tasks, first 50 prompts, six drafts per prompt (drafts differ by sampling only).
  (a) unfiltered: tacit value of the criteria pick (tau of the pick minus the pool mean of tau), every pool with 4 or more drafts
  (b) weak-draft filter: pools are dropped when any draft is below a threshold on a or z_d, for thresholds -2.0 to 0.0 in steps of .25
      (competence_pairs_20261119.py uses -1); for each threshold the post-minus-pre difference over pairs, and how many pools survive by
      stage and by model size. The filter conditions on the outcome scores, so it is reported as a curve, not as one number.
  (c) spread-controlled slope: within-prompt slope of z_d on a regressed on 1/S (S = within-prompt variance of a) and a post-trained
      indicator, per task over the 36 sources; the coefficient of the indicator averaged over tasks, with a bootstrap over the 18 pairs
      (a pair's two sources are resampled together).
Per pair and task, a value needs >= 5 pools for both members; the pair difference is the mean over its common tasks; intervals resample
the 18 pair differences (4,000 draws).
  python3 prepost_three_versions_20261120.py  ->  ../../results/goodhart_v2/prepost_three_versions.json
"""
import json, os, sys
import numpy as np
PE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, PE); os.chdir(PE)
import sizes_readout_lib as L
from competence_pairs_20261119 import T, P, NAME  # noqa: E402  (the import runs that script's printout once; its numbers are version b at -1)
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",) + tuple(L.TAGS)
SIZE = [1, 3, 8, 70, 3, 7, 14, 32, 72, 4, 8, 14, 1, 4, 12, 27, 7, 32]
TH = [round(x, 2) for x in np.arange(-2.0, 0.001, 0.25)]
rng = np.random.default_rng(20261120)
pools = {}   # (pair k, post, task) -> list of (tacit value of the pick, weakest draft = min over drafts of min(a, z_d))
spread = {}  # (pair k, post, task) -> (S, slope)
for t in T:
    d = L.load(t, tags=TAGS)
    for k, (po, pr) in enumerate(P):
        for post, s in ((0, pr), (1, po)):
            m = d["fam"] == s; a, zd, tau, A, pid = d["a"][m], d["zd"][m], d["tau"][m], d["A"][m], d["pid"][m]; saa = saz = 0.; df = 0; npool = 0
            for p in np.unique(pid):
                q = pid == p
                if q.sum() < 4 or a[q].std() == 0 or zd[q].std() == 0: continue
                i = int(np.argmax(A[q])); pools.setdefault((k, post, t), []).append((tau[q][i] - tau[q].mean(), min(a[q].min(), zd[q].min())))
                da, dz = a[q] - a[q].mean(), zd[q] - zd[q].mean(); saa += (da ** 2).sum(); saz += (da * dz).sum(); df += q.sum() - 1; npool += 1
            if npool >= 10 and saa > 0: spread[(k, post, t)] = (saa / df, saz / saa)


def pair_diffs(th):
    """-> per pair: mean over common tasks of (post - pre) tacit value, with pools whose weakest draft is below th dropped (th None = no filter)"""
    D, kept = [], {0: [0, 0], 1: [0, 0]}
    for k in range(len(P)):
        v = []
        for t in T:
            x = {post: [l for l, w in pools.get((k, post, t), []) if th is None or w >= th] for post in (0, 1)}
            for post in (0, 1): kept[post][0] += len(x[post]); kept[post][1] += len(pools.get((k, post, t), []))
            if len(x[0]) >= 5 and len(x[1]) >= 5: v.append(np.mean(x[1]) - np.mean(x[0]))
        D.append(np.mean(v) if v else np.nan)
    return np.array(D), {("pretrained", "post-trained")[p]: round(kept[p][0] / max(kept[p][1], 1), 3) for p in (0, 1)}


def summ(D):
    D = D[~np.isnan(D)]
    if not len(D): return None
    bs = [rng.choice(D, len(D)).mean() for _ in range(4000)]
    return dict(mean=round(float(D.mean()), 4), low=round(float(np.percentile(bs, 2.5)), 4), high=round(float(np.percentile(bs, 97.5)), 4), lower_in=int((D < 0).sum()), pairs=int(len(D)))


out = {}
Da, _ = pair_diffs(None); out["a_unfiltered"] = dict(summ(Da), by_pair={NAME[k]: (None if np.isnan(x) else round(float(x), 3)) for k, x in enumerate(Da)})
out["b_weak_draft_filter"] = []
for th in TH:
    D, keep = pair_diffs(th); e = summ(D) or {}
    small = [k for k in range(len(P)) if SIZE[k] <= 8]; large = [k for k in range(len(P)) if SIZE[k] > 8]
    def share(ks, post): n = sum(1 for k in ks for t in T for l, w in pools.get((k, post, t), []) if w >= th); N = sum(len(pools.get((k, post, t), [])) for k in ks for t in T); return round(n / max(N, 1), 3)
    out["b_weak_draft_filter"].append(dict(threshold=th, **e, pools_kept=keep, kept_small_models_8B_or_less={"pretrained": share(small, 0), "post-trained": share(small, 1)},
                                           kept_larger_models={"pretrained": share(large, 0), "post-trained": share(large, 1)}))


def post_coef(ks):
    co = []
    for t in T:
        R = [(1 / spread[(k, post, t)][0], spread[(k, post, t)][1], post) for k in ks for post in (0, 1) if (k, post, t) in spread]
        if len({r[2] for r in R}) < 2 or len(R) < 6: continue
        X = np.column_stack([np.ones(len(R)), [r[0] for r in R], [r[2] for r in R]]); co.append(np.linalg.lstsq(X, np.array([r[1] for r in R]), rcond=None)[0][2])
    return float(np.mean(co)), co


c0, per_task = post_coef(range(len(P))); bs = [post_coef(rng.integers(0, len(P), len(P)))[0] for _ in range(2000)]
out["c_spread_controlled"] = dict(post_trained_coefficient=round(c0, 4), low=round(float(np.percentile(bs, 2.5)), 4), high=round(float(np.percentile(bs, 97.5)), 4),
                                  negative_in_tasks=int(sum(c < 0 for c in per_task)), tasks=len(per_task), by_task={t: round(float(c), 3) for t, c in zip([t for t in T], per_task)})
json.dump(out, open(os.path.join(PE, "..", "..", "results", "goodhart_v2", "prepost_three_versions.json"), "w"), indent=1)
print("\n=== three versions (post-trained minus pretrained, tacit value of the criteria pick; mean over 18 pairs [95% interval], pairs lower)")
a = out["a_unfiltered"]; print("(a) unfiltered: %+.3f [%+.3f, %+.3f], lower in %d of %d" % (a["mean"], a["low"], a["high"], a["lower_in"], a["pairs"]))
print("(b) weak-draft filter (drop pools with any draft below the threshold on a or z_d):")
for e in out["b_weak_draft_filter"]:
    if "mean" in e: print("    %+5.2f: %+.3f [%+.3f, %+.3f], lower in %2d of %2d | pools kept pre %.2f post %.2f | small models pre %.2f post %.2f, larger pre %.2f post %.2f" % (
        e["threshold"], e["mean"], e["low"], e["high"], e["lower_in"], e["pairs"], e["pools_kept"]["pretrained"], e["pools_kept"]["post-trained"], e["kept_small_models_8B_or_less"]["pretrained"],
        e["kept_small_models_8B_or_less"]["post-trained"], e["kept_larger_models"]["pretrained"], e["kept_larger_models"]["post-trained"]))
c = out["c_spread_controlled"]; print("(c) spread-controlled slope, post-trained coefficient: %+.3f [%+.3f, %+.3f], negative in %d of %d tasks" % (c["post_trained_coefficient"], c["low"], c["high"], c["negative_in_tasks"], c["tasks"]))
