"""Does "competence" account for the weaker link between criteria and full model among post-trained drafts? (2026-11-19, scratch check)
Competence reading: a weak generator's drafts differ in obvious ways that both models see (broken, off-topic, cut short); a capable generator's
drafts differ only in fine ways, on which the two models part. If that is all post-training does, then pools of pretrained and post-trained
drafts that are EQUALLY spread out, or that contain no obviously weak draft, should show the same link.
Pools: the 18 pretrained / post-trained pairs under the document prompt, nine tasks, pools of >= 4 drafts.
  (1) all pools; (2) pools with no weak draft (every draft above -1 on both coordinates, i.e. above about the 16th percentile of human items);
  (3) pools matched on spread: thirds of the within-pool s.d. of a x thirds of the within-pool s.d. of z_d, within task.
Reported per group: within-pool correlation of a and z_d, tacit value of the criteria pick, number of pools; and the post-minus-pre difference
with an interval from resampling the 18 pairs."""
import os, sys
import numpy as np
PE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, PE); os.chdir(PE)
import sizes_readout_lib as L
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
LONG = {"reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper"}
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",) + tuple(L.TAGS)
rows = []   # one row per pool: pair index, post (0/1), task, r, pick loss, sd_a, sd_zd, weak (any draft below -1 on either coordinate)
for t in T:
    d = L.load(t, tags=TAGS)
    for k, (po, pr) in enumerate(P):
        for post, s in ((0, pr), (1, po)):
            m = d["fam"] == s
            a, zd, tau, A, pid = d["a"][m], d["zd"][m], d["tau"][m], d["A"][m], d["pid"][m]
            for p in np.unique(pid):
                q = pid == p
                if q.sum() < 4 or a[q].std() == 0 or zd[q].std() == 0: continue
                i = int(np.argmax(A[q]))
                rows.append((k, post, t, np.corrcoef(a[q], zd[q])[0, 1], tau[q][i] - tau[q].mean(), a[q].std(ddof=1), zd[q].std(ddof=1), float(min(a[q].min(), zd[q].min()) < -1)))
K, POST, TASK = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
R, LOSS, SA, SZ, WEAK = (np.array([r[j] for r in rows]) for j in (3, 4, 5, 6, 7))
rng = np.random.default_rng(0)


def pairdiff(keep, val, strata=None):
    """post minus pre, mean over tasks of the mean over pools, per pair -> mean over pairs with a 95% interval over pairs; with strata: mean within
    task x stratum, weighted by the smaller of the two pool counts"""
    out = []
    for k in range(len(P)):
        ds = []
        for t in T:
            m = keep & (K == k) & (TASK == t)
            if strata is None:
                if (m & (POST == 0)).sum() >= 5 and (m & (POST == 1)).sum() >= 5: ds.append(val[m & (POST == 1)].mean() - val[m & (POST == 0)].mean())
            else:
                num = den = 0.
                for s_ in np.unique(strata[m]):
                    a_, b_ = m & (strata == s_) & (POST == 1), m & (strata == s_) & (POST == 0); w = min(a_.sum(), b_.sum())
                    if w >= 2: num += w * (val[a_].mean() - val[b_].mean()); den += w
                if den > 0: ds.append(num / den)
        if ds: out.append(np.mean(ds))
    out = np.array(out); bs = [rng.choice(out, len(out)).mean() for _ in range(4000)]
    return out.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((out < 0).sum()), len(out)


def level(keep, val, post):
    v = [np.mean([val[keep & (K == k) & (TASK == t) & (POST == post)].mean() for t in T if (keep & (K == k) & (TASK == t) & (POST == post)).sum() >= 5]) for k in range(len(P))]
    return float(np.nanmean(v))


ALL = np.ones(len(R), bool); STR = np.zeros(len(R), int)
for t in T:
    m = TASK == t; qa = np.quantile(SA[m], [1 / 3, 2 / 3]); qz = np.quantile(SZ[m], [1 / 3, 2 / 3]); STR[m] = 3 * np.searchsorted(qa, SA[m]) + np.searchsorted(qz, SZ[m])
print("share of pools with a weak draft: pretrained %.2f, post-trained %.2f" % (WEAK[POST == 0].mean(), WEAK[POST == 1].mean()))
print("within-pool s.d.: a pretrained %.2f post %.2f | z_d pretrained %.2f post %.2f" % (SA[POST == 0].mean(), SA[POST == 1].mean(), SZ[POST == 0].mean(), SZ[POST == 1].mean()))
for nm, tasks in (("all nine tasks", T), ("five long-text tasks", [t for t in T if t in LONG]), ("four short-text tasks", [t for t in T if t not in LONG])):
    TT = np.isin(TASK, tasks); print(f"\n=== {nm}")
    for lab, keep, strata in (("all pools", ALL & TT, None), ("pools with no weak draft", (WEAK == 0) & TT, None), ("pools matched on both spreads", ALL & TT, STR)):
        for vn, val in (("correlation", R), ("tacit value of the criteria pick", LOSS)):
            dm, lo, hi, neg, n = pairdiff(keep, val, strata)
            print("%-30s %-33s pre %+.2f post %+.2f | post - pre %+.3f [%+.3f, %+.3f], lower in %d of %d pairs | pools %d / %d" % (lab, vn, level(keep, val, 0), level(keep, val, 1), dm, lo, hi, neg, n, (keep & (POST == 0)).sum(), (keep & (POST == 1)).sum()))
