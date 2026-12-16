"""Pair-level view of the competence check (competence_check_20261119.py), for the question of 2026-11-19 23:50:
how is each column of the table averaged, and does the post-minus-pre difference come out of the 18 pair-level differences?
Same pools, same weak-draft rule (any draft below -1 on a or z_d), same >= 5-pool minimum per model and task.
Prints, for the tacit value of the criteria pick, per model pair:
  own-task columns   pretrained mean over the tasks where the PRETRAINED model has >= 5 pools; post-trained likewise (what the table's
                     "pre" and "post" columns average over pairs)
  common tasks       tasks where BOTH have >= 5 pools; pre and post means over those tasks and their difference (what the table's
                     "post - pre" column averages over pairs; the interval resamples the 18 differences)"""
import os, sys
import numpy as np
PE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, PE); os.chdir(PE)
import sizes_readout_lib as L
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
NAME = ["Llama 3.2 1B", "Llama 3.2 3B", "Llama 3.1 8B", "Llama 3.1 70B", "Qwen 2.5 3B", "Qwen 2.5 7B", "Qwen 2.5 14B", "Qwen 2.5 32B", "Qwen 2.5 72B", "Qwen 3 4B", "Qwen 3 8B", "Qwen 3 14B",
        "Gemma 3 1B", "Gemma 3 4B", "Gemma 3 12B", "Gemma 3 27B", "OLMo 3 7B", "OLMo 3 32B"]
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",) + tuple(L.TAGS)
loss = {}   # (pair, post, task) -> list of per-pool tacit value of the criteria pick, pools with no weak draft
for t in T:
    d = L.load(t, tags=TAGS)
    for k, (po, pr) in enumerate(P):
        for post, s in ((0, pr), (1, po)):
            m = d["fam"] == s; a, zd, tau, A, pid = d["a"][m], d["zd"][m], d["tau"][m], d["A"][m], d["pid"][m]
            for p in np.unique(pid):
                q = pid == p
                if q.sum() < 4 or a[q].std() == 0 or zd[q].std() == 0 or min(a[q].min(), zd[q].min()) < -1: continue
                i = int(np.argmax(A[q])); loss.setdefault((k, post, t), []).append(tau[q][i] - tau[q].mean())
ok = lambda k, post, t: len(loss.get((k, post, t), [])) >= 5
tm = lambda k, post, t: float(np.mean(loss[(k, post, t)]))
print("Tacit value of the criteria pick, pools with no weak draft. Each task value = mean over that model's pools for the task.\n")
print("%-14s | %-26s | %-46s" % ("", "own tasks (table columns)", "common tasks (table difference)"))
print("%-14s | %5s %6s %5s %6s | %5s %7s %7s %7s  %s" % ("model pair", "n pre", "pre", "n post", "post", "n", "pre", "post", "diff", "pools pre/post on common tasks"))
own_pre, own_post, D, CP, CQ = [], [], [], [], []
for k in range(len(P)):
    tp = [t for t in T if ok(k, 0, t)]; tq = [t for t in T if ok(k, 1, t)]; tc = [t for t in T if ok(k, 0, t) and ok(k, 1, t)]
    op = np.mean([tm(k, 0, t) for t in tp]) if tp else np.nan; oq = np.mean([tm(k, 1, t) for t in tq]) if tq else np.nan; own_pre.append(op); own_post.append(oq)
    if tc:
        cp = np.mean([tm(k, 0, t) for t in tc]); cq = np.mean([tm(k, 1, t) for t in tc]); dd = np.mean([tm(k, 1, t) - tm(k, 0, t) for t in tc]); D.append(dd); CP.append(cp); CQ.append(cq)
        print("%-14s | %5d %+6.2f %5d %+6.2f | %5d %+7.3f %+7.3f %+7.3f  %d / %d" % (NAME[k], len(tp), op, len(tq), oq, len(tc), cp, cq, dd, sum(len(loss[(k, 0, t)]) for t in tc), sum(len(loss[(k, 1, t)]) for t in tc)))
    else: print("%-14s | %5d %+6.2f %5d %+6.2f | %5d   (no task where both have >= 5 pools)" % (NAME[k], len(tp), op, len(tq), oq, 0))
D = np.array(D); rng = np.random.default_rng(0); bs = [rng.choice(D, len(D)).mean() for _ in range(4000)]
print("\nmean over the %d pairs:" % len(D))
print("  own-task columns (the table's pre / post):  pre %+.3f  post %+.3f  -> their difference %+.3f" % (np.nanmean(own_pre), np.nanmean(own_post), np.nanmean(own_post) - np.nanmean(own_pre)))
print("  common tasks:                               pre %+.3f  post %+.3f  -> mean of the pair differences %+.3f [%+.3f, %+.3f], lower in %d of %d" % (
      np.mean(CP), np.mean(CQ), D.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (D < 0).sum(), len(D)))
print("  median pair difference %+.3f; sum of the %d differences %+.3f" % (np.median(D), len(D), D.sum()))
