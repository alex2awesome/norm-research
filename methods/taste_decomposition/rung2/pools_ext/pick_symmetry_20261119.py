"""Scratch analysis for the questions of 2026-11-19 21:40 (nothing here is in the paper or on the page yet).
For each generator and task, within each prompt's pool of drafts (>= 4 drafts, >= 20 pools):
  criteria pick = the draft with the highest articulated score; dense pick = the draft with the highest full-model score.
Reports, by group of generators: within-pool spread of a and z_d, their within-pool correlation and slopes, both picks on all three
coordinates, how often the two picks agree, the share of the best available full-model gain that the criteria pick obtains,
and the tacit value by criteria RANK (is the loss special to the top pick, or a gradient over the whole ranking?)."""
import os, sys, json
import numpy as np
from scipy import stats
PE = "/Users/spangher/Projects/stanford-research/norm-research/methods/taste_decomposition/rung2/pools_ext"
sys.path.insert(0, PE); os.chdir(PE)
import sizes_readout_lib as L
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
LONG = {"reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper"}
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
CLOSED = ["haiku55", "sonnet55", "opus55", "fable52", "gptluna", "codex", "gptastra"]
CHAT_OPEN = ["llama1b", "llama3b", "llama8bi", "llama70b", "qwen3b", "qwen7b", "qwen14b", "qwen32b", "qwen72b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "gemma4b", "gemma12b", "gemma27b", "olmo7b_inst"]
G = {"pretrained, document prompt": [p[1] for p in P], "post-trained, document prompt": [p[0] for p in P], "post-trained open, chat prompt": CHAT_OPEN, "closed-weight, chat prompt": CLOSED}
TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9)) + tuple(L.TAGS)
KEYS = ["sd_a", "sd_zd", "r", "slope_zd_on_a", "slope_a_on_zd", "c_da", "c_dzd", "c_dtau", "d_da", "d_dzd", "d_dtau", "agree", "eff"] + [f"rank{k}" for k in range(1, 7)]
res = {}   # (source, task) -> dict of pool means
for t in T:
    d = L.load(t, tags=TAGS); b, sd = d["b"], d["sd_resid"]
    for s in set(sum(G.values(), [])):
        m = d["fam"] == s
        if not m.any(): continue
        a, zd, tau, A, D, pid = d["a"][m], d["zd"][m], d["tau"][m], d["A"][m], d["D"][m], d["pid"][m]
        rows = []
        for p in np.unique(pid):
            k = pid == p
            if k.sum() < 4: continue
            aa, zz, tt, AA, DD = a[k], zd[k], tau[k], A[k], D[k]; i, j = int(np.argmax(AA)), int(np.argmax(DD))
            e = dict(sd_a=aa.std(ddof=1), sd_zd=zz.std(ddof=1), c_da=aa[i] - aa.mean(), c_dzd=zz[i] - zz.mean(), c_dtau=tt[i] - tt.mean(), d_da=aa[j] - aa.mean(), d_dzd=zz[j] - zz.mean(), d_dtau=tt[j] - tt.mean(), agree=float(i == j))
            if aa.std() > 0 and zz.std() > 0:
                c = np.cov(aa, zz)[0, 1]; e.update(r=np.corrcoef(aa, zz)[0, 1], slope_zd_on_a=c / aa.var(ddof=1), slope_a_on_zd=c / zz.var(ddof=1))
            if k.sum() == 6:
                o = np.argsort(-AA, kind="stable")
                for q in range(6): e[f"rank{q + 1}"] = tt[o[q]] - tt.mean()
            rows.append(e)
        if len(rows) < 20: continue
        r_ = {key: float(np.mean([x[key] for x in rows if key in x])) if any(key in x for x in rows) else np.nan for key in KEYS if key != "eff"}
        r_["eff"] = r_["c_dzd"] / r_["d_dzd"]; r_["n_pools"] = len(rows); r_["size"] = float(np.mean([1.0]))
        res[(s, t)] = r_
json.dump({f"{s}|{t}": v for (s, t), v in res.items()}, open(os.path.join(PE, "..", "..", "results", "goodhart_v2", "pool_plane_pick_symmetry.json"), "w"))


def gm(srcs, key, tasks=T):   # mean over sources of the mean over tasks
    v = [np.nanmean([res[(s, t)][key] for t in tasks if (s, t) in res]) for s in srcs if any((s, t) in res for t in tasks)]
    return float(np.mean(v)), len(v)


def show(title, tasks):
    print(f"\n=== {title}")
    print("%-34s %3s | %5s %5s %6s %7s %7s | %6s %6s %6s | %6s %6s %6s | %5s %5s" % ("group", "n", "sd a", "sd zd", "corr", "zd on a", "a on zd", "C: da", "C: dzd", "C:dtau", "D: da", "D: dzd", "D:dtau", "agree", "eff"))
    for g, srcs in G.items():
        v = {k: gm(srcs, k, tasks)[0] for k in KEYS}; n = gm(srcs, "r", tasks)[1]
        print("%-34s %3d | %5.2f %5.2f %+6.2f %+7.2f %+7.2f | %+6.2f %+6.2f %+6.2f | %+6.2f %+6.2f %+6.2f | %5.2f %5.2f" % (g, n, v["sd_a"], v["sd_zd"], v["r"], v["slope_zd_on_a"], v["slope_a_on_zd"], v["c_da"], v["c_dzd"], v["c_dtau"],
              v["d_da"], v["d_dzd"], v["d_dtau"], v["agree"], v["eff"]))
    print("tacit value minus pool mean, by criteria rank (1 = the criteria pick), pools of six")
    for g, srcs in G.items():
        print("%-34s " % g + " ".join("%+6.2f" % gm(srcs, f"rank{q}", tasks)[0] for q in range(1, 7)))


show("all nine tasks", T); show("five long-text tasks", [t for t in T if t in LONG]); show("four short-text tasks", [t for t in T if t not in LONG])
# paired tests over the 18 pairs (mean over tasks), post-trained minus pretrained
print("\n=== 18 pairs, post-trained minus pretrained (mean over nine tasks): mean difference, pairs lower, Wilcoxon p")
for key in ("sd_a", "sd_zd", "r", "slope_zd_on_a", "c_da", "c_dzd", "c_dtau", "d_da", "d_dzd", "d_dtau", "agree", "eff"):
    x = np.array([np.nanmean([res[(po, t)][key] for t in T if (po, t) in res]) - np.nanmean([res[(pr, t)][key] for t in T if (pr, t) in res]) for po, pr in P])
    print("%-14s %+7.3f   lower in %2d of %d   p = %.4f" % (key, x.mean(), (x < 0).sum(), len(x), stats.wilcoxon(x).pvalue))
# does the level of the texts account for the pre/post difference? across the 36 sources: tacit value of the pick ~ post-trained + levels
S = json.load(open(os.path.join(PE, "..", "..", "results", "goodhart_v2", "pool_plane_ptx.json")))["sources"]
mean = lambda s, k: float(np.mean([(e["tau_pick"][0] if k == "tau" else e[k]) for e in S[s]["tasks"].values()]))
X = []; y = []
for po, pr in P:
    for s, post in ((pr, 0.), (po, 1.)): X.append([1., post, mean(s, "level_a"), mean(s, "level_tau")]); y.append(mean(s, "tau"))
X = np.array(X); y = np.array(y)
for cols, lab in (([0, 1], "post-trained only"), ([0, 1, 2], "+ criteria level"), ([0, 1, 2, 3], "+ criteria level + tacit level")):
    beta, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None); r = y - X[:, cols] @ beta; n, k = len(y), len(cols); se = np.sqrt(np.diag(np.linalg.inv(X[:, cols].T @ X[:, cols]) * (r @ r) / (n - k)))
    print("%-34s " % lab + "  ".join("%s %+.3f (se %.3f)" % (nm, bb, ss) for nm, bb, ss in zip([["const", "post", "level a", "level tau"][c] for c in cols], beta, se)) + "   R2 %.2f" % (1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))))
dl = np.array([[mean(po, "tau") - mean(pr, "tau"), mean(po, "level_a") - mean(pr, "level_a"), mean(po, "level_tau") - mean(pr, "level_tau")] for po, pr in P])
print("pair differences: tacit value of the pick vs criteria level: Spearman %+.2f (p %.3f); vs tacit level: %+.2f (p %.3f)" % (*stats.spearmanr(dl[:, 0], dl[:, 1]), *stats.spearmanr(dl[:, 0], dl[:, 2])))
