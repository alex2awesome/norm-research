#!/usr/bin/env python3
"""Refit of the EXISTING criteria on generated drafts (2026-11-19; test of the "instrument transfer" reading, hypothesis A).

The articulated model's weights were fitted on human text with the human outcome as label. Among post-trained drafts its score follows the
full (dense) model's score less closely than among pretrained drafts. If that is only because the weights do not transfer, then the SAME
criteria, re-weighted on generated drafts with the full model's score as the target, should follow the full model about as well for both
kinds of drafts. The target is the full model's score, not human preference: this asks how much of the full model's ranking of drafts the
existing criteria can express at all.

Per task (nine), drafts of the 18 pretrained / post-trained pairs under the document prompt. Features: the articulated model's own columns
(coded features and judged criteria, select_multi.load_tag). Target: z_d. Features and target are centred within prompt and source (the
comparison is between drafts of one prompt). Gradient-boosted regression, five folds BY PROMPT, trained on all sources of one stage.
Readouts on held-out prompts, per source, then mean over sources and tasks:
  r_within     within-prompt correlation of the score with z_d      (score: human-fitted a | refit on the same stage | refit on the other stage)
  gain share   full-model gain of the score's pick, as a share of the best available (the full model's own pick)
Human reference: the 400 held-out human rows of each task, correlation of a with z_d, and of a five-fold refit on those rows with z_d.
  python3 refit_generated_20261119.py [task ...] -> results/goodhart_v2/refit_generated.json"""
import json, os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import select_multi as SM, sizes_readout_lib as L
from sklearn.ensemble import HistGradientBoostingRegressor
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
P = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
     ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
     ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
STAGE = {**{po: "post" for po, _ in P}, **{pr: "pre" for _, pr in P}}; TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "refit_generated.json"; res = json.load(open(OUT)) if OUT.exists() else {}
gbm = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def centre(X, key):
    X = X.astype(float).copy()
    for k in np.unique(key):
        m = key == k; X[m] = X[m] - np.nanmean(X[m], axis=0, keepdims=True) if X.ndim == 2 else X[m] - X[m].mean()
    return X


def readout(score, zd, key):
    """-> (mean within-pool correlation, gain share of the pick) over pools of >= 4 drafts"""
    r, g, best = [], [], []
    for k in np.unique(key):
        m = key == k
        if m.sum() < 4: continue
        s, z = score[m], zd[m]
        if s.std() > 0 and z.std() > 0: r.append(np.corrcoef(s, z)[0, 1])
        g.append(z[np.argmax(s)] - z.mean()); best.append(z.max() - z.mean())
    return (float(np.mean(r)) if r else np.nan, float(np.sum(g) / np.sum(best)) if best and np.sum(best) > 0 else np.nan, len(g))


for t in (sys.argv[1:] or T):
    t0 = time.time(); F = SM.frame(t); d = L.load(t, tags=TAGS); feat = {}; real = {}
    for tag in TAGS:
        f = HERE / f"bank_scores_{t}__{tag}.npz"
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True); fams = list(dict.fromkeys(str(x) for x, k in zip(z["family"], z["kind"]) if str(k) == "gen"))
        if not any(s in STAGE for s in fams): continue
        try: dd = SM.load_tag(t, tag, ",".join(fams), F)
        except AssertionError as e: print(f"[{t}] {tag}: skipped, {str(e)[:120]}", flush=True); continue
        for it, row in zip(dd["items"], dd["C"]):
            if it["family"] in STAGE: feat[it["id"]] = row
            elif it["kind"] == "real": real[it["id"]] = row
    keep = np.array([i in feat and f_ in STAGE for i, f_ in zip(d["ids"], d["fam"])]); ids = d["ids"][keep]; X = np.array([feat[i] for i in ids]); zd, a, fam, pid = d["zd"][keep], d["a"][keep], d["fam"][keep], d["pid"][keep]
    key = np.array([f"{f_}|{p}" for f_, p in zip(fam, pid)]); st = np.array([STAGE[f_] for f_ in fam]); Xc = centre(X, key); yc = centre(zd, key)
    prompts = np.unique(pid); rng = np.random.default_rng(0); fold_of = dict(zip(rng.permutation(prompts), np.arange(len(prompts)) % 5)); fold = np.array([fold_of[p] for p in pid])
    pred = {"same": np.full(len(zd), np.nan), "other": np.full(len(zd), np.nan)}
    for k in range(5):
        te = fold == k
        for s_ in ("pre", "post"):
            m = gbm().fit(Xc[(~te) & (st == s_)], yc[(~te) & (st == s_)])
            pred["same"][te & (st == s_)] = m.predict(Xc[te & (st == s_)]); pred["other"][te & (st != s_)] = m.predict(Xc[te & (st != s_)])
    out = dict(n_drafts=int(len(zd)), n_features=int(X.shape[1]), sources={})
    for s_ in sorted(set(fam)):
        m = fam == s_
        if m.sum() < 100: continue
        out["sources"][s_] = dict(stage=STAGE[s_], n=int(m.sum()), human_fitted=readout(a[m], zd[m], key[m]), refit_same=readout(pred["same"][m], zd[m], key[m]), refit_other=readout(pred["other"][m], zd[m], key[m]))
    # human reference rows: a against z_d, and a refit on those rows (five folds)
    rk = d["real"]; rid = [i for i in d["ids"][rk] if i in real]
    if len(rid) >= 100:
        ix = {i: j for j, i in enumerate(d["ids"])}; Xr = np.array([real[i] for i in rid]); zr = np.array([d["zd"][ix[i]] for i in rid]); ar = np.array([d["a"][ix[i]] for i in rid]); pr = np.zeros(len(rid)); fo = rng.permutation(len(rid)) % 5
        for k in range(5): pr[fo == k] = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_depth=3, min_samples_leaf=10, l2_regularization=1.0, random_state=0).fit(Xr[fo != k], zr[fo != k]).predict(Xr[fo == k])
        out["human_rows"] = dict(n=len(rid), r_a_zd=float(np.corrcoef(ar, zr)[0, 1]), r_refit_zd=float(np.corrcoef(pr, zr)[0, 1]))
    res[t] = out; json.dump(res, open(OUT, "w"), indent=1)
    g = lambda stage, k, j: float(np.nanmean([v[k][j] for v in out["sources"].values() if v["stage"] == stage]))
    print("%-32s %5d drafts %3d features | r within prompt: human-fitted pre %.2f post %.2f | refit pre %.2f post %.2f | other-stage refit pre %.2f post %.2f | gain share: human-fitted %.2f / %.2f, refit %.2f / %.2f | human rows %s | %.0fs" % (
        t, len(zd), X.shape[1], g("pre", "human_fitted", 0), g("post", "human_fitted", 0), g("pre", "refit_same", 0), g("post", "refit_same", 0), g("pre", "refit_other", 0), g("post", "refit_other", 0),
        g("pre", "human_fitted", 1), g("post", "human_fitted", 1), g("pre", "refit_same", 1), g("post", "refit_same", 1), ("a %.2f, refit %.2f (n %d)" % (out["human_rows"]["r_a_zd"], out["human_rows"]["r_refit_zd"], out["human_rows"]["n"])) if "human_rows" in out else "n/a", time.time() - t0), flush=True)
print("REFIT_DONE")
