#!/usr/bin/env python3
"""Do criteria mined on generated drafts raise the share of the full model's ranking that criteria can express? (see README.md)

Per task: document-prompt drafts of the eight sources (four pretrained / post-trained pairs). Target: the full model's score z_d, centred
within prompt and source, like the features. The weights are fitted on the prompts of folds 0-2 (the folds the proposer saw pairs from)
and every number below is read on the prompts of folds 3-4, which neither the proposer nor the fit has seen.
  feature sets   existing (the articulated model's columns) | existing + new criteria of rounds 1..r | new criteria only
  references     human-fitted articulated score a (no refit)
  readouts       mean within-prompt correlation with z_d; share of the best available full-model gain obtained by the score's pick;
                 by stage of the generator (pretrained, post-trained)
  human rows     correlation of each new criterion with the tacit value tau of the 400 held-out human rows (is what was mined on
                 generated text also something the full model values in human text beyond the existing criteria?)
Also writes round<r>/pred_<task>.json: cross-fitted prediction of the largest feature set for drafts of folds 0-2 (pairs of the next round).
  python3 mined_on_generated/eval_new_criteria.py <last round> [task ...] -> results/goodhart_v2/mined_on_generated_eval.json"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
MG = Path(__file__).resolve().parent; HERE = MG.parent; sys.path.insert(0, str(HERE)); os.chdir(HERE)
import select_multi as SM, sizes_readout_lib as L
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
PAIRS = [("llama8bi__doc", "llama8b_base__doc"), ("qwen14b__doc", "qwen14b_base__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
STAGE = {**{po: "post" for po, _ in PAIRS}, **{pr: "pre" for _, pr in PAIRS}}; TAGS = tuple(f"ptx{i}" for i in range(1, 27)) + ("ptx7h",)
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:12], 16); fold = lambda pool: h(f"mined-on-generated|{pool}") % 5
RMAX = int(sys.argv[1]); OUT = HERE.parent.parent / "results" / "goodhart_v2" / "mined_on_generated_eval.json"; res = json.load(open(OUT)) if OUT.exists() else {}
gbm = lambda seed=0: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, random_state=seed)


def centre(X, key):
    X = X.astype(float).copy()
    for k in np.unique(key):
        m = key == k
        if X.ndim == 2:
            with np.errstate(all="ignore"): mu = np.nanmean(X[m], axis=0, keepdims=True)
            X[m] = X[m] - np.where(np.isfinite(mu), mu, 0)
        else: X[m] = X[m] - X[m].mean()
    return X


def readout(score, zd, key):
    r, g, best = [], [], []
    for k in np.unique(key):
        m = key == k
        if m.sum() < 4: continue
        s, z = score[m], zd[m]
        if s.std() > 0 and z.std() > 0: r.append(np.corrcoef(s, z)[0, 1])
        g.append(z[np.argmax(s)] - z.mean()); best.append(z.max() - z.mean())
    return [float(np.mean(r)) if r else None, float(np.sum(g) / np.sum(best)) if best and np.sum(best) > 0 else None, len(g)]


for t in (sys.argv[2:] or T):
    rounds = [r for r in range(1, RMAX + 1) if (MG / f"round{r}" / f"scores_{t}.npz").exists()]
    if not rounds: print(t, "no scores yet"); continue
    t0 = time.time(); F = SM.frame(t); d = L.load(t, tags=TAGS); feat = {}
    for tag in TAGS:
        f = HERE / f"bank_scores_{t}__{tag}.npz"
        if not f.exists(): continue
        z = np.load(f, allow_pickle=True); fams = list(dict.fromkeys(str(x) for x, k in zip(z["family"], z["kind"]) if str(k) == "gen"))
        if not any(s in STAGE for s in fams): continue
        try: dd = SM.load_tag(t, tag, ",".join(fams), F)
        except AssertionError as e: print(f"[{t}] {tag}: skipped, {str(e)[:100]}", flush=True); continue
        for it, row in zip(dd["items"], dd["C"]):
            if it["family"] in STAGE: feat[it["id"]] = row
    new, names, hum = {}, [], {}                                     # id -> list of per-round rows
    for r in rounds:
        z = np.load(MG / f"round{r}" / f"scores_{t}.npz", allow_pickle=True); X = np.asarray(z["X_new"], float); names += [f"r{r}:{n}" for n in z["names"]]
        for i, k, row in zip(z["ids"], z["kind"], X): (hum if str(k) == "real" else new).setdefault(str(i), {})[r] = row
    keep = np.array([i in feat and i in new and all(r in new[i] for r in rounds) for i in d["ids"]]); ids = d["ids"][keep]; zd, a, fam, pid = d["zd"][keep], d["a"][keep], d["fam"][keep], d["pid"][keep]
    XE = np.array([feat[i] for i in ids]); XN = {r: np.array([new[i][r] for i in ids]) for r in rounds}; key = np.array([f"{f_}|{p}" for f_, p in zip(fam, pid)]); st = np.array([STAGE[f_] for f_ in fam])
    fo = np.array([fold(p) for p in pid]); tr, te = fo <= 2, fo >= 3; yc = centre(zd, key)
    sets = {"existing": XE}
    for j, r in enumerate(rounds): sets[f"existing + new r1..{r}"] = np.column_stack([XE] + [XN[q] for q in rounds[:j + 1]])
    sets["new only"] = np.column_stack([XN[q] for q in rounds])
    out = dict(n_drafts=int(keep.sum()), n_train=int(tr.sum()), n_test=int(te.sum()), n_existing=int(XE.shape[1]), n_new={r: int(XN[r].shape[1]) for r in rounds}, sets={})
    for stg in ("pre", "post", "all"):
        m = te & ((st == stg) if stg != "all" else True); out["sets"].setdefault("human-fitted a", {})[stg] = readout(a[m], zd[m], key[m])
    sets["a + new r1..%d" % rounds[-1]] = np.column_stack([a[:, None]] + [XN[q] for q in rounds])
    for nm, X in sets.items():
        Xc = centre(X, key)
        for model in ("gbm", "ridge"):
            if model == "gbm":
                if nm.startswith("a + new"): continue
                pred = np.mean([gbm(s).fit(Xc[tr], yc[tr]).predict(Xc[te]) for s in (0, 1, 2)], axis=0)
            else:   # linear: NA (after centring) -> 0, standardised on the training rows
                Z = np.where(np.isfinite(Xc), Xc, 0.); sd = Z[tr].std(0); Z = Z / np.where(sd > 0, sd, 1)
                pred = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Z[tr], yc[tr]).predict(Z[te])
            for stg in ("pre", "post", "all"):
                m = (st[te] == stg) if stg != "all" else np.ones(te.sum(), bool); out["sets"].setdefault(f"{nm} [{model}]", {})[stg] = readout(pred[m], zd[te][m], key[te][m])
    # prediction for the mining folds, cross-fitted over those folds, for the next round's pairs (unit s.d.)
    Xc = centre(list(sets.values())[len(rounds)], key); pm = np.full(len(zd), np.nan)
    for k in (0, 1, 2):
        mm = fo == k; pm[mm] = gbm().fit(Xc[tr & ~mm], yc[tr & ~mm]).predict(Xc[mm])
    json.dump({str(i): float(v / np.nanstd(pm)) for i, v in zip(ids, pm) if np.isfinite(v)}, open(MG / f"round{rounds[-1]}" / f"pred_{t}.json", "w"))
    # human reference rows: each new criterion against the tacit value of human text
    ix = {str(i): j for j, i in enumerate(d["ids"])}; hr = [i for i in hum if i in ix and all(r in hum[i] for r in rounds)]
    if len(hr) >= 100:
        H = np.array([np.concatenate([hum[i][r] for r in rounds]) for i in hr]); tau_h = np.array([d["tau"][ix[i]] for i in hr]); zd_h = np.array([d["zd"][ix[i]] for i in hr]); cr = []
        for j in range(H.shape[1]):
            v = H[:, j]; ok = np.isfinite(v)
            cr.append(dict(name=names[j], n=int(ok.sum()), r_tau=float(np.corrcoef(v[ok], tau_h[ok])[0, 1]) if ok.sum() > 30 and np.std(v[ok]) > 0 else None, r_zd=float(np.corrcoef(v[ok], zd_h[ok])[0, 1]) if ok.sum() > 30 and np.std(v[ok]) > 0 else None))
        out["human_rows"] = dict(n=len(hr), criteria=cr)
    res[t] = out; json.dump(res, open(OUT, "w"), indent=1)
    s_ = out["sets"]; fmt = lambda nm: "%s %.2f/%.2f" % (nm.replace("existing + new ", "+").replace("human-fitted a", "a"), s_[nm]["pre"][0] or 0, s_[nm]["post"][0] or 0)
    rt = [c["r_tau"] for c in out.get("human_rows", {}).get("criteria", []) if c["r_tau"] is not None]
    print("%-30s train %4d test %4d | r within prompt, pretrained/post-trained: %s | new criteria vs human tacit value: mean r %+.2f, %d of %d above +.10 | %.0fs" % (
        t, tr.sum(), te.sum(), "; ".join(fmt(nm) for nm in s_), np.mean(rt) if rt else np.nan, sum(x > .10 for x in rt), len(rt), time.time() - t0), flush=True)
print("MG_EVAL_DONE ->", OUT)
