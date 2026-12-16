#!/usr/bin/env python3
"""Stated-criteria experiment (2026-11-19): which criteria of a task's articulated model are stated in the prompt.

Per task: the human rows of the task (frame E of select_multi.py) and the articulated model's features. One gradient-boosted model of
the same kind as the articulated model (first grid setting, seed 0) is fitted on all rows; a criterion's weight is its permutation
importance for that model's score (mean absolute change of the predicted probability when the column is shuffled, 5 repeats). Only
judged criteria count (not the coded features of the V block). A criterion is stated only if a higher value goes with a higher model
score (Spearman of the column with the model's out-of-fold score among human rows > 0) and with the label (univariate AUC > .5);
the five with the largest weight are kept.
  python3 build_stated_criteria_20261119.py -> stated_criteria/stated_criteria.json  (task -> list of dict(col, name, text, weight, rho, auc))
"""
import json, sys, os, re
import numpy as np
from pathlib import Path
from scipy import stats
HERE = Path(__file__).resolve().parent; os.chdir(HERE)
import select_multi as SM, score_bank_ext as SB
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
OUT = HERE / "stated_criteria"; OUT.mkdir(exist_ok=True); res = {}
for t in TASKS:
    F = SM.frame(t); L1 = sys.modules["l1_mirror"]; bank, y = F["bank"], F["y"]
    # column names: the candidate matrix of any scored tag has the same blocks; take the names from the scorer's spec and a score file
    z = np.load(next(iter(sorted(HERE.glob(f"bank_scores_{'so_accepted_baseonly' if t == 'so_accepted' else t}__ptx3*.npz")))), allow_pickle=True)
    sp = SB.spec("so_accepted_baseonly" if t == "so_accepted" else t); bn = [str(n) for n in z["base_names"]]; mcols = [str(c) for c in z["mined_cols"]]
    if F["second"] and F["fr"].get("a_names"): bn = list(F["fr"]["a_names"])
    rounds = list(dict.fromkeys(c.split(":")[0] for c in mcols)); mord = [c for r in rounds for c in mcols if c.startswith(r + ":")]
    nV = bank.shape[1] - len(bn) - len(mord); assert nV >= 0, (t, bank.shape, len(bn), len(mord))
    names = [f"V{i}" for i in range(nV)] + [f"base:{n}" for n in bn] + [f"mined:{c}" for c in mord]
    bdef = {}
    for b in sp["base"]:
        for k in ("id", "rubric_id", "name"):
            if b.get(k) is not None: bdef[str(b[k])] = b
    mdef = {m["col"]: m for m in sp["mined"]}
    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(bank) if np.isnan(bank).any() else bank
    assert X.shape[1] == bank.shape[1]
    m = L1._fit_gbm(L1.GRID[0], 0); m.fit(X, y); p0 = m.predict_proba(X)[:, 1]; rng = np.random.default_rng(0); imp = np.zeros(X.shape[1])
    for j in range(nV, X.shape[1]):
        d = []
        for _ in range(5):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j]); d.append(np.abs(m.predict_proba(Xp)[:, 1] - p0).mean())
        imp[j] = np.mean(d)
    rows = []
    for j in np.argsort(-imp):
        if j < nV or imp[j] <= 0: continue
        col = X[:, j]
        if np.std(col) == 0: continue
        rho = float(stats.spearmanr(col, p0)[0]); auc = float(roc_auc_score(y, col)); nm = names[j]
        if nm.startswith("base:"):
            b = bdef.get(nm[5:]);
            if b is None: print("  no definition for", nm); continue
            name, text = b["name"], (b.get("description") or b.get("instruction") or "")
        else:
            d_ = mdef.get(nm[6:])
            if d_ is None: print("  no definition for", nm); continue
            name, text = d_["name"], d_["instruction"]
        text = re.sub(r"^\s*<=\s*\d+ words\s*\|\s*DESCRIPTION:\s*", "", " ".join(str(text).split())); name = name.strip().capitalize() if name.isupper() else name.strip()
        ctx = bool(re.search(r"FOCAL|context headlines|other headlines|page neighbours|rest of the page", name + " " + text))
        rows.append(dict(col=nm, name=name, text=text, weight=float(imp[j]), rho=rho, auc=auc, positive=bool(rho > 0 and auc > 0.5), needs_page_context=ctx))
    top = [r for r in rows if r["positive"] and not r["needs_page_context"]][:5]; res[t] = dict(n_features=int(X.shape[1]), n_V=int(nV), n_criteria=len(rows), n_positive=sum(r["positive"] for r in rows), stated=top, ranked=rows[:15])
    print(f"\n=== {t}: {X.shape[1]} features ({nV} coded, {len(rows)} criteria with weight > 0, {res[t]['n_positive']} positive); in-sample AUC {roc_auc_score(y, p0):.3f}")
    for r in (rows[:6] if len(top) == 5 and t not in ("peer_bestpaper",) else [r for r in rows if r["positive"]][:9]): print("  %s %-7.4f rho %+.2f auc %.2f  %-55s | %s" % ("*" if r in top else " ", r["weight"], r["rho"], r["auc"], r["name"][:55], r["text"][:110]))
json.dump(res, open(OUT / "stated_criteria.json", "w"), indent=1); print("\nwrote", OUT / "stated_criteria.json")
