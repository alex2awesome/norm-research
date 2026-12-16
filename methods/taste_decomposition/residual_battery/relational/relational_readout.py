#!/usr/bin/env python3
"""Readout of the relational-criteria pilot (relational_build.py): does the articulated model gain when the judge reads each item next to
similar earlier items, on the frame and recipe of the corpus-memory ablation (corpus_memory_knn.py: GroupKFold(5) on the cell's groups,
HistGB 31 leaves / lr .06 / 400 iterations, seeds 0-2, per-fold median imputation)?
Arms: VA | VA + relational (similar earlier items) | VA + relational (no items shown) | VA + relational (random earlier items) | relational
(similar) alone. "share" = (arm - VA) / (full - VA), full = max(T, VAT) as in corpus_memory_knn.json. For jokes, also on the rows that have
a context (rows without a timestamp have none).
  python3 relational_readout.py [cell ...] -> results/residual_battery/relational_pilot.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import corpus_memory_knn as K  # noqa: E402
TD = HERE.parents[1]; OUT = TD / "results" / "residual_battery" / "relational_pilot.json"; KNN = json.load(open(TD / "results" / "residual_battery" / "corpus_memory_knn.json"))
res = json.load(open(OUT)) if OUT.exists() else {}
for cell in (sys.argv[1:] or ["hashtagwars_verdict", "peer_revealed", "jokes_community"]):
    f = HERE / f"scores_{cell}.jsonl"
    if not f.exists(): print(cell, "no scores"); continue
    T, y, groups, dense, VA = K.load(cell); n = len(y); nc = 6
    R = {c: np.full((n, nc), np.nan) for c in ("sim", "none", "rand")}; raw = {}
    for l in open(f):
        r = json.loads(l); _, row, k, cond = r["id"].split("|"); R[cond][int(row), int(k)] = np.nan if r["value"] is None else r["value"]; raw[r["raw"].strip()[:4]] = raw.get(r["raw"].strip()[:4], 0) + 1
    has = np.isfinite(R["sim"]).any(1)
    out = {"n": int(n), "n_with_context": int(has.sum()), "answers": dict(sorted(raw.items(), key=lambda x: -x[1])[:6]),
           "na_rate": {c: float(np.isnan(R[c]).mean()) for c in R}, "T": KNN[cell]["T_auc"], "VAT": KNN[cell]["VAT"], "full": KNN[cell]["full"], "VA+kNN": KNN[cell]["VA+kNN"]}
    for lab, rows in (("all rows", np.ones(n, bool)), ("rows with context", has)):
        if lab == "rows with context" and has.all(): continue
        idx = np.flatnonzero(rows); yy, gg, VV = y[idx], groups[idx], VA[idx]; folds = list(GroupKFold(n_splits=5).split(np.zeros(len(yy)), yy, gg))
        arms = {"VA": VV, "VA+rel(similar)": np.column_stack([VV, R["sim"][idx]]), "VA+rel(none)": np.column_stack([VV, R["none"][idx]]),
                "VA+rel(random)": np.column_stack([VV, R["rand"][idx]]), "rel(similar) alone": R["sim"][idx], "rel(none) alone": R["none"][idx]}
        e = {}
        for nm, M in arms.items():
            M = M if M.ndim == 2 else M[:, None]
            e[nm] = float(np.mean([roc_auc_score(yy, K.fit_oof([(M[tr], M[te]) for tr, te in folds], yy, folds, s)) for s in K.SEEDS]))
        e["T on these rows"] = float(roc_auc_score(yy, dense[idx])); gap = max(out["full"], e["T on these rows"]) - e["VA"]
        e["share closed"] = {nm: float((e[nm] - e["VA"]) / gap) for nm in ("VA+rel(similar)", "VA+rel(none)", "VA+rel(random)")} if gap > .005 else None
        out[lab] = e
    res[cell] = out; json.dump(res, open(OUT, "w"), indent=1)
    print(f"\n=== {cell}: n {n}, with context {has.sum()}; NA rate sim/none/rand " + " / ".join("%.2f" % out["na_rate"][c] for c in ("sim", "none", "rand")) + f"; full {out['full']:.3f}, VA+kNN {out['VA+kNN']:.3f}")
    for lab in ("all rows", "rows with context"):
        if lab in out: e = out[lab]; print(f"  {lab}: " + "  ".join(f"{k} {v:.3f}" for k, v in e.items() if isinstance(v, float)) + ("  | share closed: " + ", ".join(f"{k.split('(')[1][:-1]} {v:+.2f}" for k, v in e["share closed"].items()) if e["share closed"] else ""))
print("wrote", OUT)
