#!/usr/bin/env python3
"""Planted rules of graded complexity, articulated model only (2026-12-14). CPU only.

Question (2026-12-14): as the planted rule grows more complex, does the instrument still read J(VA) = J(VAT)? The trained
control (planted_control_worker_v2_20261214.sh) answers it with the full model on a few rules. This script covers a wider grid for
the articulated model alone. Since no model can beat the rule's own score, ceiling - VA is an upper bound on any gap the instrument
could report for that rule, and the grid shows how the bound moves with complexity and with the number of rows.

Rules (planted_control_stage_all_20261214.rules, the same labels as the trained control where the names coincide), two draws each:
  breadth   linear rules over K criteria:                     linear_k{4, 8, 16, 32, 64}
  order     pure interactions of order D over K / D terms:    inter{2, 3, 4, 6}_k{...} with 4, 8 and 16 terms
Rows: the articulated model of record (grouped five folds, head seed 0, all columns) fitted on a share of each fold's training
groups (--fracs, default 0.25, 0.5, 1) and read on the fold's held-out rows.

    python3 -O planted_complexity_cpu_20261214.py --task bbc_mostread [--workers 3]   -> planted_complexity_cpu_20261214.json
"""
import argparse, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mv_common_20261213 as C
import planted_control_stage_all_20261214 as ST

OUT = C.OUT / "planted_complexity_cpu_20261214.json"
G = {}


def names(n_crit):
    out = [f"linear_k{k}_d{r}" for k in (4, 8, 16, 32, 64) if k <= n_crit for r in (0, 1)]
    out += [f"inter{D}_k{D * m}_d{r}" for D in (2, 3, 4, 6) for m in (4, 8, 16) if D * m <= n_crit for r in (0, 1)]
    return out


def setup(task):
    if task in G: return G[task]
    from sklearn.metrics import roc_auc_score
    d = ST.frame(task); bank, y, groups, fam, nV = d["bank"], d["y"], d["groups"], d["family"], d["nV"]; n, p = bank.shape
    fin = np.isfinite(bank); crit = [j for j in range(nV, p) if fin[:, j].mean() >= .5 and np.nanstd(bank[:, j]) > 1e-9]
    med = np.nanmedian(bank, axis=0); Z = np.where(fin, bank, med); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    meta = json.load(open(C.OUT / "planted_control" / task / "stage_meta.json"))          # the staged target, so labels match the trained control
    G[task] = dict(bank=bank, y=y, groups=groups, fam=fam, Z=Z, crit=crit, target=meta["target_auc"], share=float(y.mean())); return G[task]


def fit_frac(bank, y, groups, family, frac, task, seed=0):
    """mv_common.fit_va_oof with each fold's training groups cut to a share (hash order of the group id)"""
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    L1 = sys.modules["l1_mirror"]; capagg = sys.modules["capagg_taste_decomp"]
    Xr = capagg.clean_cols(bank)[0] if family == "clean_once" else bank
    folds = L1.outer_folds(len(y), groups, n_splits=5); oof = np.zeros(len(y)); ntr = []
    for tr, te in folds:
        if frac < 1:
            ug = sorted(np.unique(groups[tr]), key=lambda g: hashlib.sha256(f"frac|{task}|{g}".encode()).hexdigest()); keep = set(ug[:max(2, int(round(frac * len(ug))))])
            tr = np.array([i for i in tr if groups[i] in keep])
            if len(keep) < 5: tr = np.array(sorted(tr, key=lambda i: hashlib.sha256(f"fracrow|{task}|{i}".encode()).hexdigest())[:int(round(frac * len(tr)))]) if False else tr
        ntr.append(len(tr))
        if family == "impute_perfold":
            imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True); Xtr = imp.fit_transform(Xr[tr]); Xte = imp.transform(Xr[te])
        else:
            Xtr, Xte = Xr[tr], Xr[te]
        gtr = groups[tr]; inner = list(GroupKFold(n_splits=min(L1.N_INNER, len(np.unique(gtr)))).split(np.zeros(len(tr)), groups=gtr)); sc = []
        for params in L1.GRID:
            au = []
            for itr, ite in inner:
                if len(np.unique(y[tr][ite])) < 2 or len(np.unique(y[tr][itr])) < 2: continue
                m = L1._fit_gbm(params, seed); m.fit(Xtr[itr], y[tr][itr]); au.append(roc_auc_score(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1]))
            sc.append(float(np.mean(au)) if au else 0.5)
        m = L1._fit_gbm(L1.GRID[int(np.argmax(sc))], seed); m.fit(Xtr, y[tr]); oof[te] = m.predict_proba(Xte)[:, 1]
    return oof, float(np.mean(ntr))


def one(arg):
    task, name, fracs = arg; t0 = time.time()
    from sklearn.metrics import roc_auc_score
    g = setup(task); v = ST.rules(task, g["Z"], g["crit"], g["target"], g["share"], {name})[name]; rows = []
    for f in fracs:
        oof, ntr = fit_frac(g["bank"], v["y"], g["groups"], g["fam"], f, task)
        rows.append(dict(name=name, family=v["family"], order=int(v["order"]), k=int(v["k"]), terms=int(v["k"] // v["order"]), draw=int(name.rsplit("_d", 1)[1]), frac=f, n_train=round(ntr),
                         ceiling=round(v["ceiling"], 4), ceiling_short=bool(v["ceiling"] < g["target"] - .01), va=round(float(roc_auc_score(v["y"], oof)), 4)))
        rows[-1]["bound"] = round(rows[-1]["ceiling"] - rows[-1]["va"], 4)
    return task, name, rows, round(time.time() - t0)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--fracs", default="0.25,0.5,1"); a = ap.parse_args()
    fr = [float(x) for x in a.fracs.split(",")]; g = setup(a.task); res = json.load(open(OUT)) if OUT.exists() else {}; T = res.setdefault(a.task, dict(target=g["target"], n_rows=len(g["y"]), n_criteria=len(g["crit"]), rows=[]))
    done = {(r["name"], r["frac"]) for r in T["rows"]}; todo = [(a.task, nm, [f for f in fr if (nm, f) not in done]) for nm in names(len(g["crit"]))]; todo = [t for t in todo if t[2]]
    print(time.strftime("%H:%M:%S"), a.task, len(todo), "rules to fit", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, name, rows, sec in ex.map(one, todo):
            T["rows"] += rows; json.dump(res, open(OUT, "w"), indent=1)
            print(time.strftime("%H:%M:%S"), "%-18s" % name, " | ".join("rows x%.2f: VA %.3f (ceiling %.3f, bound %+.3f)" % (r["frac"], r["va"], r["ceiling"], r["bound"]) for r in rows), f"{sec} s", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
