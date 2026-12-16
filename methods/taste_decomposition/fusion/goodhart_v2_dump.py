#!/usr/bin/env python3
"""Goodhart v2, step 1: per-item held-out scores for every task with a fusion frame.

Per task: y, groups, ids, T (dense), and grouped-OOF scores of the full-bank
articulated model VA and the fused model VAT, each the MEAN over GBM seeds 0,1,2
(the paper's convention for AUC; here applied per row).  Output:
results/goodhart_v2/<task>.npz + .meta.json (AUCs).
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "goodhart_v2"
spec = importlib.util.spec_from_file_location("r1_v2", str(HERE / "rung1_selection_regret.py"))
R1 = importlib.util.module_from_spec(spec); sys.modules["r1_v2"] = R1; spec.loader.exec_module(R1)
F2 = R1.F2

def run(cell):
    t0 = time.time()
    try:
        meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    except FileNotFoundError:                      # no untrained-prior file; not needed here
        zz = np.load(F2.ROWS / f"{cell}.npz", allow_pickle=True)
        meta = json.loads((F2.ROWS / f"{cell}.meta.json").read_text())
        ids_E = [str(i) for i in zz["ids"]]; y = zz["y"].astype(int)
        groups = np.array([str(g) for g in zz["groups"]], dtype=object); dense = zz["dense"].astype(float)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _n, _j = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y); t = np.asarray(dense, float)
    va, vat, aucs = [], [], []
    for s in (0, 1, 2):
        r = F2.fit_arm(meta["family"], bank, dense, y, groups, gbm_seeds=(s,))
        va.append(r["_oof_VA_nl0"]); vat.append(r["_oof_VAT_nl0"])
        aucs.append((r["VA_nl_seeds"][0], r["VAT_nl_seeds"][0]))
    VA, VAT = np.mean(va, 0), np.mean(vat, 0)
    np.savez_compressed(OUT / f"{cell}.npz", y=y, groups=np.asarray(groups).astype(str),
                        ids=np.asarray(ids_E).astype(str), T=t, VA=VA, VAT=VAT)
    m = dict(cell=cell, n=int(len(y)), n_groups=int(len(set(map(str, groups)))), p=int(bank.shape[1]),
             base=float(y.mean()), auc_T=float(roc_auc_score(y, t)), auc_VA=float(roc_auc_score(y, VA)),
             auc_VAT=float(roc_auc_score(y, VAT)), seed_aucs=aucs, group_column=meta.get("group_column"),
             sec=time.time() - t0)
    (OUT / f"{cell}.meta.json").write_text(json.dumps(m, indent=1)); print(json.dumps(m), flush=True)

if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        print(" ".join(F2.F2C.ADAPTERS)); sys.exit()
    for c in sys.argv[1:]:
        try: run(c)
        except Exception as e: print(f"[{c}] FAILED {type(e).__name__}: {e}", flush=True)
