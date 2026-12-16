#!/usr/bin/env python3
"""Bootstrap draws of the Figure-3 shares for the NON-closure tasks whose out-of-fold V and
VA vectors exist (results/<task>_va_oof.npz: ids, y, groups, V_nl, A_nl, VA_nl) but whose
full-model (T / VAT) out-of-fold vector is not on the same frame here. The draws resample
groups and recompute V and VA; the denominator (best full instrument) is held at the quoted
master-table value, so these clouds carry the numerators' sampling spread only. They are
marked `numerator_only` in the output and the figure caption says so.
Output: results/fig3_boot/<task>.json (same schema as fig3_boot_closure.py)."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; RES = HERE / "results"; OUT = RES / "fig3_boot_B3000"; OUT.mkdir(exist_ok=True)
B = 3000
# task -> (oof file stem, quoted best full-instrument AUC from tab:master-results, quoted A_best)
TASKS = {"kindle_scout": ("kindle_scout", .792, .744), "jokes_removal_v2": ("jokes_removal_v2", .923, .904),
         "so_accepted": ("so_accepted", .764, .733), "so_bounty": ("so_bounty", .811, .787), "mathse_bounty": ("mathse_bounty", .738, .714),
         "chandra_cw_v2": ("chandra_cw_v2", .889, .606), "chandra_humor_v2": ("chandra_humor_v2", .816, .714)}
for task, (stem, best, a_q) in TASKS.items():
    z = np.load(RES / f"{stem}_va_oof.npz", allow_pickle=True); y = np.asarray(z["y"]).astype(int); g = np.asarray([str(s) for s in z["groups"]])
    V, VA = np.asarray(z["V_nl"], float), np.asarray(z["VA_nl"], float)
    point = dict(V=roc_auc_score(y, V), VA=roc_auc_score(y, VA), best=best)
    rng = np.random.default_rng(0); ug = np.unique(g); gidx = {u: np.where(g == u)[0] for u in ug}; draws = []
    for _ in range(B):
        idx = np.concatenate([gidx[u] for u in rng.choice(ug, size=len(ug), replace=True)]); yb = y[idx]
        if yb.min() == yb.max():
            continue
        v, va = roc_auc_score(yb, V[idx]), roc_auc_score(yb, VA[idx]); den = max(best, va) - .5
        draws.append(dict(V=v, VA=va, T=best, VAT=best, artic_share=100 * (va - .5) / den, verif_share=100 * (v - .5) / den))
    out = dict(cell=task, n=int(len(y)), n_groups=int(len(ug)), B=len(draws), numerator_only=True, point=point,
               point_shares=dict(artic=100 * (point["VA"] - .5) / (max(best, point["VA"]) - .5), verif=100 * (point["V"] - .5) / (max(best, point["VA"]) - .5)), draws=draws)
    json.dump(out, open(OUT / f"{task}.json", "w"))
    print(f"[{task}] n={len(y)} groups={len(ug)} point V {point['V']:.3f} VA {point['VA']:.3f} (quoted A_best {a_q}) best {best} | shares artic {out['point_shares']['artic']:.1f} verif {out['point_shares']['verif']:.1f} | sd artic {np.std([d['artic_share'] for d in draws]):.1f} verif {np.std([d['verif_share'] for d in draws]):.1f}", flush=True)
print("FIG3_BOOT_OOF_DONE")
