#!/usr/bin/env python3
"""H4 v3 — STRATIFIED readout (2026-09-09). The v2 'mixture' effects were
computed on POOLED AUC, which credits between-subfield base rates (agency
response rate .39-.89; prompt-tag upvote rate .07-.57) that both T and a
subfield-aware bank can exploit. The canonical readout is within-subfield:
size-weighted AUC inside each subfield stratum. Reports pooled and
within-subfield AUC for T, bank, bank+subfield one-hot, plus the gap under
each readout. Reuses v2 subfield loaders. CPU."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
HERE = Path(__file__).resolve().parent
V2 = importlib.util.spec_from_file_location("h4v2", HERE / "h4_subfield_v2.py"); M = importlib.util.module_from_spec(V2); sys.modules["h4v2"] = M; V2.loader.exec_module(M)
F2 = M.F2

def strat_auc(y, p, sub):
    num = den = 0.0
    for l in set(sub):
        m = sub == l
        if m.sum() < 20 or y[m].min() == y[m].max(): continue
        num += m.sum() * roc_auc_score(y[m], p[m]); den += m.sum()
    return num / den if den else float("nan")

out = {}
for cell in sys.argv[1:] or ["cw_community", "nc_responded", "nc_outcome", "nc_agree", "peer_verdict", "peer_curation", "peer_revealed", "press_verdict"]:
    try:
        meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
        a = F2.F2C.ADAPTERS[cell](); bank, _n, _j = F2.align(cell, a, ids_E, y, groups)
        y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups]); T = np.asarray(dense, float)
        Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
        _t, sub, src = M.load_texts_and_subfield(cell, ids_E)
        S, levels, subc = M.onehot(sub)
        gkf = list(GroupKFold(5).split(Bf, y, groups))
        def oof(X):
            o = np.zeros(len(y))
            for tr, te in gkf:
                ps = []
                for s in (0, 1, 2):
                    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=.06, max_leaf_nodes=15, random_state=s).fit(X[tr], y[tr]); ps.append(m.predict_proba(X[te])[:, 1])
                o[te] = np.mean(ps, axis=0)
            return o
        oa, ob = oof(Bf), oof(np.column_stack([Bf, S]))
        rates = [float(y[subc == l].mean()) for l in levels]
        r = dict(cell=cell, n=int(len(y)), n_levels=len(levels), rate_range=[min(rates), max(rates)],
                 pooled=dict(T=float(roc_auc_score(y, T)), bank=float(roc_auc_score(y, oa)), bank_sub=float(roc_auc_score(y, ob))),
                 within=dict(T=strat_auc(y, T, subc), bank=strat_auc(y, oa, subc), bank_sub=strat_auc(y, ob, subc)))
        r["gap_pooled"] = r["pooled"]["T"] - r["pooled"]["bank"]; r["gap_within"] = r["within"]["T"] - r["within"]["bank"]
        r["mixture_share_within"] = (r["within"]["bank_sub"] - r["within"]["bank"]) / r["gap_within"] if r["gap_within"] > .005 else None
        out[cell] = r
        print(f"[{cell}] rates {min(rates):.2f}-{max(rates):.2f} | pooled T {r['pooled']['T']:.3f} bank {r['pooled']['bank']:.3f} +sub {r['pooled']['bank_sub']:.3f} gap {r['gap_pooled']:+.3f} | WITHIN T {r['within']['T']:.3f} bank {r['within']['bank']:.3f} +sub {r['within']['bank_sub']:.3f} gap {r['gap_within']:+.3f}", flush=True)
    except Exception as e:
        print(f"[{cell}] FAILED {type(e).__name__}: {e}", flush=True)
json.dump(out, open(HERE.parent / "results/h4v3_stratified.json", "w"), indent=1)
print("H4V3_DONE")
