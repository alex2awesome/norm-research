#!/usr/bin/env python3
"""H4 subfield-mixture test (prereg 2026-09-08, notes rung12 design doc).

Arms per cell, same E-frame / GroupKFold-5 / 3-seed GBM as F2:
  (a) bank only (pooled VA — should replicate the ledger)
  (b) bank + subfield one-hot
  (c) bank + subfield one-hot + top-8 criteria x subfield interactions
Mixture share = ((c)-(a)) / (T-(a)), group-bootstrap CI.

Cells: nc_responded / nc_outcome / nc_agree with subfield = AGENCY.
CPU. Usage: python3 h4_subfield_mixture.py [--cell C ...]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
NC = HERE.parent / "closure/nc_responded"


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m


F2 = _mod(HERE / "f2_deconf.py", "f2_deconf_h4")


def agency_for_cell(cell, ids_E):
    """Subfield labels for the nc cells: agency, via the responded lib's
    population (doc_id -> agency covers all three cells' doc universes)."""
    L = _mod(NC / "nc_closure_lib.py", "ncl_h4")
    pop = L.load_population()
    amap = dict(zip([str(i) for i in pop["doc_id"]],
                    [str(x) for x in pop["agency"]]))
    missing = [i for i in ids_E if str(i) not in amap]
    if missing:
        return None, f"{len(missing)} E ids missing from agency map"
    return np.array([amap[str(i)] for i in ids_E], dtype=object), None


def run_cell(cell, n_boot=500, seed=0):
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _nuis, _join = F2.align(cell, a, ids_E, y, groups)
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    sub, err = agency_for_cell(cell, ids_E)
    if err:
        print(f"[{cell}] SKIP: {err}", flush=True)
        return
    levels = sorted(set(sub))
    counts = {l: int((sub == l).sum()) for l in levels}
    # collapse rare agencies (<40 rows) into OTHER to bound dimensionality
    sub = np.array([s if counts[s] >= 40 else "OTHER" for s in sub], dtype=object)
    levels = sorted(set(sub))
    S = np.column_stack([(sub == l).astype(float) for l in levels])
    print(f"[{cell}] n={len(y)} subfields={len(levels)} "
          f"(collapsed from {len(counts)})", flush=True)

    Bf = np.nan_to_num(bank, nan=np.nanmedian(bank))
    T = np.asarray(dense, float)
    auc_T = float(roc_auc_score(y, T))

    # top-8 criteria by univariate |AUC-.5| on the full frame (bank is
    # certified/frozen; this selection reuses only bank-internal info)
    uni = np.array([abs(roc_auc_score(y, Bf[:, j]) - .5)
                    for j in range(Bf.shape[1])])
    top8 = np.argsort(-uni)[:8]
    inter = np.column_stack([Bf[:, j:j + 1] * S for j in top8])

    arms = {"a_bank": Bf,
            "b_bank_sub": np.column_stack([Bf, S]),
            "c_bank_sub_inter": np.column_stack([Bf, S, inter])}
    gkf = list(GroupKFold(5).split(Bf, y, groups))

    def oof(Xm):
        o = np.zeros(len(y))
        for tr, te in gkf:
            ps = []
            for s in (0, 1, 2):
                m = HistGradientBoostingClassifier(
                    max_iter=300, learning_rate=.06, max_leaf_nodes=15,
                    random_state=s)
                m.fit(Xm[tr], y[tr])
                ps.append(m.predict_proba(Xm[te])[:, 1])
            o[te] = np.mean(ps, axis=0)
        return o

    oofs = {k: oof(X) for k, X in arms.items()}
    aucs = {k: float(roc_auc_score(y, o)) for k, o in oofs.items()}
    for k, v in aucs.items():
        print(f"  {k}: {v:.4f}", flush=True)
    gap_a = auc_T - aucs["a_bank"]
    share = (aucs["c_bank_sub_inter"] - aucs["a_bank"]) / gap_a if gap_a > 0 else None

    # group bootstrap over dockets for (c)-(a) and the share
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    gidx = {g: np.flatnonzero(groups == g) for g in uniq}
    deltas, shares = [], []
    for _ in range(n_boot):
        gs = rng.choice(uniq, len(uniq), replace=True)
        ix = np.concatenate([gidx[g] for g in gs])
        if y[ix].min() == y[ix].max():
            continue
        aa = roc_auc_score(y[ix], oofs["a_bank"][ix])
        cc = roc_auc_score(y[ix], oofs["c_bank_sub_inter"][ix])
        tt = roc_auc_score(y[ix], T[ix])
        deltas.append(cc - aa)
        if tt - aa > .005:
            shares.append((cc - aa) / (tt - aa))
    out = dict(cell=cell, design="H4 prereg 2026-09-08", n=len(y),
               subfield="agency", n_levels=len(levels), auc_T=auc_T,
               aucs=aucs, gap_over_bank=float(gap_a),
               mixture_share=share,
               delta_c_a_ci95=[float(np.percentile(deltas, 2.5)),
                               float(np.percentile(deltas, 97.5))],
               share_ci95=([float(np.percentile(shares, 2.5)),
                            float(np.percentile(shares, 97.5))]
                           if shares else None),
               top8_cols=[int(j) for j in top8])
    (RESULTS / f"h4_subfield_{cell}.json").write_text(json.dumps(out, indent=1))
    print(f"[{cell}] share={share if share is None else round(share,3)} "
          f"delta_ca CI {out['delta_c_a_ci95']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs="*",
                    default=["nc_responded", "nc_outcome", "nc_agree"])
    a = ap.parse_args()
    for c in a.cell:
        try:
            run_cell(c)
        except Exception as e:
            print(f"[{c}] FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
