#!/usr/bin/env python3
"""H4 subfield-mixture test, extension cells (prereg 2026-09-08, notes rung12).

Same arms / stack / readout as h4_subfield_mixture.py (nc_* reference impl):
  (a) bank only (pooled VA)
  (b) bank + subfield one-hot
  (c) bank + subfield one-hot + top-8 criteria x subfield interactions
Mixture share = ((c)-(a)) / (T-(a)), group-bootstrap CI (500 reps).

Cells + subfield sources:
  press_verdict  : "topic" (int, 24 levels) from the row-aligned cache npz
                   results/press_verdict_pr_A_k3_scores_CACHE.npz, joined to the
                   E-frame by the npz "ids" key.
  peer_verdict   : berenslab iclr26v1.parquet "labels", joined E-ntitle ->
                   vat_3y verdict.jsonl id (strip "iclr_") -> parquet id.
  peer_curation / peer_revealed : same parquet "labels", joined by normalized
                   title (norm() reused from datasets/peer-review/vat_3y/
                   build_vat_3y.py).  No-match or "unlabeled" -> "UNLABELED"
                   (rows are kept, never dropped).

CPU. Usage: python3 h4_subfield_press_peer_gemma.py [--cell C ...]

GEMMA COPY (2026-10-01). Identical to h4_subfield_press_peer.py except:
  * the press base bank is the 2026-09-29 Gemma rescoring (judge of record,
    google/gemma-4-31b-it): PRESS_A_CACHE defaults to
    results/press_verdict_A_gemma_base.npz and is honored by
    closure/press_verdict/cells.py, which F2.F2C.ADAPTERS["press_verdict"] loads;
    the topic labels are read from the same npz (identical ids/topic to the old
    cache, verified 2026-10-01);
  * output goes to <H4_OUT_DIR or results>/h4_subfield_<cell><H4_OUT_SUFFIX or
    _gemma>.json, never to the original file; the JSON records the A-cache path,
    its sha256, and the sklearn version.
  Setting PRESS_A_CACHE to the old cache reproduces the original run (control).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
REPO = HERE.parent.parent.parent
PEER = REPO / "datasets/peer-review"
PARQUET = PEER / "berenslab-iclr-dataset/data/iclr26v1.parquet"
VERDICT_JSONL = PEER / "vat_3y/verdict.jsonl"
GEMMA_NPZ = RESULTS / "press_verdict_A_gemma_base.npz"
os.environ.setdefault("PRESS_A_CACHE", str(GEMMA_NPZ))   # must be set before cells.py is imported
PRESS_CACHE = Path(os.environ["PRESS_A_CACHE"])
OUT_DIR = Path(os.environ.get("H4_OUT_DIR", str(RESULTS)))
OUT_SUFFIX = os.environ.get("H4_OUT_SUFFIX", "_gemma")


def press_bank_provenance():
    """Assert the closure loader actually read PRESS_A_CACHE; return provenance."""
    m = sys.modules.get("f2_press_verdict_cells")
    assert m is not None, "closure/press_verdict/cells.py was not loaded by the adapter"
    loader_path = str(m.A_CACHE)
    assert Path(loader_path).resolve() == PRESS_CACHE.resolve(), \
        f"cells.py A_CACHE {loader_path} != PRESS_A_CACHE {PRESS_CACHE}"
    return {"press_A_cache": str(PRESS_CACHE),
            "press_A_cache_sha256": hashlib.sha256(PRESS_CACHE.read_bytes()).hexdigest(),
            "cells_py_A_CACHE": loader_path, "sklearn": sklearn.__version__}

CELLS = ("press_verdict", "peer_verdict", "peer_curation", "peer_revealed")


def _mod(p, a):
    spec = importlib.util.spec_from_file_location(a, str(p))
    m = importlib.util.module_from_spec(spec)
    sys.modules[a] = m
    spec.loader.exec_module(m)
    return m


F2 = _mod(HERE / "f2_deconf.py", "f2_deconf_h4pp")


def norm(s):
    """Reused verbatim from datasets/peer-review/vat_3y/build_vat_3y.py."""
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9 ]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def _parquet_maps():
    import pandas as pd
    P = pd.read_parquet(PARQUET, columns=["id", "title", "labels"])
    by_id = dict(zip([str(i) for i in P["id"]], [str(x) for x in P["labels"]]))
    by_nt = {}
    for t, l in zip(P["title"], P["labels"]):
        by_nt.setdefault(norm(t), str(l))
    return by_id, by_nt


def _clean(l):
    return "UNLABELED" if l is None or l == "unlabeled" else l


def subfield_for_cell(cell, ids_E):
    """Return (labels array, subfield name, coverage dict)."""
    if cell == "press_verdict":
        z = np.load(PRESS_CACHE, allow_pickle=True)
        tmap = dict(zip([str(i) for i in z["ids"]],
                        [int(t) for t in z["topic"]]))
        missing = [i for i in ids_E if str(i) not in tmap]
        assert not missing, f"{len(missing)} E ids missing from press topic cache"
        sub = np.array([f"topic_{tmap[str(i)]}" for i in ids_E], dtype=object)
        cov = {"source": f"{PRESS_CACHE.name} key 'topic', joined by ids",
               "n_matched": len(ids_E), "n_rows": len(ids_E),
               "frac_matched": 1.0, "frac_labeled": 1.0}
        return sub, "topic", cov

    by_id, by_nt = _parquet_maps()
    if cell == "peer_verdict":
        import pandas as pd
        V = pd.read_json(VERDICT_JSONL, lines=True)
        nt2id = {}
        for nt, i in zip(V["ntitle"], V["id"]):
            nt2id.setdefault(str(nt), str(i))
        labs, n_match = [], 0
        for i in ids_E:
            vid = nt2id.get(str(i))
            l = None
            if vid is not None:
                pid = vid[5:] if vid.startswith("iclr_") else vid
                l = by_id.get(pid)
                if l is not None:
                    n_match += 1
            labs.append(_clean(l))
        src = "iclr26v1.parquet 'labels' via ntitle -> verdict.jsonl id (iclr_ stripped)"
    else:  # peer_curation / peer_revealed: E ids are normalized titles
        labs, n_match = [], 0
        for i in ids_E:
            l = by_nt.get(str(i))
            if l is not None:
                n_match += 1
            labs.append(_clean(l))
        src = "iclr26v1.parquet 'labels' via normalized title (build_vat_3y norm())"
    sub = np.array(labs, dtype=object)
    cov = {"source": src, "n_matched": int(n_match), "n_rows": len(ids_E),
           "frac_matched": float(n_match / len(ids_E)),
           "frac_labeled": float((sub != "UNLABELED").mean())}
    return sub, "labels", cov


def run_cell(cell, n_boot=500, seed=0):
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    a = F2.F2C.ADAPTERS[cell]()
    bank, _nuis, _join = F2.align(cell, a, ids_E, y, groups)
    prov = press_bank_provenance() if cell == "press_verdict" else {"sklearn": sklearn.__version__}
    print(f"[{cell}] bank shape {bank.shape} | {prov}", flush=True)
    y = np.asarray(y).astype(int)
    groups = np.asarray([str(g) for g in groups])
    sub, sub_name, cov = subfield_for_cell(cell, ids_E)
    levels = sorted(set(sub))
    counts = {l: int((sub == l).sum()) for l in levels}
    # collapse rare subfields (<40 rows) into OTHER to bound dimensionality
    sub = np.array([s if counts[s] >= 40 else "OTHER" for s in sub], dtype=object)
    levels = sorted(set(sub))
    S = np.column_stack([(sub == l).astype(float) for l in levels])
    print(f"[{cell}] n={len(y)} subfields={len(levels)} "
          f"(collapsed from {len(counts)}) matched={cov['frac_matched']:.3f} "
          f"labeled={cov['frac_labeled']:.3f}", flush=True)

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

    # group bootstrap over the cell's grouping unit for (c)-(a) and the share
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
               subfield=sub_name, n_levels=len(levels),
               coverage=cov, auc_T=auc_T,
               aucs=aucs, gap_over_bank=float(gap_a),
               mixture_share=share,
               delta_c_a_ci95=[float(np.percentile(deltas, 2.5)),
                               float(np.percentile(deltas, 97.5))],
               share_ci95=([float(np.percentile(shares, 2.5)),
                            float(np.percentile(shares, 97.5))]
                           if shares else None),
               top8_cols=[int(j) for j in top8],
               bank_shape=list(bank.shape), provenance=prov)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"h4_subfield_{cell}{OUT_SUFFIX}.json").write_text(json.dumps(out, indent=1))
    print(f"[{cell}] share={share if share is None else round(share,3)} "
          f"delta_ca CI {out['delta_c_a_ci95']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs="*", default=["press_verdict"])
    a = ap.parse_args()
    for c in a.cell:
        try:
            run_cell(c)
        except Exception as e:
            print(f"[{c}] FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
