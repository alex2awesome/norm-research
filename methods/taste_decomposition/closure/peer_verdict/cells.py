#!/usr/bin/env python3
"""Unified cell adapter for the MAP-FOCUSED Layer-3 dual-track batch 1, PLUS the NEW
peer_verdict sealed metric-mining campaign (added 2026-09-22; ROUND 0 ONLY -- no
proposer prompts built or called from this file).

Cells: peer_curation, peer_revealed, cap_crowd, cap_finalist, nc_outcome, nc_agree,
peer_verdict.

Each loader returns the cell's Layer-1 A/V population in a REPRODUCIBLE row order
(never Python `set` iteration -- nc_outcome sorts `valid_out`, exactly as
layer2_robustness.load_nc_cell does), together with:

    ids     stable per-row key used to join dense predictions
    groups  the cell's canonical grouping unit (ntitle / contest / docket)
    y       0/1 label  (NEVER shown to a proposer)
    A, V    RAW score blocks (no degeneracy screen -- clean_fit is applied inside
            FIT+MINE only, per the closure protocol)
    texts   raw item text
    dense   per-row dense probability + dense_split, or None if not yet rescored

The A/V matrices are deliberately raw: closure_lib.clean_fit/clean_apply learn the
screen and the imputation medians on FIT+MINE only.

peer_verdict ONLY additionally carries `dense_seeds` / `dense_seed_ids` (per-seed dense
probabilities, for the T_by_seed convention) and `alignment_gate` (the mandatory OOF
alignment gate, run inside `load("peer_verdict")` unless PEER_VERDICT_SKIP_GATE=1). The
other six cells are UNCHANGED from the peer_revealed template -- this campaign lives in
its own directory and never writes to peer_revealed's or peer_curation's files.

CPU only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLOSURE = HERE.parent
TD = CLOSURE.parent
REPO = TD.parents[1]
sys.path.insert(0, str(TD))
sys.path.insert(0, str(CLOSURE))
sys.path.insert(0, str(HERE))

PEER = REPO / "datasets" / "peer-review" / "vat_3y"
NC_DIR = REPO / "datasets" / "notice-and-comment" / "v4"
CAP_POOL = REPO / "datasets" / "humor" / "caption_multiy" / "caption_contest_v2.jsonl"
SAMEROWS = CLOSURE / "samerows_preds"
RESULTS = TD / "results"

# ---------------------------------------------------------- peer_verdict paths --
# The published question this construct is derived from:
# methods/taste_decomposition/fusion/t0_templates.json -> cells.peer_verdict.question
#   "Will the machine learning paper with the following abstract be accepted at the
#    conference it was submitted to?"
# converted mechanically from interrogative to a noun-clause construct so it substitutes
# grammatically into the shared HEADER/TRACK_A/TRACK_B/AUDIT_PROMPT templates (recorded
# verbatim, not paraphrased, in ROUND0_REPORT.md).
VERDICT_CONSTRUCT = "whether the paper will be accepted at the conference it was submitted to"
LEDGER_VERDICT = RESULTS / "peer_verdict_layer1.json"
OOF_SEED0 = RESULTS / "peer_verdict_va_nl_oof_seed0.npy"
OOF_MEAN3 = RESULTS / "peer_verdict_va_nl_oof_mean3.npy"     # MISSING (checked locally + sk3,
                                                              # 2026-09-22); gate never needs it
DENSE_CSV_VERDICT = HERE / "peer_verdict_dense_preds.csv"    # campaign-local; fetch_dense.py
COV_CSV_VERDICT = HERE / "peer_verdict_covariates.csv"       # campaign-local; build_covariates.py
# The ICLR-verdict Llama-3.1-8B LoRA dense model has exactly ONE trained checkpoint on
# disk (datasets/peer-review/vat_3y/dense_llama/verdict/rm_out/best_model) -- checked
# locally AND on sk3 (2026-09-22): no rm_out_seed{1,2} rerun exists anywhere, unlike
# jokes_community / mathse_vote's 3-seed dense-standard convention. T_by_seed therefore
# degenerates to n_seeds=1 for this cell; recorded as a deviation, not invented around.
PEER_VERDICT_DENSE_SEEDS_ALL = ("best_model",)


def sklearn_guard():
    import sklearn
    return sklearn.__version__

CELL_META = {
    "peer_curation": dict(
        group_column="ntitle", item="abstract",
        corpus="abstracts of machine-learning conference paper submissions",
        construct="research quality",
        text_trunc=6000,
        layer1="peer_curation_layer1.json",
    ),
    "peer_revealed": dict(
        group_column="ntitle", item="abstract",
        corpus="abstracts of machine-learning conference paper submissions",
        construct="research quality",
        text_trunc=6000,
        layer1="peer_revealed_layer1.json",
    ),
    "cap_crowd": dict(
        group_column="contest", item="caption",
        corpus="reader-submitted captions for a weekly cartoon caption contest",
        construct="how good the caption is as a contest entry",
        text_trunc=1200,
        layer1="cap_crowd_layer1.json",
    ),
    "cap_finalist": dict(
        group_column="contest", item="caption",
        corpus="reader-submitted captions for a weekly cartoon caption contest",
        construct="how good the caption is as a contest entry",
        text_trunc=1200,
        layer1="cap_finalist_layer1.json",
    ),
    "nc_outcome": dict(
        group_column="docket", item="public comment",
        corpus="public comments submitted to United States federal agency rulemaking dockets",
        construct="the substantive quality of the comment",
        text_trunc=3000,
        layer1="nc_outcome_layer1.json",
    ),
    "nc_agree": dict(
        group_column="docket", item="public comment",
        corpus="public comments submitted to United States federal agency rulemaking dockets",
        construct="the substantive quality of the comment",
        text_trunc=3000,
        layer1="nc_agree_layer1.json",
    ),
    "peer_verdict": dict(
        group_column="ntitle", item="abstract",
        corpus="abstracts of machine-learning conference paper submissions",
        construct=VERDICT_CONSTRUCT,
        text_trunc=6000,
        layer1="peer_verdict_layer1.json",
    ),
}


# ------------------------------------------------------------------ peer ----
def _load_peer(cell_jsonl, tag):
    import layer1_stack as L1

    z = np.load(L1.NPZ, allow_pickle=True)
    X, V, nt = z["X"], z["V"], z["ntitle"]
    a_names = [str(s) for s in z["a_names"]]
    v_names = [str(s) for s in z["v_names"]]
    X_by = {nt[i]: X[i] for i in range(len(nt))}
    V_by = {nt[i]: V[i] for i in range(len(nt))}

    rows = [json.loads(l) for l in open(PEER / f"{cell_jsonl}.jsonl") if l.strip()]
    R = [r for r in rows if r.get("ntitle") in X_by and L1._valid_y(r)]
    ids = [str(r["ntitle"]) for r in R]
    y = np.array([int(float(r["judgement"])) for r in R])
    A = np.array([X_by[k] for k in ids], dtype=float)
    Vm = np.array([V_by[k] for k in ids], dtype=float)
    texts = [r.get("text", "") for r in R]
    years = np.array([float(r["year"]) if r.get("year") is not None else np.nan for r in R])

    # dense split membership (group column == ntitle)
    dense_of = {}
    for s in ("train", "eval", "test"):
        p = PEER / "dense_llama" / cell_jsonl / "split" / f"{s}.csv"
        for g in pd.read_csv(p)["group"].astype(str):
            dense_of[g] = s
    dsplit = np.array([dense_of.get(k, "unmapped") for k in ids])

    dense = None
    dp = SAMEROWS / f"{tag}_dense_preds_slim.csv"
    if dp.exists():
        d = pd.read_csv(dp)
        pr = dict(zip(d["id"].astype(str), d["dense_prob"].astype(float)))
        dense = np.array([pr.get(k, np.nan) for k in ids])
    return dict(tag=tag, ids=ids, y=y, groups=np.array(ids), A=A, V=Vm,
                a_names=a_names, v_names=v_names, texts=texts, years=years,
                dense=dense, dense_split=dsplit)


# --------------------------------------------------------------- caption ----
def _caption_meta():
    meta = {}
    for line in open(CAP_POOL):
        if not line.strip():
            continue
        r = json.loads(line)
        did = f"{r['contest']}_{hashlib.sha1(r['text'].encode()).hexdigest()[:12]}"
        meta[did] = r
    return meta


def _load_caption(slug):
    import layer1_gemma_cells as L1G

    c = L1G._caption_pools()
    id_key = "crowd_ids" if slug == "cap_crowd" else "hardneg_ids"
    y_key = "y_crowd" if slug == "cap_crowd" else "y_fin"
    ids = sorted(x for x in c[id_key] if x in c["X_by_id"])
    y = np.array([c[y_key][d] for d in ids])
    A = np.array([c["X_by_id"][d] for d in ids], dtype=float)
    V = np.array([c["V_by_id"][d] for d in ids], dtype=float)
    groups = np.array([str(c["contest_by_id"][d]) for d in ids])
    meta = _caption_meta()
    texts = [meta[i]["text"] if i in meta else "" for i in ids]

    d = pd.read_csv(SAMEROWS / f"{slug}_dense_preds_slim.csv")
    pr = dict(zip(d["id"].astype(str), d["dense_prob"].astype(float)))
    ds = dict(zip(d["id"].astype(str), d["dense_split"].astype(str)))
    dense = np.array([pr.get(k, np.nan) for k in ids])
    dsplit = np.array([ds.get(k, "unmapped") for k in ids])
    return dict(tag=slug, ids=ids, y=y, groups=groups, A=A, V=V,
                a_names=[str(s) for s in c["a_names"]],
                v_names=[str(s) for s in c["v_names"]],
                texts=texts, years=None, dense=dense, dense_split=dsplit)


# ------------------------------------------------------------------- N&C ----
def _load_nc(cell):
    """cell in {"outcome","agree"}: same matched pool, different expert label.
    Row order is `sorted(...)` so it is reproducible across processes (NCData's
    valid_out / valid_agr are Python sets -- never iterate them directly)."""
    import nc_layer1_stack as NCL

    data = NCL.NCData()
    if cell == "outcome":
        ids = sorted(data.valid_out)
        y_by = data.y_out_by_id
        tag, preds = "nc_outcome", "nc_outcome_dense_preds_slim.csv"
    elif cell == "agree":
        ids = sorted(data.valid_agr)
        y_by = data.y_agr_by_id
        tag, preds = "nc_agree", "nc_agree_dense_preds_slim.csv"
    else:
        raise ValueError(cell)
    y = np.array([y_by[d] for d in ids])
    A = np.array([data.X_m[d].astype(float) for d in ids], dtype=float)
    texts = [data.text_m.get(d, "") for d in ids]
    V = np.array([[NCL.v_features(t)[n] for n in NCL.V_NAMES] for t in texts], dtype=float)
    groups = np.array([str(data.docket_m[d]) for d in ids])

    year_by_id = {}
    for p in (NC_DIR / "nc_vat_sample.jsonl", NC_DIR / "nc_unmatched_sample.jsonl"):
        for line in open(p):
            if line.strip():
                rr = json.loads(line)
                year_by_id.setdefault(rr["doc_id"], rr.get("year"))
    years = np.array([float(year_by_id[d]) if year_by_id.get(d) is not None else np.nan
                      for d in ids])

    d = pd.read_csv(SAMEROWS / preds)
    pr = dict(zip(d["doc_id"].astype(str), d["dense_prob"].astype(float)))
    ds = dict(zip(d["doc_id"].astype(str), d["dense_split"].astype(str)))
    dense = np.array([pr.get(k, np.nan) for k in ids])
    dsplit = np.array([ds.get(k, "unmapped") for k in ids])
    return dict(tag=tag, ids=ids, y=y, groups=groups, A=A, V=V,
                a_names=[str(s) for s in data.a_names],
                v_names=list(NCL.V_NAMES), texts=texts, years=years,
                dense=dense, dense_split=dsplit)


# ------------------------------------------------------ peer_verdict (NEW, r0) ----
def _load_peer_verdict():
    """Round-0-capable loader for the NEW peer_verdict sealed campaign.

    Row order = datasets/peer-review/vat_3y/verdict.jsonl FILE ORDER, filtered to rows
    whose ntitle is bank-covered (union_scores.npz) and whose judgement is a valid 0/1 --
    IDENTICAL to layer1_stack.load_cell("verdict") and to _load_peer("verdict", ...)
    above (same filter, same source, same order; this is a separate function only so the
    round-0 fields below -- dense_seeds, year, venue, dense_split cross-check -- can be
    added without touching the six existing cells' loader). VERIFIED, not assumed: under
    this exact order, OOF_SEED0 reproduces peer_verdict_layer1.json's published seed-0
    VA_nl AUC (.6876125399665395) to abs diff 0.0 (oof_alignment_gate.py). n=6,030,
    matching peer_verdict_layer1.json's n and the untouched, pre-existing
    closure/peer_verdict_population.csv (loose top-level file from an EARLIER,
    now-superseded campaign) -- this campaign never reads or writes that file, but its
    row order was used as an independent cross-check while building this loader.
    """
    import layer1_stack as L1

    z = np.load(L1.NPZ, allow_pickle=True)
    X, V, nt = z["X"], z["V"], z["ntitle"]
    a_names = [str(s) for s in z["a_names"]]
    v_names = [str(s) for s in z["v_names"]]
    X_by = {nt[i]: X[i] for i in range(len(nt))}
    V_by = {nt[i]: V[i] for i in range(len(nt))}

    rows = [json.loads(l) for l in open(PEER / "verdict.jsonl") if l.strip()]
    R = [r for r in rows if r.get("ntitle") in X_by and L1._valid_y(r)]
    ids = [str(r["ntitle"]) for r in R]
    y = np.array([int(float(r["judgement"])) for r in R])
    A = np.array([X_by[k] for k in ids], dtype=float)
    Vm = np.array([V_by[k] for k in ids], dtype=float)
    texts = [r.get("text", "") for r in R]
    years = np.array([float(r["year"]) if r.get("year") is not None else np.nan for r in R])
    venue = np.array([str(r.get("venue", "")) for r in R], dtype=object)
    dsplit_field = np.array([str(r.get("split", "unmapped")) for r in R])

    # belt-and-braces cross-check: verdict.jsonl's own "split" column must agree with
    # the dense_llama/verdict/split/{train,eval,test}.csv "group" membership (the
    # convention every OTHER cell in this file derives dense_split FROM).
    dense_of = {}
    for s in ("train", "eval", "test"):
        p = PEER / "dense_llama" / "verdict" / "split" / f"{s}.csv"
        for g in pd.read_csv(p)["group"].astype(str):
            dense_of[g] = s
    dsplit_cross = np.array([dense_of.get(k, "unmapped") for k in ids])
    n_mismatch = int((dsplit_field != dsplit_cross).sum())
    assert n_mismatch == 0, (
        f"peer_verdict: {n_mismatch} rows where verdict.jsonl's own split field "
        "disagrees with dense_llama/verdict/split/*.csv group membership")

    return dict(tag="peer_verdict", ids=ids, y=y, groups=np.array(ids, dtype=object),
                A=A, V=Vm, a_names=a_names, v_names=v_names, texts=texts,
                years=years, venue=venue, dense_split=dsplit_field)


def _dense_verdict(ids):
    """Positional join (asserted on `id` AND `dense_split`) against the campaign-local
    per-seed dense CSV `fetch_dense.py` writes. See PEER_VERDICT_DENSE_SEEDS_ALL: this
    cell's dense model has exactly one trained checkpoint, so this returns a single
    "seed" column labelled `best_model`, not (42, 1, 2)."""
    assert DENSE_CSV_VERDICT.exists(), f"missing {DENSE_CSV_VERDICT}; run fetch_dense.py"
    df = pd.read_csv(DENSE_CSV_VERDICT)
    assert len(df) == len(ids), f"dense_preds rows {len(df)} != population {len(ids)}"
    assert (df["id"].astype(str).to_numpy() == np.array(ids, dtype=object)).all(), (
        "peer_verdict_dense_preds.csv row order != population row order "
        "(the positional join has failed)")
    seeds = [s for s in PEER_VERDICT_DENSE_SEEDS_ALL if f"p_{s}" in df.columns]
    assert seeds, f"no p_<seed> columns found in {DENSE_CSV_VERDICT}"
    P = df[[f"p_{s}" for s in seeds]].to_numpy(dtype=float)
    dsplit = df["dense_split"].astype(str).to_numpy()
    return P, dsplit, seeds


def T_by_seed(d, mask):
    """T = mean over available dense seeds of AUC on `mask` (the programme's VA_nl
    convention applied to the dense side). For peer_verdict, n_seeds is 1 (see
    PEER_VERDICT_DENSE_SEEDS_ALL); spread is then 0 by construction, not "no spread
    observed" -- the two are recorded as different things in every readout."""
    from sklearn.metrics import roc_auc_score
    y = d["y"][mask]
    per = [float(roc_auc_score(y, d["dense_seeds"][mask, j]))
           for j in range(d["dense_seeds"].shape[1])]
    return {"T": float(np.mean(per)),
            "per_seed": {str(s): p for s, p in zip(d["dense_seed_ids"], per)},
            "spread": float(max(per) - min(per)) if len(per) > 1 else 0.0,
            "n_seeds": len(per),
            "T_seed_ensemble_NOT_QUOTED": float(roc_auc_score(y, d["dense"][mask])),
            "n": int(mask.sum())}


LOADERS = {
    "peer_curation": lambda: _load_peer("curation", "peer_curation"),
    "peer_revealed": lambda: _load_peer("revealed", "peer_revealed"),
    "cap_crowd": lambda: _load_caption("cap_crowd"),
    "cap_finalist": lambda: _load_caption("cap_finalist"),
    "nc_outcome": lambda: _load_nc("outcome"),
    "nc_agree": lambda: _load_nc("agree"),
    "peer_verdict": _load_peer_verdict,
}
CELLS = list(LOADERS)


def load(cell, gate=None):
    d = LOADERS[cell]()
    d["meta"] = CELL_META[cell]
    led = json.loads((RESULTS / CELL_META[cell]["layer1"]).read_text())
    d["layer1"] = led
    n_expect = led["n"]
    assert len(d["y"]) == n_expect, f"{cell}: n={len(d['y'])} != layer1 n={n_expect}"

    if cell == "peer_verdict":
        P, dsplit_dense, dseeds = _dense_verdict(d["ids"])
        assert (dsplit_dense == d["dense_split"]).all(), (
            "peer_verdict_dense_preds.csv dense_split column != verdict.jsonl split "
            "column (positional join integrity check failed)")
        d["dense"] = np.nanmean(P, axis=1)
        d["dense_seeds"] = P
        d["dense_seed_ids"] = list(dseeds)
        if gate is None:
            gate = os.environ.get("PEER_VERDICT_SKIP_GATE", "") != "1"
        if gate:
            from oof_alignment_gate import assert_aligned
            d["alignment_gate"] = assert_aligned(d)
    return d


if __name__ == "__main__":
    print("sklearn", sklearn_guard())
    for c in CELLS:
        try:
            d = load(c)
        except Exception as e:  # noqa: BLE001 -- one cell's readiness must not block others
            print(f"{c:14s} LOAD FAILED: {type(e).__name__}: {e}")
            continue
        dn = d["dense"]
        print(f"{c:14s} n={len(d['y']):6d} groups={len(set(d['groups'])):5d} "
              f"pos={d['y'].mean():.3f} A={d['A'].shape[1]:3d} V={d['V'].shape[1]:3d} "
              f"dense={'yes' if dn is not None and np.isfinite(dn).all() else 'NO'} "
              f"heldout={int(np.isin(d['dense_split'], ['eval','test']).sum())}")
