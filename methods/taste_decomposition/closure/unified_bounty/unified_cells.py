#!/usr/bin/env python3
"""Cell adapter for the UNIFIED-X bounty/verdict closure campaign --
`mathse_bounty`, `so_bounty` (CURATED: manual bounty award) and `so_accepted`
(VERDICT: asker accepted). Same contract as jokes_community/cells.py: `load()`
returns the cell's population in a REPRODUCIBLE row order together with
ids / groups / y / raw A,V blocks / texts / dense, so `species_merge.py`,
`audit.py`, `arbiter.py`, `score_gemma_maps.py` and `readout.py` can be ported
verbatim (or nearly so) onto this cell family.

CANONICAL ROW ORDER, and why it differs from jokes_community/cells.py.  The
jokes cell keys its `*_va_nl_oof_*.npy` files in BANK item_ids order and has to
re-derive that order by joining back through the bank meta (registry
2026-08-10 landmine).  These three cells instead ship ONE self-contained
`results/<cell>_va_oof.npz` carrying `ids`, `y`, `groups`, `V_nl`, `A_nl`,
`VA_nl` TOGETHER in one already-consistent row order -- there is no separate
join to get right.  Verified 2026-09-22 against the local files: for every one
of the three cells, `population.csv.gz` row_id/`y_accepted`(or `judgement`)/
`group`, reindexed to `ids`, agrees with the npz's own `y`/`groups` on 100% of
rows.  So THIS file uses the npz's `ids` order as canonical and reindexes
everything else (population text/covariates, the A/V bank, dense preds) onto
it, exactly the way `harness_unified.py::slice_cmd` already does for the dense
side.

ALIGNMENT GATE, adapted from the jokes registry rule for this file format.
The jokes gate re-derives a row order and checks a stored `*_oof_seed0.npy`
against `ledger.nonlinear.VA["0"].auc`.  These cells have no per-seed OOF
file and no separate join to verify -- the thing that could actually be
wrong here is "did I load the RIGHT array", not "did I re-derive the right
order" -- so the adapted gate is:

    AUC(z["y"], z["VA_nl"])  (self-consistent row order, no join)
        == ledger["ladder"]["VA"]["nl_mean3"]                to < 1e-9

Reproduced exactly (diff 0.0) for all three cells on 2026-09-22:
    mathse_bounty  AUC(y,VA_nl) = 0.7225158416060857  ledger VA.nl_mean3 = 0.7225158416060857
    so_bounty      AUC(y,VA_nl) = 0.7785660196154376  ledger VA.nl_mean3 = 0.7785660196154376
    so_accepted    AUC(y,VA_nl) = 0.7166264884747828  ledger VA.nl_mean3 = 0.7166264884747828
(A_nl/V_nl reproduce `ladder.A.nl_mean3` / `ladder.V.nl_mean3` the same way;
also checked and also exact.)  `load()` runs this gate unless
`UNIFIED_SKIP_GATE=1`.

WHAT IS LOCAL AND WHAT IS NOT (checked 2026-09-22; never invented below).

  population.csv.gz   LOCAL for all three cells.
  bank shards + meta   LOCAL for mathse_bounty (outputs/va_gemma_banks_mathse_bounty)
                        and so_bounty (outputs/va_gemma_banks_so_bounty).
                        so_accepted's bank is NOT LOCAL: so_accepted reuses the
                        SHARED so_votes bank verbatim (V6 rows/matrix, per this
                        cell's own ledger comment) under `ys["accepted_verdict"]`;
                        that bank lives only at
                        sk3:/lfs/skampere3/0/alexspan/norm-research/outputs/va_gemma_banks_so_votes
                        (confirmed present there by a read-only `ssh sk3 find`,
                        2026-09-22). `load()` reports `bank_available=False` and
                        `bank_remote_path=...` rather than fabricating A/V columns.
  ledger + va_oof.npz  LOCAL for all three cells (methods/taste_decomposition/results/).
  dense preds          NOT LOCAL for any of the three cells. `datasets/.../dense_standard_*`
                        exists only on sk3 (confirmed by a read-only `ssh sk3 find`,
                        2026-09-22):
                          sk3:.../datasets/math-se/mathse_bounty/dense_standard_mathse_bounty
                          sk3:.../datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty
                          sk3:.../datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc
                        `load()` reports `dense_available=False` and
                        `dense_remote_path=...`; `d["dense"]` is an all-NaN
                        vector so downstream code fails loudly instead of
                        silently computing on fabricated zeros.

No file outside `closure/unified_bounty/` was written by this module or by
running it; the sk3 paths above were only `ssh ... find`/`ls`'d, never copied.

CPU only.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOSURE = HERE.parent
TD = CLOSURE.parent
REPO = TD.parents[1]
sys.path.insert(0, str(TD))
sys.path.insert(0, str(CLOSURE))
sys.path.insert(0, str(HERE))

RESULTS = TD / "results"

from harness_unified import CELLS as HCELLS, K_A, K_B  # noqa: E402

CELLS = list(HCELLS)

# ------------------------------------------------------------------- bank ----
BANK_DIR = {
    "mathse_bounty": REPO / "outputs" / "va_gemma_banks_mathse_bounty",
    "so_bounty": REPO / "outputs" / "va_gemma_banks_so_bounty",
    "so_accepted": REPO / "outputs" / "va_gemma_banks_so_votes",   # NOT LOCAL (sk3-only)
}
BANK_NAME = {"mathse_bounty": "mathse_bounty", "so_bounty": "so_bounty",
             "so_accepted": "so_votes"}
BANK_YKEY = {"mathse_bounty": "bounty", "so_bounty": "bounty",
             "so_accepted": "accepted_verdict"}
BANK_REMOTE = {
    "so_accepted": "sk3:/lfs/skampere3/0/alexspan/norm-research/"
                   "outputs/va_gemma_banks_so_votes",
}

# ------------------------------------------------------------------ dense ----
DENSE_DIR = {
    "mathse_bounty": REPO / "datasets" / "math-se" / "mathse_bounty"
                      / "dense_standard_mathse_bounty",
    "so_bounty": REPO / "datasets" / "stackoverflow-votes" / "so_bounty"
                 / "dense_standard_so_bounty",
    "so_accepted": REPO / "datasets" / "stackoverflow-votes" / "so_accepted"
                   / "dense_standard_so_accepted_qtrunc",
}
DENSE_REMOTE = {
    "mathse_bounty": "sk3:/lfs/skampere3/0/alexspan/norm-research/"
                      "datasets/math-se/mathse_bounty/dense_standard_mathse_bounty",
    "so_bounty": "sk3:/lfs/skampere3/0/alexspan/norm-research/"
                 "datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty",
    "so_accepted": "sk3:/lfs/skampere3/0/alexspan/norm-research/"
                   "datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc",
}
DENSE_SEEDS_ALL = (42, 1, 2)

# -------------------------------------------------------------- population --
POP = {
    "mathse_bounty": REPO / "datasets" / "math-se" / "mathse_bounty" / "population.csv.gz",
    "so_bounty": REPO / "datasets" / "stackoverflow-votes" / "so_bounty" / "population.csv.gz",
    "so_accepted": REPO / "datasets" / "stackoverflow-votes" / "va" / "population.csv.gz",
}
Y_KEY_POP = {"mathse_bounty": "judgement", "so_bounty": "judgement",
             "so_accepted": "y_accepted"}

OOF = {c: RESULTS / f"{c}_va_oof.npz" for c in CELLS}
LEDGER = {c: RESULTS / f"{c}_ledger.json" for c in CELLS}

CELL_META = {}
for _c, _cfg in HCELLS.items():
    CELL_META[_c] = dict(
        item=_cfg["item"], corpus=_cfg["corpus"], construct=_cfg["construct"],
        bank_desc=_cfg["bank_desc"],
        group_column="question_id (str)",
        text_trunc=8000,          # score_gemma_maps.py TRUNC_SRC, see that file
        layer1=f"{_c}_ledger.json",
        y_key_population=Y_KEY_POP[_c],
        bank_available=BANK_DIR[_c].exists(),
        bank_remote_path=BANK_REMOTE.get(_c),
        dense_available=DENSE_DIR[_c].exists(),
        dense_remote_path=DENSE_REMOTE.get(_c),
    )


def sklearn_guard():
    import sklearn
    return sklearn.__version__


# ------------------------------------------------------------------- bank ----
def _load_bank(cell):
    bdir = BANK_DIR[cell]
    bname = BANK_NAME[cell]
    if not bdir.exists():
        return None
    meta = json.loads((bdir / f"{bname}_meta.json").read_text())
    Xs, Vs, ids, shard_of = [], [], [], []
    si = 0
    while (bdir / f"{bname}_shard{si}.npz").exists():
        z = np.load(bdir / f"{bname}_shard{si}.npz", allow_pickle=True)
        Xs.append(z["X"]); Vs.append(z["V"])
        ids += [str(s) for s in z["ids"]]
        shard_of += [si] * len(z["ids"])
        si += 1
    if not Xs:
        return None
    X, V = np.vstack(Xs), np.vstack(Vs)
    order = {d: i for i, d in enumerate(ids)}
    idx = np.array([order[str(d)] for d in meta["item_ids"]])
    return dict(meta=meta, A=X[idx], V=V[idx],
                groups=np.array([str(g) for g in meta["item_groups"]], dtype=object),
                shard_of=np.array(shard_of)[idx],
                ids=np.array([str(s) for s in meta["item_ids"]], dtype=object),
                a_names=[str(s) for s in meta["a_names"]],
                v_names=[str(s) for s in meta["v_names"]],
                y=np.asarray(meta["ys"][BANK_YKEY[cell]]))


# ----------------------------------------------------------------- dense ----
def _load_dense(cell, ids):
    """Mirrors harness_unified.py::slice_cmd's dense join: split/eval.csv +
    rm_out_seed{42,1,2}/preds_eval.csv, positionally asserted on `judgement`,
    PLUS split/test.csv + preds_test.csv (test is reserved for the gain
    readout, never for slicing -- see harness_unified.py's module docstring).
    Returns None if the dense dir is not present locally (sk3-only for all
    three cells as of 2026-09-22; see module docstring)."""
    ddir = DENSE_DIR[cell]
    if not ddir.exists():
        return None
    import pandas as pd
    P = np.full((len(ids), len(DENSE_SEEDS_ALL)), np.nan)
    dsplit = np.array(["train"] * len(ids), dtype=object)
    pos = {r: i for i, r in enumerate(ids)}
    seeds_present = []
    for split in ("eval", "test"):
        sp = ddir / "split" / f"{split}.csv"
        if not sp.exists():
            continue
        spdf = pd.read_csv(sp)
        rids = spdf["row_id"].astype(str).tolist()
        for j, s in enumerate(DENSE_SEEDS_ALL):
            pcsv = ddir / f"rm_out_seed{s}" / f"preds_{split}.csv"
            if not pcsv.exists():
                continue
            pdf = pd.read_csv(pcsv)
            assert (pdf["judgement"].values == spdf["judgement"].values).all(), (
                f"{cell} {split} seed{s}: judgement column misaligned with split csv")
            if s not in seeds_present:
                seeds_present.append(s)
            for k, r in enumerate(rids):
                if r in pos:
                    P[pos[r], j] = float(pdf["prob"].values[k])
        for r in rids:
            if r in pos:
                dsplit[pos[r]] = split
    if not seeds_present:
        return None
    nfin = np.isfinite(P).sum(axis=1)
    dense_mean = np.where(
        nfin > 0,
        np.nansum(np.where(np.isfinite(P), P, 0.0), axis=1) / np.maximum(nfin, 1),
        np.nan)
    return dict(dense=dense_mean, dense_seeds=P, dense_seed_ids=seeds_present,
                dense_split=dsplit)


# -------------------------------------------------------------- population --
def _population(cell, want):
    csv.field_size_limit(10 ** 9)
    ykey = Y_KEY_POP[cell]
    texts, cov = {}, {}
    with gzip.open(POP[cell], "rt") as fh:
        for row in csv.DictReader(fh):
            rid = row["row_id"]
            if rid not in want:
                continue
            texts[rid] = row.get("text", row.get("body", ""))
            cov[rid] = {"group": row.get("group"), "y_pop": int(row[ykey])}
    return texts, cov


# -------------------------------------------------------------------- load --
def load(cell, gate=None):
    assert cell in CELLS, cell
    z = np.load(OOF[cell], allow_pickle=True)
    ids = [str(i) for i in z["ids"]]
    y = z["y"].astype(int)
    groups = np.array([str(g) for g in z["groups"]], dtype=object)

    texts_by, cov_by = _population(cell, set(ids))
    missing = [i for i in ids if i not in texts_by]
    assert not missing, f"{len(missing)} row_ids missing from {POP[cell]}"
    texts = [texts_by[i] for i in ids]
    # cross-check: population's own y / group agree with the npz's (verified
    # 100% match for all three cells 2026-09-22; kept as a live assert).
    y_pop = np.array([cov_by[i]["y_pop"] for i in ids])
    assert (y_pop == y).all(), f"{cell}: population y != OOF npz y"
    grp_pop = np.array([str(cov_by[i]["group"]) for i in ids], dtype=object)
    assert (grp_pop == groups).all(), f"{cell}: population group != OOF npz groups"

    bank = _load_bank(cell)
    if bank is not None:
        border = {d: i for i, d in enumerate(bank["ids"].tolist())}
        bidx = np.array([border[i] for i in ids])
        A, V = bank["A"][bidx], bank["V"][bidx]
        a_names, v_names = bank["a_names"], bank["v_names"]
        shard_of = bank["shard_of"][bidx]
    else:
        A = V = np.zeros((len(ids), 0))
        a_names = v_names = []
        shard_of = np.full(len(ids), -1)

    dense = _load_dense(cell, ids)

    d = dict(tag=cell, ids=ids, y=y, groups=groups, shard_of=shard_of,
             A=np.where(np.isfinite(A), A, np.nan) if A.size else A, V=V,
             a_names=a_names, v_names=v_names, texts=texts,
             VA_nl_oof=z["VA_nl"].astype(float), A_nl_oof=z["A_nl"].astype(float),
             V_nl_oof=z["V_nl"].astype(float),
             bank_available=bank is not None,
             bank_remote_path=BANK_REMOTE.get(cell))
    if dense is not None:
        d.update(dense)
        d["dense_available"] = True
        d["dense_remote_path"] = None
    else:
        d["dense"] = np.full(len(ids), np.nan)
        d["dense_seeds"] = np.zeros((len(ids), 0))
        d["dense_seed_ids"] = []
        d["dense_split"] = np.array(["UNAVAILABLE"] * len(ids), dtype=object)
        d["dense_available"] = False
        d["dense_remote_path"] = DENSE_REMOTE.get(cell)

    d["meta"] = CELL_META[cell]
    led = json.loads(LEDGER[cell].read_text())
    d["layer1"] = led
    assert len(y) == led["n"], f"n={len(y)} != ledger n={led['n']}"
    assert len(set(groups.tolist())) == led["n_questions"]

    if gate is None:
        gate = os.environ.get("UNIFIED_SKIP_GATE", "") != "1"
    if gate:
        d["alignment_gate"] = assert_aligned(d)
    return d


LOADERS = {c: load for c in CELLS}


# ------------------------------------------------------- alignment gate -----
def assert_aligned(d, write=True):
    """Adapted OOF alignment gate (see module docstring): these cells ship
    one self-consistent npz (ids/y/groups/V_nl/A_nl/VA_nl together), so there
    is no separate row-order join to re-verify. The gate instead checks that
    AUC(y, VA_nl) -- computed in the npz's own order -- reproduces the
    ledger's `ladder.VA.nl_mean3` to < 1e-9. A_nl/V_nl are checked the same
    way as a bonus (not required to pass, always reported)."""
    from sklearn.metrics import roc_auc_score
    cell = d["tag"]
    led = d["layer1"]
    y = d["y"]
    got_va = float(roc_auc_score(y, d["VA_nl_oof"]))
    pub_va = float(led["ladder"]["VA"]["nl_mean3"])
    got_a = float(roc_auc_score(y, d["A_nl_oof"]))
    pub_a = float(led["ladder"]["A"]["nl_mean3"])
    got_v = float(roc_auc_score(y, d["V_nl_oof"]))
    pub_v = float(led["ladder"]["V"]["nl_mean3"])
    diff = abs(got_va - pub_va)
    out = {
        "gate": "unified_bounty adapted OOF alignment gate (2026-09-22)",
        "rule": "AUC(y, VA_nl) in the npz's own (self-consistent) row order "
                "== ledger.ladder.VA.nl_mean3, to < 1e-9",
        "row_order": "results/<cell>_va_oof.npz 'ids' order (no separate join)",
        "n": int(len(y)),
        "published_VA_nl_mean3": pub_va, "assembled_VA_nl_auc": got_va,
        "abs_diff": diff, "GATE_PASS": bool(diff < 1e-9),
        "bonus_A_nl": {"published": pub_a, "assembled": got_a,
                       "diff": abs(got_a - pub_a)},
        "bonus_V_nl": {"published": pub_v, "assembled": got_v,
                       "diff": abs(got_v - pub_v)},
        "note": "pooled AUC used only as an alignment identity; never quoted "
                "as a readout result",
    }
    assert out["GATE_PASS"], json.dumps(out, indent=1)
    if write:
        (HERE / f"{cell}_oof_alignment_gate.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print("sklearn", sklearn_guard())
    for cell in CELLS:
        d = load(cell)
        print(f"\n{cell}: n={len(d['y'])} groups={len(set(d['groups'].tolist()))} "
              f"pos={d['y'].mean():.4f} A={d['A'].shape[1]} V={d['V'].shape[1]} "
              f"bank_available={d['bank_available']} dense_available={d['dense_available']}")
        print("  alignment gate:", json.dumps(d["alignment_gate"], indent=1))
