#!/usr/bin/env python3
"""Experiment A on the two BOUNTY cells (prereg §2): decider = the bounty OFFERER (the user who
posted the bounty and chose which answer receives it).  These cells are not in the F2 fusion
frame, so the readout uses the ledger artifacts directly:
  VA_nl  = grouped-OOF articulated score, results/<cell>_va_oof.npz (full population)
  T      = the dense-standard model's held-out probability (mean over the seeds that exist) on
           the dense eval+test rows, outputs/residual_battery/deciders/<cell>_dense_splits.csv
  E      = dense eval+test rows (T is only defined there)
Readouts (no refits; both scores are fixed):
  A2  strata by offerer exposure: seen = the offerer has >= 1 row in the dense TRAIN split;
      unseen otherwise; matched band = offerers with 2-5 bounties in the population.
      Per stratum AUC(T), AUC(VA_nl), gap = T - VA_nl, question-grouped bootstrap; seen-minus-
      unseen difference of gaps.
  A3  the same by ANSWERER (author signature; math.SE only, from mathse_posts.csv).
Usage: python a_decider_bounty.py [--cell mathse_bounty --cell so_bounty]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
RESULTS = TD / "results" / "residual_battery"
DEC = REPO / "outputs" / "residual_battery" / "deciders"
RESULTS.mkdir(parents=True, exist_ok=True)

CELLS = {
    "mathse_bounty": dict(population=REPO / "datasets/math-se/mathse_bounty/population.csv.gz",
                          offerer=DEC / "mathse_bounty_offerer.csv", posts=DEC / "mathse_posts.csv"),
    "so_bounty": dict(population=REPO / "datasets/stackoverflow-votes/so_bounty/population.csv.gz",
                      offerer=DEC / "so_bounty_offerer.csv", posts=None),
}


def gboot(y, a, b, groups, n_boot, seed=12345):
    y = np.asarray(y); uq = np.unique(groups); idx_by = {g: np.flatnonzero(groups == g) for g in uq}
    rng = np.random.default_rng(seed)
    vals, tries = [], 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1
        gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[g] for g in gs]); ys = y[idx]
        if ys.min() == ys.max():
            continue
        vals.append(roc_auc_score(ys, a[idx]) - roc_auc_score(ys, b[idx]))
    vals = np.array(vals)
    return {"estimate": float(roc_auc_score(y, a) - roc_auc_score(y, b)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_gt_0": float((vals > 0).mean()), "n_boot_used": int(len(vals))}


def boot_dd(y, groups, T, VA, m1, m0, n_boot, seed=4242):
    rng = np.random.default_rng(seed)

    def one(mask):
        uq = np.unique(groups[mask]); idx_by = {g: np.flatnonzero((groups == g) & mask) for g in uq}
        gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[g] for g in gs]); ys = y[idx]
        return None if ys.min() == ys.max() else roc_auc_score(ys, T[idx]) - roc_auc_score(ys, VA[idx])
    vals, tries = [], 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1; a, b = one(m1), one(m0)
        if a is None or b is None:
            continue
        vals.append(a - b)
    vals = np.array(vals)
    point = (roc_auc_score(y[m1], T[m1]) - roc_auc_score(y[m1], VA[m1])) - (roc_auc_score(y[m0], T[m0]) - roc_auc_score(y[m0], VA[m0]))
    return {"estimate": float(point), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "p_lt_0": float((vals < 0).mean()), "n_boot_used": int(len(vals))}


def stratum(y, groups, T, VA, m, n_boot):
    if m.sum() < 60 or y[m].min() == y[m].max():
        return {"n": int(m.sum()), "skipped": "too small or single-class"}
    return {"n": int(m.sum()), "n_groups": int(len(np.unique(groups[m]))), "pos_rate": float(y[m].mean()),
            "auc_T": float(roc_auc_score(y[m], T[m])), "auc_VA_nl": float(roc_auc_score(y[m], VA[m])),
            "gap_T_minus_VA": float(roc_auc_score(y[m], T[m]) - roc_auc_score(y[m], VA[m])),
            "gap_boot": gboot(y[m], T[m], VA[m], groups[m], n_boot)}


def run(cell, n_boot):
    t0 = time.time(); cfg = CELLS[cell]
    z = np.load(TD / "results" / f"{cell}_va_oof.npz", allow_pickle=True)
    va = pd.DataFrame({"row_id": [str(i) for i in z["ids"]], "y_oof": z["y"].astype(int), "VA_nl": z["VA_nl"].astype(float), "group_oof": [str(g) for g in z["groups"]]})
    ds = pd.read_csv(DEC / f"{cell}_dense_splits.csv"); ds["row_id"] = ds.row_id.astype(str)
    pcols = [c for c in ds.columns if c.startswith("prob_")]
    ds["T_prob"] = ds[pcols].mean(axis=1)
    pop = pd.read_csv(cfg["population"]); pop["row_id"] = pop.row_id.astype(str)
    if "answer_id" not in pop.columns:
        pop["answer_id"] = pop.row_id            # so_bounty: row_id is the answer id
    pop = pop[["row_id", "question_id", "answer_id"]]
    off = {str(r["question_id"]): (r["offerer_user_id"] or None) for r in csv.DictReader(open(cfg["offerer"]))}
    pop["offerer"] = pop.question_id.astype(str).map(off)
    df = ds.merge(pop, on="row_id", how="left").merge(va, on="row_id", how="left")
    assert df.loc[df.split.isin(["eval", "test"]), "T_prob"].notna().all(), "dense probs missing on eval/test rows"
    cov = float(df.offerer.notna().mean())
    assert (df.judgement.values == df.y_oof.values)[df.y_oof.notna()].all(), f"{cell}: label mismatch between dense split and va_oof"
    train = df[df.split == "train"]
    seen = set(train.offerer.dropna())
    nb = Counter(pop.drop_duplicates("question_id").offerer.dropna())           # bounties per offerer in the population
    E = df[df.split.isin(["eval", "test"]) & df.VA_nl.notna()].reset_index(drop=True)
    y = E.judgement.values.astype(int); groups = E.question_id.astype(str).values; T = E["T_prob"].values; VA = E.VA_nl.values
    seen_E = E.offerer.isin(seen).values; unseen_E = (E.offerer.notna() & ~E.offerer.isin(seen)).values
    nbE = E.offerer.map(nb).fillna(0).values.astype(int); band = (nbE >= 2) & (nbE <= 5)
    out = {"cell": cell, "prereg": "notes/2026-09-19__residual-identification-battery-prereg.md §2", "decider": "bounty offerer",
           "n_E": int(len(E)), "n_train": int(len(train)), "offerer_coverage": cov, "T_seeds": pcols,
           "E_auc_T": float(roc_auc_score(y, T)), "E_auc_VA_nl": float(roc_auc_score(y, VA)),
           "n_E_seen": int(seen_E.sum()), "n_E_unseen": int(unseen_E.sum()), "n_band_seen": int((seen_E & band).sum()), "n_band_unseen": int((unseen_E & band).sum()),
           "bounties_per_offerer_E": dict(Counter(np.minimum(nbE, 6).tolist())),
           "A2": {"all_seen": stratum(y, groups, T, VA, seen_E, n_boot), "all_unseen": stratum(y, groups, T, VA, unseen_E, n_boot),
                  "band_seen": stratum(y, groups, T, VA, seen_E & band, n_boot), "band_unseen": stratum(y, groups, T, VA, unseen_E & band, n_boot)}}
    if (seen_E & band).sum() >= 60 and (unseen_E & band).sum() >= 60:
        out["A2"]["band_gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, seen_E & band, unseen_E & band, n_boot)
    if seen_E.sum() >= 60 and unseen_E.sum() >= 60:
        out["A2"]["all_gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, seen_E, unseen_E, n_boot)
    if cfg["posts"] and cfg["posts"].exists():
        owner_a = {int(r["post_id"]): (r["owner_user_id"] or None) for r in csv.DictReader(open(cfg["posts"])) if r["post_type"] == "2"}
        df["answerer"] = df.answer_id.astype(int).map(owner_a)
        seenA = set(df[df.split == "train"].answerer.dropna())
        E["answerer"] = E.answer_id.astype(int).map(owner_a)
        sA = E.answerer.isin(seenA).values; uA = (E.answerer.notna() & ~E.answerer.isin(seenA)).values
        out["A3_answerer"] = {"seen": stratum(y, groups, T, VA, sA, n_boot), "unseen": stratum(y, groups, T, VA, uA, n_boot)}
        if sA.sum() >= 60 and uA.sum() >= 60:
            out["A3_answerer"]["gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, sA, uA, n_boot)
    out["kill_rule"] = "attribute/retitle if the gap on unseen deciders is < HALF the gap on seen deciders (matched band)"
    out["runtime_sec"] = time.time() - t0
    p = RESULTS / f"a_decider_{cell}.json"; p.write_text(json.dumps(out, indent=1, default=float))
    A2 = out["A2"]
    print(f"[{cell}] E n={len(E)} T {out['E_auc_T']:.3f} VA {out['E_auc_VA_nl']:.3f} | seen n={seen_E.sum()} gap={A2['all_seen'].get('gap_T_minus_VA')} "
          f"unseen n={unseen_E.sum()} gap={A2['all_unseen'].get('gap_T_minus_VA')} | band seen n={(seen_E & band).sum()} unseen n={(unseen_E & band).sum()} -> {p}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", action="append"); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    for c in (a.cell or list(CELLS)):
        run(c, a.n_boot)
    print("A_BOUNTY_DONE", flush=True)
