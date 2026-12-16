#!/usr/bin/env python3
"""Experiments A and B on the Stack Overflow cells that live outside the F2 fusion frame
(prereg §2, §3): so_accepted (decider = the ASKER, who marks the accepted answer) and so_votes
(community; no single decider, timing strata only).

Artifacts: VA_nl grouped-OOF from results/<cell>_va_oof.npz (ids = answer ids, groups = question
ids), T = dense-standard held-out probability on eval+test (mean over seeds) from
outputs/residual_battery/deciders/<cell>_dense_splits.csv (row_id = answer id), decider map from
outputs/residual_battery/deciders/so_askers.csv (question_id -> asker_user_id), timing covariates
from datasets/stackoverflow-votes/va/population.csv.gz (position, age_days_from_q, CreationDate,
n_answers_q; OwnerUserId = the ANSWERER).
Readouts, no refits (both scores are fixed):
  A2  seen (asker has >= 1 row in the dense TRAIN split) vs unseen asker, matched band 2-5 questions;
      per stratum AUC(T), AUC(VA_nl), gap = T - VA_nl, question-grouped bootstrap.
  A3  the same by ANSWERER (author signature).
  B2  gap within posting-position quintiles, first-vs-rest, age-since-question quintiles, and
      answer-year bins (H4 rule: within-stratum only).
Usage: python ab_se_cells.py [--cell so_accepted --cell so_votes]
"""
from __future__ import annotations

import argparse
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
POP = REPO / "datasets/stackoverflow-votes/va/population.csv.gz"
RESULTS.mkdir(parents=True, exist_ok=True)


def gboot(y, a, b, groups, n_boot, seed=12345):
    y = np.asarray(y); uq = np.unique(groups); idx_by = {g: np.flatnonzero(groups == g) for g in uq}
    rng = np.random.default_rng(seed); vals, tries = [], 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1; gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[g] for g in gs]); ys = y[idx]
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
            "gap_T_minus_VA": float(roc_auc_score(y[m], T[m]) - roc_auc_score(y[m], VA[m])), "gap_boot": gboot(y[m], T[m], VA[m], groups[m], n_boot)}


def rank_bins(key, k=5):
    ok = np.isfinite(key); r = np.empty(ok.sum()); r[np.argsort(key[ok], kind="stable")] = np.arange(ok.sum())
    lab = np.full(len(key), -1); lab[ok] = np.minimum((r * k / max(ok.sum(), 1)).astype(int), k - 1)
    return {f"q{i + 1}": lab == i for i in range(k)}


def run(cell, n_boot):
    t0 = time.time()
    z = np.load(TD / "results" / f"{cell}_va_oof.npz", allow_pickle=True)
    va = pd.DataFrame({"row_id": [str(i) for i in z["ids"]], "y_oof": z["y"].astype(int), "VA_nl": z["VA_nl"].astype(float)})
    ds = pd.read_csv(DEC / f"{cell}_dense_splits.csv"); ds["row_id"] = ds.row_id.astype(str)
    pcols = [c for c in ds.columns if c.startswith("prob_")]; ds["T_prob"] = ds[pcols].mean(axis=1)
    pop = pd.read_csv(POP, usecols=["row_id", "group", "OwnerUserId", "position", "age_days_from_q", "CreationDate", "n_answers_q", "year"])
    pop["row_id"] = pop.row_id.astype(str); pop["question_id"] = pop.group.astype(int).astype(str)
    ask = pd.read_csv(DEC / "so_askers.csv"); asker = dict(zip(ask.question_id.astype(int).astype(str), ask.asker_user_id))
    pop["asker"] = pop.question_id.map(asker)
    pop["answerer"] = pop.OwnerUserId
    df = ds.merge(pop.drop(columns=["group"]), on="row_id", how="left").merge(va, on="row_id", how="left")
    E = df[df.split.isin(["eval", "test"]) & df.VA_nl.notna() & df.T_prob.notna()].reset_index(drop=True)
    assert (E.judgement.values == E.y_oof.values).all(), f"{cell}: label mismatch"
    y = E.judgement.values.astype(int); groups = E.question_id.values.astype(str); T = E.T_prob.values; VA = E.VA_nl.values
    out = {"cell": cell, "prereg": "notes/2026-09-19__residual-identification-battery-prereg.md §2/§3", "n_E": int(len(E)), "T_seeds": pcols,
           "E_auc_T": float(roc_auc_score(y, T)), "E_auc_VA_nl": float(roc_auc_score(y, VA)), "gap_E": float(roc_auc_score(y, T) - roc_auc_score(y, VA)),
           "asker_coverage": float(E.asker.notna().mean())}
    train = df[df.split == "train"]
    if cell == "so_accepted":
        seen = set(train.asker.dropna()); nq = Counter(pop.drop_duplicates("question_id").asker.dropna())
        seen_E = E.asker.isin(seen).values; unseen_E = (E.asker.notna() & ~E.asker.isin(seen)).values
        nqE = E.asker.map(nq).fillna(0).values.astype(int); band = (nqE >= 2) & (nqE <= 5)
        out.update({"n_E_seen": int(seen_E.sum()), "n_E_unseen": int(unseen_E.sum()), "n_band_seen": int((seen_E & band).sum()), "n_band_unseen": int((unseen_E & band).sum()),
                    "questions_per_asker_E": dict(Counter(np.minimum(nqE, 6).tolist()))})
        A2 = {"all_seen": stratum(y, groups, T, VA, seen_E, n_boot), "all_unseen": stratum(y, groups, T, VA, unseen_E, n_boot),
              "band_seen": stratum(y, groups, T, VA, seen_E & band, n_boot), "band_unseen": stratum(y, groups, T, VA, unseen_E & band, n_boot)}
        if (seen_E & band).sum() >= 60 and (unseen_E & band).sum() >= 60:
            A2["band_gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, seen_E & band, unseen_E & band, n_boot)
        if seen_E.sum() >= 60 and unseen_E.sum() >= 60:
            A2["all_gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, seen_E, unseen_E, n_boot)
        out["A2"] = A2
    seenA = set(train.answerer.dropna()); sA = E.answerer.isin(seenA).values; uA = (E.answerer.notna() & ~E.answerer.isin(seenA)).values
    out["A3_answerer"] = {"seen": stratum(y, groups, T, VA, sA, n_boot), "unseen": stratum(y, groups, T, VA, uA, n_boot)}
    if sA.sum() >= 60 and uA.sum() >= 60:
        out["A3_answerer"]["gap_seen_minus_unseen"] = boot_dd(y, groups, T, VA, sA, uA, n_boot)
    B2 = {}
    pos = E.position.values.astype(float); age = E.age_days_from_q.values.astype(float); yr = E.year.values.astype(float)
    B2["position_quintile"] = {k: stratum(y, groups, T, VA, m, n_boot) for k, m in rank_bins(pos).items()}
    B2["is_first"] = {"first": stratum(y, groups, T, VA, pos == 1, n_boot), "rest": stratum(y, groups, T, VA, pos > 1, n_boot)}
    B2["age_days_quintile"] = {k: stratum(y, groups, T, VA, m, n_boot) for k, m in rank_bins(age).items()}
    B2["year"] = {str(int(v)): stratum(y, groups, T, VA, yr == v, n_boot) for v in np.unique(yr[np.isfinite(yr)])}
    out["B2"] = B2
    out["kill_rules"] = "A: attribute if unseen-decider gap < half of seen (matched band); B: attribute if the gap shrinks by more than half within posting-order strata"
    out["runtime_sec"] = time.time() - t0
    p = RESULTS / f"ab_se_{cell}.json"; p.write_text(json.dumps(out, indent=1, default=float))
    print(f"[{cell}] n_E={len(E)} T {out['E_auc_T']:.3f} VA {out['E_auc_VA_nl']:.3f} gap {out['gap_E']:+.4f} | " +
          (f"asker seen n={out['n_E_seen']} gap={out['A2']['all_seen'].get('gap_T_minus_VA')} unseen n={out['n_E_unseen']} gap={out['A2']['all_unseen'].get('gap_T_minus_VA')} | " if "A2" in out else "") +
          "pos quintile gaps " + " ".join(f"{k}:{v.get('gap_T_minus_VA', float('nan')):+.3f}" for k, v in B2["position_quintile"].items()) + f" -> {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", action="append"); ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    for c in (a.cell or ["so_accepted", "so_votes"]):
        run(c, a.n_boot)
    print("AB_SE_DONE", flush=True)
