#!/usr/bin/env python3
"""Experiment A3 (prereg §2, "full LoRA retrain with decider-grouped splits, only if A2 moves"):
so_bounty, decider = bounty offerer.  A2 was ambiguous (all-rows seen/unseen gap +.016 vs +.013,
matched band +.026 vs -.018 on n=180), so the definitive test is run: retrain the dense-standard
model on a split in which NO offerer and NO question straddles train and eval/test.

Split rule (the dd_answerer_disjoint.py convention): union-find over {question_id, offerer};
each connected component is hashed (md5("a3::" + smallest question id in the component)) to
train (< .8) / eval (< .9) / test.  Rows keep the record data.csv text verbatim.
Readout (a3_readout in d_pilot_train-style summary): on rows that are held out under BOTH splits
(record eval/test AND offerer-disjoint eval/test), compare AUC(T_record) - VA_nl vs
AUC(T_offerer) - VA_nl, question-grouped bootstrap.  If T_offerer's gap is at least half of
T_record's gap, decider signature does not explain the residual on this task.
Runs on sk3 (CPU part).  Usage: python a3_offerer_split.py [--build | --readout]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
SRC = REPO / "datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty"
OUT = REPO / "outputs/residual_battery/a3_so_bounty"
DEC = REPO / "outputs/residual_battery/deciders"


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build():
    data = pd.read_csv(SRC / "data.csv"); data["row_id"] = data.row_id.astype(str)
    pop = pd.read_csv(REPO / "datasets/stackoverflow-votes/so_bounty/population.csv.gz", usecols=["row_id", "question_id"]); pop["row_id"] = pop.row_id.astype(str)
    off = {str(r["question_id"]): (r["offerer_user_id"] or None) for r in csv.DictReader(open(DEC / "so_bounty_offerer.csv"))}
    d = data.merge(pop, on="row_id", how="left")
    d["question_id"] = d.question_id.astype(int).astype(str); d["offerer"] = d.question_id.map(off)
    uf = UF()
    for q, o in zip(d.question_id, d.offerer):
        uf.find(("q", q))
        if o:
            uf.union(("q", q), ("o", o))
    comp = {}
    for q in d.question_id.unique():
        comp.setdefault(uf.find(("q", q)), []).append(q)
    assign = {}
    for root, qs in comp.items():
        key = min(qs, key=lambda s: int(s))
        u = int(hashlib.md5(f"a3::{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        s = "train" if u < .8 else ("eval" if u < .9 else "test")
        for q in qs:
            assign[q] = s
    d["split_a3"] = d.question_id.map(assign)
    (OUT / "split").mkdir(parents=True, exist_ok=True)
    cols = ["text", "judgement", "group", "row_id"]
    d[cols].to_csv(OUT / "data.csv", index=False)
    for s in ("train", "eval", "test"):
        d.loc[d.split_a3 == s, cols].to_csv(OUT / "split" / f"{s}.csv", index=False)
    d[["row_id", "question_id", "offerer", "split_a3"]].to_csv(OUT / "split_a3_map.csv", index=False)
    sizes = {s: int((d.split_a3 == s).sum()) for s in ("train", "eval", "test")}
    tr_off = set(d.loc[d.split_a3 == "train", "offerer"].dropna())
    leak = int(d[(d.split_a3 != "train") & d.offerer.isin(tr_off)].shape[0])
    man = {"n": int(len(d)), "sizes": sizes, "n_components": len(comp), "largest_component_questions": max(len(v) for v in comp.values()),
           "offerer_straddle_rows": leak, "pos_rate": {s: float(d.loc[d.split_a3 == s, "judgement"].mean()) for s in sizes}}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1)); print(json.dumps(man)); print("A3_BUILD_DONE", flush=True)


def readout():
    from sklearn.metrics import roc_auc_score
    m = pd.read_csv(OUT / "split_a3_map.csv"); m["row_id"] = m.row_id.astype(str)
    rec = pd.read_csv(DEC / "so_bounty_dense_splits.csv"); rec["row_id"] = rec.row_id.astype(str)
    pcols = [c for c in rec.columns if c.startswith("prob_")]; rec["T_record"] = rec[pcols].mean(axis=1)
    frames = []
    for s in ("eval", "test"):
        sp = pd.read_csv(OUT / "split" / f"{s}.csv", usecols=["row_id", "judgement", "group"]); sp["row_id"] = sp.row_id.astype(str)
        p = pd.read_csv(OUT / "rm_out_seed42" / f"preds_{s}.csv"); assert len(p) == len(sp) and (p.judgement.values == sp.judgement.values).all()
        sp["T_offerer"] = p.prob.values; sp["split_a3"] = s; frames.append(sp)
    a3 = pd.concat(frames, ignore_index=True)
    z = np.load(REPO / "methods/taste_decomposition/results/so_bounty_va_oof.npz", allow_pickle=True)
    va = pd.DataFrame({"row_id": [str(i) for i in z["ids"]], "VA_nl": z["VA_nl"].astype(float)})
    both = a3.merge(rec[rec.split.isin(["eval", "test"])][["row_id", "T_record"]], on="row_id").merge(va, on="row_id").merge(m[["row_id", "question_id"]], on="row_id")
    y = both.judgement.values.astype(int); g = both.question_id.astype(str).values
    rng = np.random.default_rng(7); uq = np.unique(g); idx_by = {k: np.flatnonzero(g == k) for k in uq}
    def gap(tcol, idx):
        return roc_auc_score(y[idx], both[tcol].values[idx]) - roc_auc_score(y[idx], both.VA_nl.values[idx])
    allidx = np.arange(len(y)); vals = []
    for _ in range(2000):
        gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[k] for k in gs])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(gap("T_offerer", idx) - gap("T_record", idx))
    vals = np.array(vals)
    out = {"n_overlap_rows": int(len(y)), "n_questions": int(len(uq)),
           "auc_T_record": float(roc_auc_score(y, both.T_record)), "auc_T_offerer": float(roc_auc_score(y, both.T_offerer)), "auc_VA_nl": float(roc_auc_score(y, both.VA_nl)),
           "gap_record": float(gap("T_record", allidx)), "gap_offerer": float(gap("T_offerer", allidx)),
           "gap_offerer_minus_record": {"estimate": float(gap("T_offerer", allidx) - gap("T_record", allidx)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "p_lt_0": float((vals < 0).mean())},
           "auc_T_offerer_on_all_a3_heldout": float(roc_auc_score(a3.judgement, a3.T_offerer)),
           "kill_rule": "attribute/retitle if gap_offerer < gap_record / 2",
           "note": "T_record was trained with question-grouped splits (offerers may recur across splits); T_offerer with offerer+question-disjoint splits, single seed 42, identical recipe"}
    (OUT / "a3_readout.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out)); print("A3_READOUT_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); ap.add_argument("--readout", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.readout:
        readout()
