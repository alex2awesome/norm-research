#!/usr/bin/env python3
"""Experiment A (prereg §2): decider holdout on the accepted-answer cell(s).

Decider = the ASKER (the person who marks an answer accepted).  Every answer to one question
shares the asker, so asker identity carries no within-question discrimination by itself; what
R3 predicts is that the full model learns an asker's TASTE from that asker's other questions in
its training split.  Two readouts on the E frame (fusion/t0_rows), same frozen Layer-1 stack:

  A1  VA/VAT refit under ASKER-grouped folds vs the record QUESTION-grouped folds
      (does the articulated stack exploit asker recurrence across folds?)
  A2  T stratified by asker exposure: E rows whose asker has >= 1 row in the dense TRAIN split
      ("seen") vs none ("unseen"), matched on the asker's number of questions in the population
      (band 2-5; askers with one question are unseen by construction and are reported separately).
      Per stratum: AUC(T), AUC(c'), AUC(d'), gap = d' - c' with a question-grouped bootstrap,
      and the seen-minus-unseen difference of gaps.
  A3  (author signature, secondary) the same exposure split by ANSWERER.

Inputs: outputs/residual_battery/deciders/mathse_posts.csv (extract_se_deciders.py on sk3).
CPU only.  Usage: python a_decider.py --cell mathse_accepted_verdict [--n-boot 2000]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
RESULTS = TD / "results" / "residual_battery"
RESULTS.mkdir(parents=True, exist_ok=True)
DECIDERS = REPO / "outputs" / "residual_battery" / "deciders"


def _mod(path: Path, alias: str, extra=()):
    for p in extra:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


F2 = _mod(FUSION / "f2_deconf.py", "f2_deconf_mod")
fit_arm, gboot = F2.fit_arm, F2.gboot

CELLS = {
    "mathse_accepted_verdict": dict(
        closure="mathse_accepted", loader_arg="mathse_accepted",
        population=REPO / "datasets/math-stackexchange/v2_va/population.csv.gz",
        posts=DECIDERS / "mathse_posts.csv"),
}


def load_maps(cfg):
    pop = pd.read_csv(cfg["population"], usecols=["row_id", "question_id", "answer_id"])
    pop["row_id"] = pop.row_id.astype(str)
    q_of = dict(zip(pop.row_id, pop.question_id.astype(int)))
    a_of = dict(zip(pop.row_id, pop.answer_id.astype(int)))
    owner_q, owner_a = {}, {}
    for r in csv.DictReader(open(cfg["posts"])):
        if r["post_type"] == "1":
            owner_q[int(r["post_id"])] = r["owner_user_id"] or None
        elif r["post_type"] == "2":
            owner_a[int(r["post_id"])] = r["owner_user_id"] or None
    return q_of, a_of, owner_q, owner_a


def boot_strata_diff(y, groups, pred_d, pred_c, m1, m0, n_boot, seed=4242):
    """Bootstrap (over groups, within each stratum independently) of gap(m1) - gap(m0)."""
    rng = np.random.default_rng(seed)

    def one(mask, rs):
        uq = np.unique(groups[mask]); idx_by = {g: np.flatnonzero((groups == g) & mask) for g in uq}
        gs = rs.choice(uq, size=len(uq), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        ys = y[idx]
        if ys.min() == ys.max():
            return None
        return roc_auc_score(ys, pred_d[idx]) - roc_auc_score(ys, pred_c[idx])

    vals = []
    tries = 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1
        a, b = one(m1, rng), one(m0, rng)
        if a is None or b is None:
            continue
        vals.append(a - b)
    vals = np.array(vals)
    point = (roc_auc_score(y[m1], pred_d[m1]) - roc_auc_score(y[m1], pred_c[m1])) - \
            (roc_auc_score(y[m0], pred_d[m0]) - roc_auc_score(y[m0], pred_c[m0]))
    return {"estimate": float(point), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_lt_0": float((vals < 0).mean()), "n_boot_used": int(len(vals))}


def stratum(y, groups, T, c, d, m, n_boot):
    if m.sum() < 60 or y[m].min() == y[m].max():
        return {"n": int(m.sum()), "skipped": "too small or single-class"}
    return {"n": int(m.sum()), "n_groups": int(len(np.unique(groups[m]))), "pos_rate": float(y[m].mean()),
            "auc_T": float(roc_auc_score(y[m], T[m])), "auc_c": float(roc_auc_score(y[m], c[m])),
            "auc_d": float(roc_auc_score(y[m], d[m])),
            "gap": float(roc_auc_score(y[m], d[m]) - roc_auc_score(y[m], c[m])),
            "gap_boot": gboot(y[m], d[m], c[m], groups[m], n_boot=n_boot)}


def run(cell, n_boot):
    t0 = time.time()
    cfg = CELLS[cell]
    meta, ids_E, y, groups, dense, _t0 = F2.load_E(cell)
    family = meta["family"]
    a = F2.F2C.ADAPTERS[cell]()
    bank, nuis, join = F2.align(cell, a, ids_E, y, groups)
    bn = np.column_stack([bank, nuis])
    C = _mod(CLOSURE / cfg["closure"] / "cells.py", f"a_{cell}_cells", [CLOSURE / cfg["closure"]])
    d_all = C.load(cfg["loader_arg"])
    ids_all = [str(i) for i in d_all["ids"]]
    dsplit = np.asarray(d_all["dense_split"], dtype=object)
    q_of, a_of, owner_q, owner_a = load_maps(cfg)

    asker_all = np.array([owner_q.get(q_of.get(i), None) for i in ids_all], dtype=object)
    answerer_all = np.array([owner_a.get(a_of.get(i), None) for i in ids_all], dtype=object)
    cov_q = float(np.mean([x is not None for x in asker_all])); cov_a = float(np.mean([x is not None for x in answerer_all]))
    train = dsplit == "train"
    seen_askers = {x for x in asker_all[train] if x is not None}
    seen_answerers = {x for x in answerer_all[train] if x is not None}
    # number of distinct questions per asker in the whole population (decision count)
    qcount = Counter()
    for i in ids_all:
        u = owner_q.get(q_of.get(i));
        if u is not None:
            qcount[(u, q_of[i])] += 1
    n_q_by_asker = Counter(u for (u, _q) in qcount)
    pos = {i: k for k, i in enumerate(ids_all)}
    idxE = np.array([pos[i] for i in ids_E])
    asker_E, answerer_E = asker_all[idxE], answerer_all[idxE]
    nq_E = np.array([n_q_by_asker.get(u, 0) for u in asker_E])
    seen_E = np.array([u in seen_askers for u in asker_E]); unseen_E = np.array([u is not None and u not in seen_askers for u in asker_E])
    seenA_E = np.array([u in seen_answerers for u in answerer_E]); unseenA_E = np.array([u is not None and u not in seen_answerers for u in answerer_E])
    print(f"[{cell}] n_E={len(y)} asker coverage pop={cov_q:.3f} answerer={cov_a:.3f}; E seen-asker={seen_E.sum()} unseen={unseen_E.sum()} "
          f"| nq_E dist: {dict(Counter(np.minimum(nq_E, 6)))}", flush=True)

    # ---- A1: fold grouping ---------------------------------------------------------
    r_q = fit_arm(family, bn, dense, y, groups)                          # record: question-grouped
    ga = np.array([u if u is not None else f"__none_{g}" for u, g in zip(asker_E, groups)], dtype=object)
    r_a = fit_arm(family, bn, dense, y, ga)                               # asker-grouped
    c_q, d_q, c_a, d_a = r_q["_oof_VA_nl0"], r_q["_oof_VAT_nl0"], r_a["_oof_VA_nl0"], r_a["_oof_VAT_nl0"]
    A1 = {"question_grouped": {"c_VA_nl": r_q["VA_nl_mean"], "d_VAT_nl": r_q["VAT_nl_mean"], "gap": float(r_q["VAT_nl_mean"] - r_q["VA_nl_mean"])},
          "asker_grouped": {"c_VA_nl": r_a["VA_nl_mean"], "d_VAT_nl": r_a["VAT_nl_mean"], "gap": float(r_a["VAT_nl_mean"] - r_a["VA_nl_mean"]),
                            "n_groups": int(len(np.unique(ga)))},
          "delta_VA_nl_asker_minus_question": float(r_a["VA_nl_mean"] - r_q["VA_nl_mean"]),
          "boot_c_asker_minus_c_question_over_askers": gboot(y, c_a, c_q, ga, n_boot=n_boot),
          "T_E": float(roc_auc_score(y, dense))}

    # ---- A2: exposure strata (record folds' OOF) -------------------------------------
    band = (nq_E >= 2) & (nq_E <= 5)
    A2 = {"exposure_definition": "seen = asker has >=1 row in the dense TRAIN split; matched band = asker with 2-5 questions in the population",
          "all_seen": stratum(y, groups, dense, c_q, d_q, seen_E, n_boot),
          "all_unseen": stratum(y, groups, dense, c_q, d_q, unseen_E, n_boot),
          "single_question_askers_unseen_by_construction": stratum(y, groups, dense, c_q, d_q, unseen_E & (nq_E == 1), n_boot),
          "band_seen": stratum(y, groups, dense, c_q, d_q, seen_E & band, n_boot),
          "band_unseen": stratum(y, groups, dense, c_q, d_q, unseen_E & band, n_boot)}
    if (seen_E & band).sum() >= 60 and (unseen_E & band).sum() >= 60:
        A2["band_gap_seen_minus_unseen"] = boot_strata_diff(y, groups, d_q, c_q, seen_E & band, unseen_E & band, n_boot)
        A2["band_T_seen_minus_unseen"] = float(roc_auc_score(y[seen_E & band], dense[seen_E & band]) - roc_auc_score(y[unseen_E & band], dense[unseen_E & band]))
    if seen_E.sum() >= 60 and unseen_E.sum() >= 60:
        A2["all_gap_seen_minus_unseen"] = boot_strata_diff(y, groups, d_q, c_q, seen_E, unseen_E, n_boot)
        A2["all_T_seen_minus_unseen"] = float(roc_auc_score(y[seen_E], dense[seen_E]) - roc_auc_score(y[unseen_E], dense[unseen_E]))

    # ---- A3: author (answerer) signature, secondary -----------------------------------
    A3 = {"seen_answerer": stratum(y, groups, dense, c_q, d_q, seenA_E, n_boot),
          "unseen_answerer": stratum(y, groups, dense, c_q, d_q, unseenA_E, n_boot)}
    if seenA_E.sum() >= 60 and unseenA_E.sum() >= 60:
        A3["gap_seen_minus_unseen"] = boot_strata_diff(y, groups, d_q, c_q, seenA_E, unseenA_E, n_boot)
        A3["T_seen_minus_unseen"] = float(roc_auc_score(y[seenA_E], dense[seenA_E]) - roc_auc_score(y[unseenA_E], dense[unseenA_E]))

    out = {"cell": cell, "prereg": "notes/2026-09-19__residual-identification-battery-prereg.md §2",
           "family": family, "n_E": int(len(y)), "n_pop": int(len(ids_all)), "n_train_rows": int(train.sum()),
           "coverage": {"asker_pop": cov_q, "answerer_pop": cov_a},
           "n_E_seen_asker": int(seen_E.sum()), "n_E_unseen_asker": int(unseen_E.sum()),
           "n_E_band_seen": int((seen_E & band).sum()), "n_E_band_unseen": int((unseen_E & band).sum()),
           "A1": A1, "A2": A2, "A3": A3,
           "kill_rule": "attribute/retitle if the gap on unseen deciders is < HALF the gap on seen deciders (matched band)",
           "runtime_sec": time.time() - t0}
    p = RESULTS / f"a_decider_{cell}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"[{cell}] A1 gap q-grouped {A1['question_grouped']['gap']:+.4f} vs asker-grouped {A1['asker_grouped']['gap']:+.4f} "
          f"(VA_nl delta {A1['delta_VA_nl_asker_minus_question']:+.4f}); A2 seen n={seen_E.sum()} gap={A2['all_seen'].get('gap')} "
          f"unseen n={unseen_E.sum()} gap={A2['all_unseen'].get('gap')} | {out['runtime_sec']:.0f}s -> {p}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    for c in (args.cell or list(CELLS)):
        run(c, args.n_boot)
    print("A_DECIDER_DONE", flush=True)
