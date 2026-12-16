#!/usr/bin/env python3
"""Experiment G — does INDIVIDUAL articulated taste feed the collective residual? (2026-09-19:
how individual articulated taste contributes to the collective residual, and whether it is another
confound that a dense model fits)

Setting: bounty cells, decider = the offerer.  The pooled articulated model has ONE weight vector
for every decider.  If deciders weight the SAME stated criteria differently (individually
articulated, collectively unstated), a per-decider weighting of the bank should recover part of the
full model's advantage, and the full model's own advantage should concentrate on deciders it can
identify from the question text.  Arms (identical grouped 5-fold splits by question, HistGB with
the frozen hyperparameters, seeds {0,1,2}, on the FULL population like the ledger's VA OOF):

  VA          [V, A]                               pooled weights
  VA+id       [V, A, offerer]  offerer as a CATEGORICAL feature (>= m questions in the population,
                                else "other") -> trees can split on the decider and then on the
                                criteria = per-decider weighting (interactions) + base rate
  VA+id_lin   logistic on [V, A, one-hot(offerer)]  identity MAIN EFFECT only (base rate, no interaction)
  VAT         [V, A, T]  (T only exists on the dense eval+test rows -> this arm and the comparisons
                          below are read on E rows)
  VAT+id      [V, A, T, offerer]

Readouts on E: pooled AUC; AUC restricted to rows of prolific offerers (>= m questions); and the
WITHIN-QUESTION AUC (decision-level: does the model pick the right answer among a question's own
answers?) which is immune to base-rate effects.  Share of the gap explained by individual weighting
= (VA+id − VA) / (VAT − VA), by frame.  Group-bootstrap CI over questions.
Usage: python g_individual_taste.py --cell mathse_bounty [--min-q 5]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
RESULTS = TD / "results" / "residual_battery"
DEC = REPO / "outputs" / "residual_battery" / "deciders"
RESULTS.mkdir(parents=True, exist_ok=True)
GBM = dict(max_leaf_nodes=31, learning_rate=0.06, max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20)
SEEDS = (0, 1, 2)
CELLS = {"mathse_bounty": dict(bank=REPO / "outputs/va_gemma_banks_mathse_bounty", population=REPO / "datasets/math-se/mathse_bounty/population.csv.gz", offerer=DEC / "mathse_bounty_offerer.csv"),
         "so_bounty": dict(bank=REPO / "outputs/va_gemma_banks_so_bounty", population=REPO / "datasets/stackoverflow-votes/so_bounty/population.csv.gz", offerer=DEC / "so_bounty_offerer.csv")}


def load_bank(d):
    Xs, Vs, ids, groups = [], [], [], []
    for f in sorted(glob.glob(str(d / "*_shard*.npz"))):
        z = np.load(f, allow_pickle=True)
        Xs.append(z["X"].astype(float)); Vs.append(z["V"].astype(float))
        ids += [str(i) for i in z["ids"]]; groups += [str(g) for g in z["groups"]]
    return np.vstack(Xs), np.vstack(Vs), ids, groups


def oof_gbm(X, y, groups, cat_idx=None, seeds=SEEDS):
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    oofs = []
    for s in seeds:
        oof = np.zeros(len(y))
        for tr, te in folds:
            m = HistGradientBoostingClassifier(random_state=s, categorical_features=cat_idx, **GBM)
            m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
        oofs.append(oof)
    return np.mean(oofs, axis=0), [float(roc_auc_score(y, o)) for o in oofs]


def oof_lin(X, y, groups):
    folds = list(GroupKFold(n_splits=5).split(X, y, groups)); oof = np.zeros(len(y))
    Xf = np.where(np.isfinite(X), X, np.nan)
    for tr, te in folds:
        med = np.nanmedian(Xf[tr], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr = np.where(np.isfinite(Xf[tr]), Xf[tr], med); Xte = np.where(np.isfinite(Xf[te]), Xf[te], med)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)); m.fit(Xtr, y[tr]); oof[te] = m.predict_proba(Xte)[:, 1]
    return oof


def within_q_auc(y, p, groups):
    """Mean AUC inside questions that have both classes (decision-level readout)."""
    df = pd.DataFrame({"y": y, "p": p, "g": groups}); vals = []
    for _, g in df.groupby("g"):
        if g.y.nunique() == 2:
            vals.append(roc_auc_score(g.y, g.p))
    return float(np.mean(vals)), len(vals)


def gboot_delta(y, a, b, groups, n_boot=2000, seed=11):
    uq = np.unique(groups); idx_by = {g: np.flatnonzero(groups == g) for g in uq}; rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[g] for g in gs])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    vals = np.array(vals); return {"estimate": float(roc_auc_score(y, a) - roc_auc_score(y, b)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def run(cell, min_q):
    t0 = time.time(); cfg = CELLS[cell]
    A, V, ids, groups = load_bank(cfg["bank"])
    pop = pd.read_csv(cfg["population"]); pop["row_id"] = pop.row_id.astype(str)
    pos = {i: k for k, i in enumerate(ids)}
    pop = pop[pop.row_id.isin(pos)].copy(); order = np.array([pos[i] for i in pop.row_id]); A, V = A[order], V[order]
    ids = pop.row_id.tolist(); groups = pop.question_id.astype(str).values; y = pop.judgement.astype(int).values
    off = {str(r["question_id"]): (r["offerer_user_id"] or None) for r in csv.DictReader(open(cfg["offerer"]))}
    offerer = pop.question_id.astype(str).map(off)
    nq = Counter(pop.drop_duplicates("question_id").question_id.astype(str).map(off).dropna())
    prolific = offerer.map(nq).fillna(0).values >= min_q
    cat = np.where(prolific, offerer.fillna("other"), "other")
    codes, uniq = pd.factorize(cat)
    ds = pd.read_csv(DEC / f"{cell}_dense_splits.csv"); ds["row_id"] = ds.row_id.astype(str)
    pc = [c for c in ds.columns if c.startswith("prob_")]; ds["T"] = ds[pc].mean(axis=1)
    T = pop[["row_id"]].merge(ds[ds.split.isin(["eval", "test"])][["row_id", "T"]], on="row_id", how="left")["T"].values
    E = np.isfinite(T)
    print(f"[{cell}] rows {len(y)} A {A.shape[1]} V {V.shape[1]} offerers {len(nq)} prolific(>= {min_q} q) {len(uniq) - 1} covering {prolific.mean():.1%} rows; E rows {E.sum()}", flush=True)

    base = np.column_stack([V, A]); base_id = np.column_stack([base, codes.astype(float)])
    cat_idx = [base.shape[1]]
    oof_va, s_va = oof_gbm(base, y, groups)
    oof_vaid, s_vaid = oof_gbm(base_id, y, groups, cat_idx=cat_idx)
    onehot = np.zeros((len(y), len(uniq))); onehot[np.arange(len(y)), codes] = 1.0
    oof_lin_va = oof_lin(base, y, groups); oof_lin_vaid = oof_lin(np.column_stack([base, onehot]), y, groups)
    # T-side arms on E only (same grouped folds restricted to E)
    yE, gE = y[E], groups[E]
    oof_vat, s_vat = oof_gbm(np.column_stack([base[E], T[E]]), yE, gE)
    oof_vatid, s_vatid = oof_gbm(np.column_stack([base_id[E], T[E]]), yE, gE, cat_idx=cat_idx)
    oof_t_id, s_tid = oof_gbm(np.column_stack([T[E], codes[E].astype(float)]), yE, gE, cat_idx=[1])

    def block(mask_name, m):
        mE = m[E]
        out = {"n": int(m.sum()),
               "VA": float(roc_auc_score(y[m], oof_va[m])), "VA+id": float(roc_auc_score(y[m], oof_vaid[m])),
               "VA_lin": float(roc_auc_score(y[m], oof_lin_va[m])), "VA_lin+id": float(roc_auc_score(y[m], oof_lin_vaid[m])),
               "T": float(roc_auc_score(yE[mE], T[E][mE])), "T+id": float(roc_auc_score(yE[mE], oof_t_id[mE])),
               "VAT": float(roc_auc_score(yE[mE], oof_vat[mE])), "VAT+id": float(roc_auc_score(yE[mE], oof_vatid[mE])),
               "VA_onE": float(roc_auc_score(yE[mE], oof_va[E][mE])), "VA+id_onE": float(roc_auc_score(yE[mE], oof_vaid[E][mE]))}
        out["gap_VAT_minus_VA_onE"] = out["VAT"] - out["VA_onE"]
        out["individual_weighting_VA+id_minus_VA_onE"] = out["VA+id_onE"] - out["VA_onE"]
        out["share_of_gap_recovered_by_individual_weighting"] = float(out["individual_weighting_VA+id_minus_VA_onE"] / out["gap_VAT_minus_VA_onE"]) if abs(out["gap_VAT_minus_VA_onE"]) > 1e-6 else None
        out["boot_VA+id_minus_VA_onE"] = gboot_delta(yE[mE], oof_vaid[E][mE], oof_va[E][mE], gE[mE])
        out["boot_VAT+id_minus_VAT"] = gboot_delta(yE[mE], oof_vatid[mE], oof_vat[mE], gE[mE])
        w = {}
        for nm, p_all, p_E in (("VA", oof_va, None), ("VA+id", oof_vaid, None), ("T", None, T[E]), ("VAT", None, oof_vat), ("VAT+id", None, oof_vatid)):
            if p_all is not None:
                w[nm] = within_q_auc(y[m], p_all[m], groups[m])
            else:
                w[nm] = within_q_auc(yE[mE], p_E[mE], gE[mE])
        out["within_question_auc"] = {k: {"auc": v[0], "n_questions": v[1]} for k, v in w.items()}
        return out

    res = {"cell": cell, "min_q": min_q, "n_rows": int(len(y)), "n_E": int(E.sum()), "n_prolific_offerers": int(len(uniq) - 1),
           "seed_aucs": {"VA": s_va, "VA+id": s_vaid, "VAT": s_vat, "VAT+id": s_vatid, "T+id": s_tid},
           "all_rows": block("all", np.ones(len(y), dtype=bool)), "prolific_offerer_rows": block("prolific", prolific),
           "question": "does per-decider weighting of the same criteria recover the full model's advantage?",
           "runtime_sec": time.time() - t0}
    p = RESULTS / f"g_individual_taste_{cell}.json"; p.write_text(json.dumps(res, indent=1, default=float))
    a, pr = res["all_rows"], res["prolific_offerer_rows"]
    print(f"[{cell}] ALL(E): VA {a['VA_onE']:.4f} VA+id {a['VA+id_onE']:.4f} T {a['T']:.4f} VAT {a['VAT']:.4f} VAT+id {a['VAT+id']:.4f} | gap {a['gap_VAT_minus_VA_onE']:+.4f} indiv {a['individual_weighting_VA+id_minus_VA_onE']:+.4f} share {a['share_of_gap_recovered_by_individual_weighting']}", flush=True)
    print(f"[{cell}] PROLIFIC(E n={pr['n']}): VA {pr['VA_onE']:.4f} VA+id {pr['VA+id_onE']:.4f} T {pr['T']:.4f} VAT {pr['VAT']:.4f} VAT+id {pr['VAT+id']:.4f} | gap {pr['gap_VAT_minus_VA_onE']:+.4f} indiv {pr['individual_weighting_VA+id_minus_VA_onE']:+.4f} share {pr['share_of_gap_recovered_by_individual_weighting']} | within-q: " +
          " ".join(f"{k}={v['auc']:.3f}" for k, v in pr["within_question_auc"].items()) + f" -> {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", action="append"); ap.add_argument("--min-q", type=int, default=5)
    a = ap.parse_args()
    for c in (a.cell or list(CELLS)):
        run(c, a.min_q)
    print("G_DONE", flush=True)
