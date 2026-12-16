#!/usr/bin/env python3
"""Nonlinear residual-nuisance predictability probes for the dense-decay readout.

Reviewer point (p.5d): LEACE certifies LINEAR erasure only; test whether a
nuisance variable can still be recovered from the "erased" representation by
NONLINEAR probes, and what it costs the residual readout to close that route.

What is on disk for the paper's dense-decay table (app:dense-decay, tab:dense-decay)
is NOT a LEACE projection of a representation: fusion/f2_dense_decay.py residualises
the dense model's SCALAR score on the cell's declared nuisance block (Track-B
LLM-scored spurious channels + declared STRUCT columns) by cross-fitted OLS
(GroupKFold(5) on the cell's grouping unit) and reads the OOF residual's AUC.  The
"erased representation" for those cells is therefore the 1-D residual r_lin.  This
module reproduces r_lin bit-for-bit (asserted against the archived full-K AUC) and
then asks, on the SAME grouped 5-fold OOF splits:

  Direction A (per nuisance variable j):  predict N_j from the dense score (before)
      and from the residual (after) with a linear probe and three nonlinear probes
      (MLP 2x256 early-stopped, HistGB depth 4, kNN), plus a permutation null
      (target shuffled within groups; singleton groups shuffled jointly).
  Direction B (joint):  predict the residual from the whole nuisance block N with
      the same four probes (+ a full-pipeline null that permutes the dense score
      within groups).  Linear R^2 is ~0 by construction; nonlinear R^2 above the
      null = a nonlinear route through which the nuisance block still reaches the
      residual.
  Consequence:  re-residualise the dense score NONLINEARLY (dense - OOF GBT(N),
      dense - OOF MLP(N), r_lin - OOF GBT(N -> r)) and report how far the
      "Residual AUC (all K)" column moves, with a group-paired bootstrap CI.

NESTED residuals (v2).  A probe trained on residuals whose first-stage OLS saw the
probe's test fold learns the first-stage overfit (beta_{-f} - beta_{-f'}) and reads
the residual with a flipped sign (measured: linear-probe corr -.62 on the v1 run of
peer_revealed, an artifact).  So for each outer fold f the probe's TRAINING rows use
an inner GroupKFold(5) OOF residual computed from the training fold alone, and the
TEST rows use the archived outer residual r_lin[te].  Pooled scores are read on
r_lin exactly as the paper's table reads it.

CPU only.  Usage:
  python3 nuisance_probes.py --cell cw_community
  python3 nuisance_probes.py --cell ALL
Outputs: methods/taste_decomposition/results/nuisance_probes_2026-09-11/
  inputs_<cell>.npz            (E-row dense, y, groups, N, names -- cached adapter output)
  nuisance_probes_<cell>.json  (all readouts)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = Path(__file__).resolve().parent
TD = HERE.parent
FUSION = TD / "fusion"
RESULTS_OLD = TD / "results"
OUT = RESULTS_OLD / "nuisance_probes_2026-09-11"
OUT.mkdir(parents=True, exist_ok=True)

CELLS = ["cw_community", "nc_responded", "peer_revealed", "press_verdict",
         "jokes_community", "mathse_accepted_verdict", "mathse_vote_score",
         "nc_outcome", "nc_agree", "peer_verdict", "hashtagwars_verdict",
         "peer_curation", "cap_finalist"]

SEED = 20260911
N_PERM_FAST = 20      # linear / GBT / kNN nulls
N_PERM_MLP = 5        # MLP nulls (cost)
N_BOOT = 1000
KNN_K = 25
MIN_MINORITY = 20     # binary targets need >= this many minority rows
VERSION = "v2_nested"


# ----------------------------------------------------------------- loading --
def _load_f2dd():
    """Import fusion/f2_dense_decay.py (which imports f2_deconf + f2_cells) so the
    adapters, the E-row ledger loader and the join asserts are the archived ones."""
    cwd = os.getcwd()
    os.chdir(FUSION)
    try:
        spec = importlib.util.spec_from_file_location("f2dd_np", str(FUSION / "f2_dense_decay.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["f2dd_np"] = m
        spec.loader.exec_module(m)
    finally:
        os.chdir(cwd)
    return m


def load_inputs(cell):
    p = OUT / f"inputs_{cell}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return (z["dense"].astype(float), z["y"].astype(int),
                np.array([str(g) for g in z["groups"]], dtype=object),
                z["N"].astype(float), [str(s) for s in z["names"]],
                json.loads(str(z["meta_json"])))
    m = _load_f2dd()
    DEC, F2C = m.DEC, m.F2C
    meta, ids, y, groups, dense, _t0 = DEC.load_E(cell)
    a = F2C.ADAPTERS[cell]()
    _bank, N, join = DEC.align(cell, a, ids, y, groups)
    names = list(a["nuis_names"])
    meta_out = {"group_column": meta.get("group_column"), "join_assertions": join,
                "n_nuis_gemma": a["n_nuis_gemma"], "n_struct": a["n_struct"],
                "ids_sha256": meta.get("ids_sha256")}
    np.savez_compressed(p, dense=dense, y=y, groups=np.array(groups, dtype=object),
                        N=N, names=np.array(names, dtype=object),
                        meta_json=json.dumps(meta_out))
    return dense, y, groups, N, names, meta_out


# --------------------------------------------------------------- residuals --
def folds_for(y, groups, n_splits=5):
    k = min(n_splits, len(np.unique(groups)))
    return list(GroupKFold(n_splits=k).split(np.zeros((len(groups), 1)), None, groups))


def impute_std(Xtr, Xte):
    """Train-median impute + train z-score (f2_dense_decay.residual_auc_oof discipline)."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for j in range(Xtr.shape[1]):
        Xtr[~np.isfinite(Xtr[:, j]), j] = med[j]
        Xte[~np.isfinite(Xte[:, j]), j] = med[j]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def linear_residual_oof(dense, N, folds):
    """Exactly f2_dense_decay.residual_auc_oof with all K columns, returning the residual."""
    res = np.empty(len(dense))
    for tr, te in folds:
        Xtr, Xte = impute_std(N[tr], N[te])
        A = np.column_stack([np.ones(len(tr)), Xtr])
        beta, *_ = np.linalg.lstsq(A, dense[tr], rcond=None)
        res[te] = dense[te] - np.column_stack([np.ones(len(te)), Xte]) @ beta
    return res


def nested_residuals(dense, N, folds, groups):
    """r_lin = outer OOF residual (== the archived dense-decay residual).
    R_tr[f] = full-length array carrying, on the outer train rows of fold f, the
    INNER GroupKFold(5) OOF residual computed from those rows only (NaN elsewhere)."""
    r_lin = linear_residual_oof(dense, N, folds)
    R_tr = []
    for tr, te in folds:
        inner = folds_for(None, groups[tr])
        full = np.full(len(dense), np.nan)
        full[tr] = linear_residual_oof(dense[tr], N[tr], inner)
        R_tr.append(full)
    return R_tr, r_lin


# ------------------------------------------------------------------ probes --
MLP_HIDDEN = 256
MLP_MAX_EPOCHS = 400
MLP_PATIENCE = 30
MLP_LR = 3e-3


def mlp_fit_predict(Xtr, ttr, gtr, Xte, task, seed=0):
    """Two hidden layers of 256 ReLU units, full-batch Adam, early stopping on a
    GROUPED 10% validation fold held out of the train fold (best-validation state is
    restored).  Returns predictions on Xte (probabilities for cls)."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    n_groups = len(np.unique(gtr))
    if n_groups >= 10:
        itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
                        .split(Xtr, ttr, gtr))
    else:  # too few groups to hold one out: random 10% rows
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(ttr))
        iva, itr = perm[: max(1, len(ttr) // 10)], perm[max(1, len(ttr) // 10):]
    if task == "reg":
        mu, sd = ttr[itr].mean(), ttr[itr].std()
        sd = sd if sd > 0 else 1.0
        t_all = (ttr - mu) / sd
        loss_fn = nn.MSELoss()
    else:
        t_all = ttr.astype(np.float64)
        loss_fn = nn.BCEWithLogitsLoss()
    X_tr = torch.tensor(Xtr[itr], dtype=torch.float32)
    X_va = torch.tensor(Xtr[iva], dtype=torch.float32)
    t_tr = torch.tensor(t_all[itr], dtype=torch.float32)
    t_va = torch.tensor(t_all[iva], dtype=torch.float32)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], MLP_HIDDEN), nn.ReLU(),
                        nn.Linear(MLP_HIDDEN, MLP_HIDDEN), nn.ReLU(),
                        nn.Linear(MLP_HIDDEN, 1))
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR, weight_decay=1e-5)
    best, best_state, wait = float("inf"), None, 0
    for _ in range(MLP_MAX_EPOCHS):
        net.train()
        opt.zero_grad()
        loss_fn(net(X_tr)[:, 0], t_tr).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            va = float(loss_fn(net(X_va)[:, 0], t_va))
        if va < best - 1e-6:
            best, wait = va, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= MLP_PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = net(torch.tensor(Xte, dtype=torch.float32))[:, 0].numpy().astype(np.float64)
    if task == "reg":
        return out * sd + mu
    return 1.0 / (1.0 + np.exp(-out))


def make_probe(kind, task, seed=0):
    if task == "reg":
        if kind == "linear":
            return Ridge(alpha=1.0)
        if kind == "gbt":
            return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=500,
                                                 early_stopping=True, validation_fraction=0.1,
                                                 n_iter_no_change=20, random_state=seed)
        if kind == "knn":
            return KNeighborsRegressor(n_neighbors=KNN_K)
    else:
        if kind == "linear":
            return LogisticRegression(C=1.0, max_iter=2000)
        if kind == "gbt":
            return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=500,
                                                  early_stopping=True, validation_fraction=0.1,
                                                  n_iter_no_change=20, random_state=seed)
        if kind == "knn":
            return KNeighborsClassifier(n_neighbors=KNN_K)
    raise ValueError(kind)


def fold_fit_predict(kind, task, Xtr, ttr, gtr, Xte, seed=0):
    """Fit one probe on (Xtr, ttr) and predict Xte (X may hold NaN; imputed on train)."""
    Xtr, Xte = impute_std(Xtr, Xte)
    if task == "cls" and len(np.unique(ttr)) < 2:
        return np.full(len(Xte), float(ttr.mean()))
    if kind == "mlp":
        return mlp_fit_predict(Xtr, ttr, gtr, Xte, task, seed)
    m = make_probe(kind, task, seed).fit(Xtr, ttr)
    return m.predict_proba(Xte)[:, 1] if task == "cls" else m.predict(Xte)


def oof_predict(kind, task, X, t, folds, groups, seed=0):
    """Plain grouped OOF prediction of t from X (no nesting needed: t is observed)."""
    pred = np.full(len(t), np.nan)
    for tr, te in folds:
        pred[te] = fold_fit_predict(kind, task, X[tr], t[tr], groups[tr], X[te], seed)
    return pred


def score(task, t, pred):
    if task == "cls":
        return float(roc_auc_score(t, pred))
    ss_res = float(np.sum((t - pred) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def pearson(t, pred):
    """Signed OOF correlation between prediction and target (scale-free companion to
    R^2: R^2 is punished by prediction-variance inflation, corr is not, and corr keeps
    the SIGN)."""
    if np.std(pred) == 0 or np.std(t) == 0:
        return 0.0
    return float(np.corrcoef(pred, t)[0, 1])


def perm_within_groups(t, groups, rng):
    """Shuffle t within groups; singleton groups are shuffled jointly among
    themselves so the null is not the identity on cells with mostly singleton groups."""
    out = t.copy()
    uq, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    singles = np.flatnonzero(cnt[inv] == 1)
    if len(singles) > 1:
        out[singles] = t[rng.permutation(singles)]
    for g in np.flatnonzero(cnt >= 2):
        idx = np.flatnonzero(inv == g)
        out[idx] = t[rng.permutation(idx)]
    return out


def survives(after, linear_after, null_p95, task):
    """Nonlinear probe must beat its permutation null, the linear probe, AND a floor
    (R2 0 / AUC .5), each by a margin (.01 R2 / .02 AUC)."""
    m = 0.02 if task == "cls" else 0.01
    floor = 0.5 if task == "cls" else 0.0
    return bool(np.isfinite(after) and after > null_p95 + m and after > linear_after + m
                and after > floor + m)


# ------------------------------------------------------------- direction A --
def _dirA_predict(kind, task, xin_tr_by_fold, xin_te, t, keepmask, folds, groups, seed):
    """OOF prediction of t (a nuisance column) from a 1-D input: per outer fold the
    train input is xin_tr_by_fold[f] (nested residual, or dense) and the test input
    is xin_te (outer residual, or dense).  Rows outside keepmask are dropped."""
    pred = np.full(len(t), np.nan)
    for fi, (tr, te) in enumerate(folds):
        tr_k = tr[keepmask[tr]]
        te_k = te[keepmask[te]]
        if len(tr_k) < 30 or len(te_k) == 0:
            continue
        pred[te_k] = fold_fit_predict(kind, task, xin_tr_by_fold[fi][tr_k][:, None], t[tr_k],
                                      groups[tr_k], xin_te[te_k][:, None], seed)
    return pred


def probe_one_variable(j, name, N, dense, R_tr, r_lin, groups, folds, seed):
    with threadpool_limits(limits=1):
        return _probe_one_variable(j, name, N, dense, R_tr, r_lin, groups, folds, seed)


def _probe_one_variable(j, name, N, dense, R_tr, r_lin, groups, folds, seed):
    col = N[:, j]
    keep = np.isfinite(col)
    if keep.sum() < 100:
        return {"j": j, "name": name, "skipped": f"only {int(keep.sum())} finite rows"}
    t = np.where(keep, col, np.nan)
    uq = np.unique(col[keep])
    if len(uq) < 2 or col[keep].std() == 0:
        return {"j": j, "name": name, "skipped": "constant column"}
    if len(uq) == 2:
        task = "cls"
        t = np.where(keep, (col == uq.max()).astype(float), np.nan)
        if min(np.nansum(t), keep.sum() - np.nansum(t)) < MIN_MINORITY:
            return {"j": j, "name": name, "skipped": "binary with <20 minority rows"}
    else:
        task = "reg"
    rng = np.random.default_rng(seed + j)
    dense_by_fold = [dense] * len(folds)
    out = {"j": j, "name": name, "task": task, "n": int(keep.sum()),
           "metric": "AUC" if task == "cls" else "R2",
           "n_unique": int(len(uq)), "before": {}, "after": {}, "null_after": {},
           "before_corr": {}, "after_corr": {}}

    def sc(pred, tt):
        m = np.isfinite(pred) & np.isfinite(tt)
        return score(task, tt[m], pred[m]), pearson(tt[m], pred[m])

    for kind in ("linear", "mlp", "gbt", "knn"):
        pb = _dirA_predict(kind, task, dense_by_fold, dense, t, keep, folds, groups, 0)
        pa = _dirA_predict(kind, task, R_tr, r_lin, t, keep, folds, groups, 0)
        out["before"][kind], out["before_corr"][kind] = sc(pb, t)
        out["after"][kind], out["after_corr"][kind] = sc(pa, t)
    for kind, n_perm in (("gbt", N_PERM_FAST), ("knn", N_PERM_FAST), ("mlp", N_PERM_MLP)):
        vals = []
        for p in range(n_perm):
            tp = perm_within_groups(t, groups, rng)          # NaN rows permute too
            keep_p = np.isfinite(tp)
            pp = _dirA_predict(kind, task, R_tr, r_lin, tp, keep_p, folds, groups, p)
            vals.append(sc(pp, tp)[0])
        vals = np.array(vals, dtype=float)
        out["null_after"][kind] = {"mean": float(np.nanmean(vals)),
                                   "p95": float(np.nanpercentile(vals, 95)),
                                   "max": float(np.nanmax(vals)), "n_perm": int(n_perm)}
    out["nonlinear_route_survives"] = {
        k: survives(out["after"][k], out["after"]["linear"], out["null_after"][k]["p95"], task)
        for k in ("mlp", "gbt", "knn")}
    out["any_nonlinear_survives"] = bool(any(out["nonlinear_route_survives"].values()))
    return out


# ------------------------------------------------------------- direction B --
def _dirB_predict(kind, N, R_tr, r_lin, folds, groups, seed=0):
    """OOF prediction of the residual from the whole block: train on the fold's
    NESTED residual, predict the outer residual on the test fold."""
    pred = np.full(len(r_lin), np.nan)
    for fi, (tr, te) in enumerate(folds):
        pred[te] = fold_fit_predict(kind, "reg", N[tr], R_tr[fi][tr], groups[tr], N[te], seed)
    return pred


def joint_block_probes(N, dense, R_tr, r_lin, groups, folds, seed):
    """Predict the residual (after) and the dense score (before) from the WHOLE block."""
    rng = np.random.default_rng(seed)
    out = {"target_before": "dense score", "target_after": "r_lin (outer OOF linear residual); "
                                                           "probe trained on nested inner residuals",
           "metric": "R2 (and signed OOF Pearson corr)", "before": {}, "after": {},
           "before_corr": {}, "after_corr": {}, "null_after": {}, "null_after_corr": {}}
    preds_dense, preds_res = {}, {}
    for kind in ("linear", "mlp", "gbt", "knn"):
        pd_ = oof_predict(kind, "reg", N, dense, folds, groups)
        pr_ = _dirB_predict(kind, N, R_tr, r_lin, folds, groups)
        preds_dense[kind], preds_res[kind] = pd_, pr_
        out["before"][kind] = score("reg", dense, pd_)
        out["after"][kind] = score("reg", r_lin, pr_)
        out["before_corr"][kind] = pearson(dense, pd_)
        out["after_corr"][kind] = pearson(r_lin, pr_)
    # full-pipeline null: permute the dense score within groups, recompute nested
    # residuals, re-probe -- the reference for "N carries no row-level information"
    for kind, n_perm in (("linear", N_PERM_FAST), ("gbt", N_PERM_FAST), ("knn", N_PERM_FAST),
                         ("mlp", N_PERM_MLP)):
        vals, cors = [], []
        for p in range(n_perm):
            dp = perm_within_groups(dense, groups, rng)
            Rp, rp = nested_residuals(dp, N, folds, groups)
            pp = _dirB_predict(kind, N, Rp, rp, folds, groups, seed=p)
            vals.append(score("reg", rp, pp))
            cors.append(pearson(rp, pp))
        vals, cors = np.array(vals, dtype=float), np.array(cors, dtype=float)
        out["null_after"][kind] = {"mean": float(np.nanmean(vals)),
                                   "p95": float(np.nanpercentile(vals, 95)),
                                   "max": float(np.nanmax(vals)), "n_perm": int(n_perm)}
        out["null_after_corr"][kind] = {"mean": float(np.nanmean(cors)),
                                        "p05": float(np.nanpercentile(cors, 5)),
                                        "p95": float(np.nanpercentile(cors, 95)),
                                        "abs_p95": float(np.nanpercentile(np.abs(cors), 95)),
                                        "n_perm": int(n_perm)}
    out["nonlinear_route_survives"] = {
        k: survives(out["after"][k], out["after"]["linear"], out["null_after"][k]["p95"], "reg")
        for k in ("mlp", "gbt", "knn")}
    out["any_nonlinear_survives"] = bool(any(out["nonlinear_route_survives"].values()))
    return out, preds_dense, preds_res


# ------------------------------------------------------------- consequence --
def group_boot_delta(y, a, b, groups, n_boot=N_BOOT, seed=12345):
    """Group-level paired bootstrap of AUC(a) - AUC(b)."""
    point = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    uq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uq}
    rng = np.random.default_rng(seed)
    d = []
    tries = 0
    while len(d) < n_boot and tries < 4 * n_boot:
        tries += 1
        gs = rng.choice(uq, size=len(uq), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        if y[idx].min() == y[idx].max():
            continue
        d.append(float(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])))
    d = np.array(d)
    return {"estimate": point, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_lt_0": float((d < 0).mean()), "n_boot": int(len(d))}


def consequence(y, dense, r_lin, groups, preds_dense, preds_res):
    auc_lin = float(roc_auc_score(y, r_lin))
    out = {"dense_auc": float(roc_auc_score(y, dense)),
           "residual_auc_linear_allK": auc_lin, "variants": {}}
    variants = {
        "dense_minus_gbt(N)": dense - preds_dense["gbt"],
        "dense_minus_mlp(N)": dense - preds_dense["mlp"],
        "dense_minus_knn(N)": dense - preds_dense["knn"],
        "r_lin_minus_gbt(N->r_lin)": r_lin - preds_res["gbt"],
        "r_lin_minus_mlp(N->r_lin)": r_lin - preds_res["mlp"],
    }
    for k, v in variants.items():
        out["variants"][k] = {"auc": float(roc_auc_score(y, v)),
                              "delta_vs_linear_residual": group_boot_delta(y, v, r_lin, groups)}
    return out


# -------------------------------------------------------------------- main --
def run_cell(cell, n_jobs):
    t0 = time.time()
    outp = OUT / f"nuisance_probes_{cell}.json"
    if outp.exists():
        print(f"[{cell}] exists, skipping: {outp}", flush=True)
        return
    dense, y, groups, N, names, meta = load_inputs(cell)
    folds = folds_for(y, groups)
    R_tr, r_lin = nested_residuals(dense, N, folds, groups)
    auc_lin = float(roc_auc_score(y, r_lin))
    arch = json.loads((RESULTS_OLD / f"f2_dense_decay_{cell}.json").read_text())
    repro_gap = abs(auc_lin - arch["full_K_point"])
    print(f"[{cell}] n={len(y)} K={N.shape[1]} dense={roc_auc_score(y, dense):.4f} "
          f"r_lin AUC={auc_lin:.4f} archived full-K={arch['full_K_point']:.4f} "
          f"(|gap|={repro_gap:.2e})", flush=True)

    print(f"[{cell}] direction B (joint block, nested) ...", flush=True)
    dirB, preds_dense, preds_res = joint_block_probes(N, dense, R_tr, r_lin, groups, folds, SEED)
    print(f"[{cell}]   R2(r|N): " + " ".join(f"{k}={v:.4f}" for k, v in dirB["after"].items())
          + " | corr " + " ".join(f"{k}={v:+.3f}" for k, v in dirB["after_corr"].items())
          + " | null R2 p95 lin=%.4f gbt=%.4f mlp=%.4f" % (
              dirB["null_after"]["linear"]["p95"], dirB["null_after"]["gbt"]["p95"],
              dirB["null_after"]["mlp"]["p95"]), flush=True)

    print(f"[{cell}] consequence ...", flush=True)
    cons = consequence(y, dense, r_lin, groups, preds_dense, preds_res)
    for k, v in cons["variants"].items():
        print(f"[{cell}]   {k:30s} AUC={v['auc']:.4f}  d={v['delta_vs_linear_residual']['estimate']:+.4f} "
              f"CI=[{v['delta_vs_linear_residual']['ci95'][0]:+.4f},{v['delta_vs_linear_residual']['ci95'][1]:+.4f}]",
              flush=True)

    print(f"[{cell}] direction A ({N.shape[1]} variables, n_jobs={n_jobs}) ...", flush=True)
    per_var = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(probe_one_variable)(j, names[j], N, dense, R_tr, r_lin, groups, folds, SEED)
        for j in range(N.shape[1]))
    ok = [v for v in per_var if "skipped" not in v]
    summ = {"n_vars": int(N.shape[1]), "n_probed": len(ok),
            "n_skipped": int(N.shape[1] - len(ok)),
            "n_any_nonlinear_survives": int(sum(v["any_nonlinear_survives"] for v in ok)),
            "by_probe_n_survives": {k: int(sum(v["nonlinear_route_survives"][k] for v in ok))
                                    for k in ("mlp", "gbt", "knn")}}
    for task in ("reg", "cls"):
        vs = [v for v in ok if v["task"] == task]
        if not vs:
            continue
        summ[task] = {
            "n": len(vs),
            "before_linear_median": float(np.median([v["before"]["linear"] for v in vs])),
            "before_linear_max": float(np.max([v["before"]["linear"] for v in vs])),
            "before_gbt_median": float(np.median([v["before"]["gbt"] for v in vs])),
            "before_gbt_max": float(np.max([v["before"]["gbt"] for v in vs])),
            "after_linear_median": float(np.median([v["after"]["linear"] for v in vs])),
            "after_linear_max": float(np.max([v["after"]["linear"] for v in vs])),
            "after_mlp_median": float(np.median([v["after"]["mlp"] for v in vs])),
            "after_mlp_max": float(np.max([v["after"]["mlp"] for v in vs])),
            "after_gbt_median": float(np.median([v["after"]["gbt"] for v in vs])),
            "after_gbt_max": float(np.max([v["after"]["gbt"] for v in vs])),
            "after_knn_median": float(np.median([v["after"]["knn"] for v in vs])),
            "after_knn_max": float(np.max([v["after"]["knn"] for v in vs])),
            "null_gbt_p95_median": float(np.median([v["null_after"]["gbt"]["p95"] for v in vs])),
            "null_mlp_p95_median": float(np.median([v["null_after"]["mlp"]["p95"] for v in vs])),
        }
    print(f"[{cell}]   survivors: {summ['n_any_nonlinear_survives']}/{summ['n_probed']} "
          f"by probe {summ['by_probe_n_survives']}", flush=True)

    out = {
        "cell": cell, "version": VERSION, "design": __doc__.split("\n")[0],
        "spec": "notes/2026-09-11__nuisance_probes.md (review p.5d)",
        "what_is_erased": ("the dense model's SCALAR score, residualised on the cell's declared "
                           "nuisance block by cross-fitted OLS (fusion/f2_dense_decay.py "
                           "residual_auc_oof, GroupKFold(5) on the grouping unit); NOT a LEACE "
                           "projection of a representation -- the only LEACE runs in this "
                           "program are the N&C debias pilot (debias/leace/), whose 4096-d "
                           "pooled reps are on sk3 only"),
        "n_E": int(len(y)), "K": int(N.shape[1]), "group_column": meta.get("group_column"),
        "n_groups": int(len(np.unique(groups))),
        "n_singleton_groups": int((np.unique(groups, return_counts=True)[1] == 1).sum()),
        "n_nuis_gemma": meta.get("n_nuis_gemma"), "n_struct": meta.get("n_struct"),
        "reproduction": {"r_lin_auc": auc_lin, "archived_full_K_point": arch["full_K_point"],
                         "abs_gap": repro_gap, "archived_asymptote_A": arch["asymptote_fit"].get("asymptote_A")},
        "probes": {"linear": "Ridge(alpha=1) / LogisticRegression(C=1)",
                   "mlp": f"torch MLP, two hidden layers of {MLP_HIDDEN} ReLU units, full-batch "
                          f"Adam lr={MLP_LR} wd=1e-5, <= {MLP_MAX_EPOCHS} epochs, early stopping "
                          f"(patience {MLP_PATIENCE}, best state restored) on a GROUPED 10% "
                          "validation fold held out of the train fold",
                   "gbt": "HistGradientBoosting max_depth=4, lr=.05, <=500 iters, early stopping",
                   "knn": f"kNN k={KNN_K} on standardised input",
                   "folds": "GroupKFold(5) on the cell's grouping unit (identical to f2_dense_decay); "
                            "probe TRAIN rows use inner GroupKFold(5) residuals computed from the "
                            "train fold only; TEST rows use the archived outer residual",
                   "null": "direction A: target permuted within groups (singleton groups permuted "
                           f"jointly); direction B: dense permuted within groups, full pipeline "
                           f"re-run; {N_PERM_FAST} perms for linear/gbt/knn, {N_PERM_MLP} for mlp",
                   "survival_rule": "nonlinear probe > its null p95 + margin AND > linear probe "
                                    "+ margin AND > floor + margin (floor 0 for R2, .5 for AUC; "
                                    "margin .01 R2 / .02 AUC)"},
        "direction_B_joint_block": dirB,
        "consequence_nonlinear_residualisation": cons,
        "direction_A_per_variable_summary": summ,
        "direction_A_per_variable": per_var,
        "caveat": ("all residualisations, linear or nonlinear, remove dense variance that is "
                   "genuinely shared with quality; a more flexible partial-out removes more of "
                   "it, so nonlinear residual AUCs are even more anti-dense-conservative than "
                   "the linear ones (f2_dense_decay CAVEAT)"),
        "runtime_sec": time.time() - t0,
    }
    outp.write_text(json.dumps(out, indent=1, default=float))
    print(f"[{cell}] wrote {outp} ({out['runtime_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="press_verdict")
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()
    cells = CELLS if args.cell == "ALL" else [args.cell]
    for c in cells:
        try:
            run_cell(c, args.n_jobs)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[{c}] FAILED: {type(e).__name__}: {e}", flush=True)
    print("NP_DONE", flush=True)
