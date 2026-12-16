#!/usr/bin/env python3
"""Experiment B (prereg notes/2026-09-19__residual-identification-battery-prereg.md §3):
timing / exposure covariates as nuisance channels on the community cells.

Frame = the F2 deconfounded contrast on the E rows (fusion/f2_deconf.py): (c) = VA_nl on
[bank, nuisance], (d) = VAT_nl on [bank, nuisance, T]; primary = (d) - (c).  This script adds a
TIMING block to the nuisance block and re-fits the same two arms on the same folds:
  (c') = VA_nl on [bank, nuisance, timing]      (d') = VAT_nl on [bank, nuisance, timing, T]
and reports
  B1  primary' = (d') - (c')  vs  primary = (d) - (c), with a group-bootstrap CI on the
      difference-of-differences (does timing explain any of T's increment?);
      plus timing-alone AUC and timing+T, so the block's own predictive value is visible.
  B2  within-stratum readouts (the H4 rule: pooled numbers are never quoted): the gap
      (d') - (c') inside quintiles of the posting-position / era ordinal, and first-vs-rest.

Timing blocks (label sources such as raw_score are NEVER features):
  cw_community      closure/cw_community/cw_position_covariates.csv  (98.3% of E rows):
                    thread_rank, thread_size, log_thread_size, thread_rank_frac, is_first,
                    created_utc -> hour_utc, dow, year, month
  jokes_community   closure/jokes_community/jokes_community_covariates.csv (created_utc, 86%):
                    created_utc, era_rank_pct (rank within E), hour_utc, dow, year, month
  mathse_vote_score the position ordinals are ALREADY declared STRUCT in the F2 nuisance block
                    (answer_position, is_first, position_pct, n_answers, answer_year,
                    answer_id_rank_pct) -> B1 is the existing F2 result (re-run here for the
                    record) and B2 stratifies on STRUCT:position_pct / STRUCT:is_first.

CPU only.  Usage: python b_timing.py --cell cw_community [--n-boot 2000]
Outputs: results/residual_battery/b_timing_<cell>.json
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
RESULTS = TD / "results" / "residual_battery"
RESULTS.mkdir(parents=True, exist_ok=True)


def _mod(path: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


F2 = _mod(FUSION / "f2_deconf.py", "f2_deconf_mod")
fit_arm = F2.fit_arm


# ------------------------------------------------------------------ timing blocks
def _utc_parts(ts):
    """created_utc (float or NaN) -> hour, dow, year, month (NaN-propagating)."""
    out = np.full((len(ts), 4), np.nan)
    for i, t in enumerate(ts):
        if np.isfinite(t) and t > 0:
            d = dt.datetime.fromtimestamp(float(t), tz=dt.timezone.utc)
            out[i] = [d.hour, d.weekday(), d.year, d.month]
    return out


def timing_cw(ids):
    rows = {r["id"]: r for r in csv.DictReader(open(CLOSURE / "cw_community" / "cw_position_covariates.csv"))}
    n = len(ids)
    ts = np.full(n, np.nan); rank = np.full(n, np.nan); size = np.full(n, np.nan); frac = np.full(n, np.nan)
    for i, k in enumerate(ids):
        r = rows.get(k)
        if r is None:
            continue
        ts[i] = float(r["created_utc"]) if r["created_utc"] else np.nan
        rank[i] = float(r["thread_rank"]) if r["thread_rank"] else np.nan
        size[i] = float(r["thread_size"]) if r["thread_size"] else np.nan
        frac[i] = float(r["thread_rank_frac"]) if r["thread_rank_frac"] else np.nan
    parts = _utc_parts(ts)
    X = np.column_stack([rank, size, np.log1p(size), frac, (rank == 1).astype(float), ts, parts])
    X[np.isnan(rank), 4] = np.nan
    names = ["thread_rank", "thread_size", "log_thread_size", "thread_rank_frac", "is_first",
             "created_utc", "hour_utc", "dow", "year", "month"]
    strata = {"position_quintile": frac, "is_first": (rank == 1).astype(float)}
    strata["is_first"][np.isnan(rank)] = np.nan
    return X, names, strata, "closure/cw_community/cw_position_covariates.csv (raw_score excluded: label source)"


def timing_jokes(ids):
    rows = {r["row_id"]: r for r in csv.DictReader(open(CLOSURE / "jokes_community" / "jokes_community_covariates.csv"))}
    ts = np.array([float(rows[k]["created_utc"]) if rows.get(k, {}).get("created_utc") else np.nan for k in ids])
    ok = np.isfinite(ts)
    era = np.full(len(ts), np.nan)
    order = np.argsort(ts[ok])
    r = np.empty(ok.sum()); r[order] = np.arange(ok.sum())
    era[ok] = r / max(ok.sum() - 1, 1)
    parts = _utc_parts(ts)
    X = np.column_stack([ts, era, parts])
    names = ["created_utc", "era_rank_pct", "hour_utc", "dow", "year", "month"]
    strata = {"era_quintile": era}
    return X, names, strata, "closure/jokes_community/jokes_community_covariates.csv (created_utc; era rank within E)"


def timing_from_struct(a):
    """mathse cells: STRUCT columns already inside the nuisance block; nothing to add."""
    names = list(a["nuis_names"])
    j = {n: k for k, n in enumerate(names)}
    strata = {}
    if "STRUCT:position_pct" in j:
        strata["position_quintile"] = a["nuis"][:, j["STRUCT:position_pct"]].astype(float)
    if "STRUCT:is_first" in j:
        strata["is_first"] = a["nuis"][:, j["STRUCT:is_first"]].astype(float)
    return np.zeros((a["nuis"].shape[0], 0)), [], strata, "STRUCT block already declared in the F2 nuisance"


TIMING = {"cw_community": timing_cw, "jokes_community": timing_jokes}


# ------------------------------------------------------------------ readouts
def gboot_dd(y, d1, c1, d0, c0, groups, n_boot, seed=12345):
    """Group bootstrap of [(AUC d1 - AUC c1) - (AUC d0 - AUC c0)]."""
    y = np.asarray(y); uq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uq}
    rng = np.random.default_rng(seed)
    point = (roc_auc_score(y, d1) - roc_auc_score(y, c1)) - (roc_auc_score(y, d0) - roc_auc_score(y, c0))
    vals, tries = [], 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1
        gs = rng.choice(uq, size=len(uq), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs])
        ys = y[idx]
        if ys.min() == ys.max():
            continue
        vals.append((roc_auc_score(ys, d1[idx]) - roc_auc_score(ys, c1[idx]))
                    - (roc_auc_score(ys, d0[idx]) - roc_auc_score(ys, c0[idx])))
    vals = np.array(vals)
    return {"estimate": float(point), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_lt_0": float((vals < 0).mean()), "n_boot_used": int(len(vals))}


def strata_readout(y, groups, T, oof_c, oof_d, key, n_boot):
    """Per-stratum AUC(T), AUC(c'), AUC(d'), gap = d' - c' with a group-bootstrap CI."""
    out = {}
    ok = np.isfinite(key)
    if key[ok].size and len(np.unique(key[ok])) > 10:
        # rank-based quintiles (ties broken by order) so heavily tied ordinals still give 5 bins
        r = np.empty(ok.sum()); r[np.argsort(key[ok], kind="stable")] = np.arange(ok.sum())
        lab = np.full(len(key), -1); lab[ok] = np.minimum((r * 5 / ok.sum()).astype(int), 4)
        labels = {f"q{k + 1}": (lab == k) for k in range(5)}
    else:
        labels = {f"v{int(v)}": (key == v) for v in np.unique(key[ok])}
    for name, m in labels.items():
        if m.sum() < 60 or y[m].min() == y[m].max():
            out[name] = {"n": int(m.sum()), "skipped": "too small or single-class"}
            continue
        boot = F2.gboot(y[m], oof_d[m], oof_c[m], groups[m], n_boot=n_boot)
        out[name] = {"n": int(m.sum()), "pos_rate": float(y[m].mean()),
                     "auc_T": float(roc_auc_score(y[m], T[m])),
                     "auc_c_prime": float(roc_auc_score(y[m], oof_c[m])),
                     "auc_d_prime": float(roc_auc_score(y[m], oof_d[m])),
                     "gap_prime": float(roc_auc_score(y[m], oof_d[m]) - roc_auc_score(y[m], oof_c[m])),
                     "gap_prime_boot": boot}
    return out


def run(cell, n_boot):
    t0 = time.time()
    meta, ids_E, y, groups, dense, t0col = F2.load_E(cell)
    family = meta["family"]
    a = F2.F2C.ADAPTERS[cell]()
    bank, nuis, join = F2.align(cell, a, ids_E, y, groups)
    if cell in TIMING:
        Xt, tnames, strata, src = TIMING[cell](ids_E)
    else:
        Xt, tnames, strata, src = timing_from_struct(dict(a, nuis=nuis))
    cov = float(np.isfinite(Xt).any(axis=1).mean()) if Xt.shape[1] else 1.0
    print(f"[{cell}] n_E={len(y)} bank={bank.shape} nuis={nuis.shape} timing={Xt.shape} coverage={cov:.3f}", flush=True)

    bn = np.column_stack([bank, nuis])
    bnt = np.column_stack([bank, nuis, Xt]) if Xt.shape[1] else bn
    r0 = fit_arm(family, bn, dense, y, groups)          # (c), (d)  -- the F2 arms
    r1 = fit_arm(family, bnt, dense, y, groups)         # (c'), (d')
    rt = fit_arm(family, Xt, dense, y, groups) if Xt.shape[1] else None   # timing alone / timing + T
    c0, d0 = r0["_oof_VA_nl0"], r0["_oof_VAT_nl0"]
    c1, d1 = r1["_oof_VA_nl0"], r1["_oof_VAT_nl0"]
    prim0 = F2.gboot(y, d0, c0, groups, n_boot=n_boot)
    prim1 = F2.gboot(y, d1, c1, groups, n_boot=n_boot)
    dd = gboot_dd(y, d1, c1, d0, c0, groups, n_boot)

    out = {
        "cell": cell, "prereg": "notes/2026-09-19__residual-identification-battery-prereg.md §3",
        "family": family, "group_column": meta["group_column"], "n_E": int(len(y)),
        "timing_source": src, "timing_names": tnames, "timing_coverage": cov,
        "B1": {
            "F2_primary_d_minus_c": {"point_3seed": float(r0["VAT_nl_mean"] - r0["VA_nl_mean"]),
                                     "c_VA_nl": r0["VA_nl_mean"], "d_VAT_nl": r0["VAT_nl_mean"], "boot": prim0},
            "timing_primary_dprime_minus_cprime": {"point_3seed": float(r1["VAT_nl_mean"] - r1["VA_nl_mean"]),
                                                   "c_prime_VA_nl": r1["VA_nl_mean"], "d_prime_VAT_nl": r1["VAT_nl_mean"], "boot": prim1},
            "difference_of_differences_timing_minus_F2": dd,
            "timing_alone": None if rt is None else {"VA_nl_timing_only": rt["VA_nl_mean"], "VA_lin_timing_only": rt["VA_lin"],
                                                     "VAT_nl_timing_plus_T": rt["VAT_nl_mean"]},
            "T_alone_E": float(roc_auc_score(y, dense)),
            "kill_rule": "attribute if the gap shrinks by more than HALF within posting-order strata (B2) or dd < -gap/2",
        },
        "B2": {k: strata_readout(y, groups, dense, c1, d1, v, n_boot) for k, v in strata.items()},
        "runtime_sec": time.time() - t0,
    }
    p = RESULTS / f"b_timing_{cell}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"[{cell}] F2 primary {out['B1']['F2_primary_d_minus_c']['point_3seed']:+.4f} -> with timing "
          f"{out['B1']['timing_primary_dprime_minus_cprime']['point_3seed']:+.4f}; dd={dd['estimate']:+.4f} "
          f"CI{dd['ci95']} | {out['runtime_sec']:.0f}s -> {p}", flush=True)
    for k, v in out["B2"].items():
        print(f"  [{cell}] B2 {k}: " + "; ".join(f"{s}: n={r.get('n')} gap'={r.get('gap_prime', float('nan')):+.3f} T={r.get('auc_T', float('nan')):.3f}"
                                              for s, r in v.items()), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    for c in args.cell:
        run(c, args.n_boot)
    print("B_TIMING_DONE", flush=True)
