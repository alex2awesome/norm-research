#!/usr/bin/env python3
"""Temporal holdout (2026-09-28): does the gap survive when the models are trained on earlier years and read on
later ones?  Author, Discussion Rec. 2: "a model trained on last year's decisions is a model of last year's
community" -- the paper's ledgers stratify on year (some tasks) but never used time as the train/test boundary.

Per task, with a per-row year:
  --build    cutoff t = the latest year such that the rows after it are >= 15% of dated rows; temporal split:
             test = year > t; eval = the record split's eval rows with year <= t (fallback: 10% of <= t rows by
             group hash); train = the remaining <= t rows.  Writes OUT/<cell>/{data.csv, split/, map.csv,
             manifest.json} for methods/dense/train_reward_model.py (frozen recipe, DENSE_SPLIT_FRACTION_ATOL=0.5).
  --va       CPU readout on the E frame (the record split's held-out rows), on the LATE rows (year > t):
             VA_record  = the paper's grouped 5-fold OOF aggregator (fit_arm)            -- trained across all years
             VA_temporal= the same aggregator fit on E rows with year <= t only           -- read on year > t
             T_record   = the paper's full model (trained on the record split, all years) -- E rows are held out
             VA drift = AUC(VA_record) - AUC(VA_temporal) on the late rows, group-paired bootstrap.
  --readout  after the GPU step: T_temporal (trained on <= t) read on the late E rows against T_record;
             T drift = AUC(T_record) - AUC(T_temporal); gap_temporal = AUC(T_temporal) - AUC(VA_temporal) against
             gap_record = max(T_record, VAT_record) - VA_record on the same rows.  Kill rule as in A3: if
             gap_temporal < gap_record / 2 the residual is time-local (convention drift); if T drifts by more than
             VA drifts, the learned model goes stale faster than the criteria.
Caveats stated in the output: T_temporal trains on fewer rows than T_record (size confounds drift; the D scale-up
gives the size effect); the bank's criteria were mined on all years (only the aggregator is refit); the year is the
posting/decision year of the item, not of the label.
Runs on sk3.  Usage: NR_REPO=... python t_temporal.py --cell press_verdict --build|--va|--readout
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
FUSION = TD / "fusion"
REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
OUT = REPO / "outputs" / "residual_battery" / "temporal"
TEST_MIN = 0.15

# cell -> dense data dir (frozen recipe), the column that identifies a row, and the year source
CELLS = {
    "press_verdict": dict(D="datasets/press-releases/dense_standard_k3", key="row_id", year="press", train=True),
    "bbc_mostread": dict(D="datasets/bbc-mostread/va/dense_standard_bbc_mostread", key="row_id", year="bbc", train=True),
    "jokes_community": dict(D="datasets/humor/reddit_jokes/dense_standard", key="row_id", year="jokes", train=True),
    "peer_verdict": dict(D="datasets/peer-review/vat_3y/dense_llama/verdict", key="group", year="peer:verdict", train=True),
    "peer_curation": dict(D="datasets/peer-review/vat_3y/dense_llama/curation", key="group", year="peer:curation", train=True),
    # VA-only (E frame): the dense data is too large to retrain tonight, or only E rows carry a date
    "nc_outcome": dict(D=None, key=None, year="nc", train=False),
    "nc_responded": dict(D=None, key=None, year="nc", train=False),
    "mathse_vote_score": dict(D=None, key=None, year="mathse", train=False),
    "mathse_accepted_verdict": dict(D=None, key=None, year="mathse", train=False),
    "cw_community": dict(D=None, key=None, year="cw", train=False),
    "aops_curation": dict(D=None, key=None, year="aops", train=False),
}


def _mod(path, alias):
    import importlib.util
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def sha1(t):
    return hashlib.sha1(str(t).encode("utf-8", "ignore")).hexdigest()


# ------------------------------------------------------------------ years --
def year_map(kind):
    """dict: row key -> year (int).  Keys match the cell's `key` column (or the E id for VA-only cells)."""
    if kind == "press":
        p = pd.read_csv(REPO / "datasets/press-releases/press_release_modeling_dataset.csv.gz", usecols=["press_release_id", "press_release_date"])
        yr = pd.to_datetime(p.press_release_date, errors="coerce").dt.year
        return {str(k): int(v) for k, v in zip(p.press_release_id, yr) if pd.notna(v)}
    if kind == "jokes":
        j = pd.read_csv(TD / "closure/jokes_community/jokes_community_population.csv", usecols=["id", "created_utc"])
        yr = pd.to_datetime(j.created_utc, unit="s", errors="coerce").dt.year
        return {str(k): int(v) for k, v in zip(j.id, yr) if pd.notna(v)}
    if kind.startswith("peer:"):
        rung = kind.split(":")[1]; m = {}
        for l in open(REPO / f"datasets/peer-review/vat_3y/{rung}.jsonl"):
            r = json.loads(l)
            try:
                m[str(r["ntitle"])] = int(float(r["year"]))
            except (KeyError, TypeError, ValueError):
                pass
        return m
    if kind == "nc":
        m = {}
        for l in open(REPO / "datasets/notice-and-comment/v4/nc_vat_sample.jsonl"):
            r = json.loads(l); y = str(r.get("year", "None"))
            if not y.isdigit():  # negatives carry year 'None'; fall back to the docket's year (USCBP-2019-..., AMS-NOP-19-...)
                mm = re.search(r"-((?:19|20)\d\d|\d\d)-", str(r.get("docket", "")))
                y = mm.group(1) if mm else None
                if y and len(y) == 2:
                    y = "20" + y
            if y and y.isdigit():
                m[str(r["doc_id"])] = int(y)
        return m
    if kind == "mathse":
        p = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", usecols=["row_id", "answer_year"])
        return {str(k): int(v) for k, v in zip(p.row_id, p.answer_year) if pd.notna(v)}
    if kind == "cw":
        c = pd.read_csv(TD / "closure/cw_community/cw_position_covariates.csv", usecols=["id", "created_utc"])
        yr = pd.to_datetime(c.created_utc, unit="s", errors="coerce").dt.year
        return {str(k): int(v) for k, v in zip(c.id, yr) if pd.notna(v)}
    if kind == "aops":
        return None  # parsed from the group at use time
    if kind == "bbc":
        return None  # group = capture day YYYYMMDD
    raise ValueError(kind)


def years_for(cell, keys, groups=None):
    kind = CELLS[cell]["year"]
    if kind == "bbc":
        return np.array([int(str(g)[:4]) if str(g)[:4].isdigit() else np.nan for g in groups], float)
    if kind == "aops":
        out = []
        for g in groups:
            mm = re.match(r"^\s*((?:19|20)\d\d)", str(g)); out.append(int(mm.group(1)) if mm else np.nan)
        return np.array(out, float)
    m = year_map(kind)
    return np.array([m.get(str(k), np.nan) for k in keys], float)


def cutoff(years):
    """latest year t such that share(year > t) >= TEST_MIN, over dated rows"""
    ys = years[np.isfinite(years)].astype(int); uq = sorted(set(ys.tolist()))
    for t in reversed(uq[:-1]):
        if (ys > t).mean() >= TEST_MIN:
            return int(t)
    return int(uq[0])


# ------------------------------------------------------------------ build --
def build(cell):
    cfg = CELLS[cell]; assert cfg["train"], f"{cell}: VA-only cell, nothing to build"
    D = REPO / cfg["D"]; d = pd.read_csv(D / "data.csv"); d["rid"] = d[cfg["key"]].astype(str)
    rec = {}
    for s in ("train", "eval", "test"):
        f = D / "split" / f"{s}.csv"
        if f.exists():
            sp = pd.read_csv(f, usecols=[cfg["key"]]); rec.update({str(k): s for k in sp[cfg["key"]]})
    d["split_record"] = d.rid.map(rec)
    d["year"] = years_for(cell, d.rid, d.group)
    n_all = len(d); d = d[np.isfinite(d.year)].copy(); d["year"] = d.year.astype(int)
    t = cutoff(d.year.to_numpy(float))
    late = d.year > t
    ev = (~late) & (d.split_record == "eval")
    if ev.sum() < 0.05 * (~late).sum():
        h = d.group.astype(str).map(lambda g: int(hashlib.md5(f"temporal::{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
        ev = (~late) & (h < 0.10)
    d["split_temporal"] = np.where(late, "test", np.where(ev, "eval", "train"))
    o = OUT / cell; (o / "split").mkdir(parents=True, exist_ok=True)
    cols = ["text", "judgement", "group"]; d["row_id"] = d.rid
    d[cols + ["row_id"]].to_csv(o / "data.csv", index=False)
    for s in ("train", "eval", "test"):
        d.loc[d.split_temporal == s, cols + ["row_id"]].to_csv(o / "split" / f"{s}.csv", index=False)
    d[["row_id", "group", "year", "split_record", "split_temporal", "judgement"]].to_csv(o / "map.csv", index=False)
    man = {"cell": cell, "n_rows": int(n_all), "n_dated": int(len(d)), "cutoff_year": t,
           "years": {int(k): int(v) for k, v in d.year.value_counts().sort_index().items()},
           "sizes": {s: int((d.split_temporal == s).sum()) for s in ("train", "eval", "test")},
           "pos_rate": {s: float(d.loc[d.split_temporal == s, "judgement"].mean()) for s in ("train", "eval", "test")},
           "record_sizes": {s: int((d.split_record == s).sum()) for s in ("train", "eval", "test")},
           "eval_source": "record eval rows <= t" if ((~late) & (d.split_record == "eval")).sum() >= 0.05 * (~late).sum() else "group hash 10%"}
    (o / "manifest.json").write_text(json.dumps(man, indent=1)); print(json.dumps(man)); print("TEMPORAL_BUILD_DONE", flush=True)


# ------------------------------------------------------------------ E side --
def load_frame(cell):
    F2 = _mod(FUSION / "f2_deconf.py", "f2_deconf_mod")
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    adp = F2.F2C.ADAPTERS[cell](); bank, nuis, _ = F2.align(cell, adp, ids_E, y, groups)
    ids = [str(i) for i in ids_E]; y = np.asarray(y).astype(int); groups = np.asarray([str(g) for g in groups], dtype=object)
    return F2, meta, ids, y, groups, np.asarray(dense, float), np.asarray(bank, float)


def temporal_va(F2, family, bank, dense, y, groups, early, late, seeds=(0, 1, 2)):
    """the frozen aggregator, one fold: fit on `early`, predict `late`"""
    D1 = sys.modules["d1_f2"]; L1 = D1.L1; capagg = D1.capagg
    if family == "clean_once":
        VAc, _ = capagg.clean_cols(bank); linfn, gbmfn = L1.linear_oof_family2, L1.gbm_oof_raw
    else:
        VAc = bank; linfn, gbmfn = L1.linear_oof_family1, L1.gbm_oof_family1
    folds = [(np.flatnonzero(early), np.flatnonzero(late))]
    out = {}
    for key, M in (("VA", VAc), ("VAT", np.column_stack([VAc, dense]))):
        _, lin = linfn(M, y, groups, folds)
        nl = []
        for s in seeds:
            nl.append(np.asarray(gbmfn(M, y, groups, folds, s)["oof"], float))
        out[f"{key}_lin"] = lin; out[f"{key}_nl0"] = nl[0]; out[f"{key}_nl_mean"] = np.mean(nl, axis=0)
    return out


def va(cell):
    F2, meta, ids, y, groups, dense, bank = load_frame(cell)
    family = meta["family"]
    yrs = years_for(cell, ids, groups)
    o = OUT / cell; o.mkdir(parents=True, exist_ok=True)
    man = json.loads((o / "manifest.json").read_text()) if (o / "manifest.json").exists() else None
    t = man["cutoff_year"] if man else cutoff(yrs)
    dated = np.isfinite(yrs); late = dated & (yrs > t); early = dated & (yrs <= t)
    res = {"cell": cell, "family": family, "n_E": int(len(y)), "n_dated": int(dated.sum()), "cutoff_year": t,
           "n_early": int(early.sum()), "n_late": int(late.sum()), "pos_rate_late": float(y[late].mean()) if late.any() else None,
           "years_E": {int(k): int(v) for k, v in pd.Series(yrs[dated].astype(int)).value_counts().sort_index().items()}}
    if late.sum() < 30 or early.sum() < 60 or y[late].min() == y[late].max():
        res["status"] = "too few dated rows"; (o / "va_readout.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); return
    rec = F2.fit_arm(family, bank, dense, y, groups)
    VA_rec, VAT_rec = np.asarray(rec["_oof_VA_nl0"], float), np.asarray(rec["_oof_VAT_nl0"], float)
    tmp = temporal_va(F2, family, bank, dense, y, groups, early, late)
    L = np.flatnonzero(late); yl, gl = y[L], groups[L]
    A = lambda p: float(roc_auc_score(yl, np.asarray(p)[L]))
    res["late"] = {"T_record": A(dense), "VA_record_nl": A(VA_rec), "VAT_record_nl": A(VAT_rec),
                   "VA_temporal_lin": A(tmp["VA_lin"]), "VA_temporal_nl": A(tmp["VA_nl_mean"]), "VAT_temporal_nl": A(tmp["VAT_nl_mean"]),
                   "gap_record": max(A(dense), A(VAT_rec)) - A(VA_rec),
                   "gap_with_temporal_VA": max(A(dense), A(tmp["VAT_nl_mean"])) - A(tmp["VA_nl_mean"])}
    D1 = sys.modules["d1_f2"]
    res["VA_drift_record_minus_temporal"] = D1.group_paired_boot(yl, VA_rec[L], tmp["VA_nl0"][L], gl)
    res["early"] = {"T_record": float(roc_auc_score(y[early], dense[early])), "VA_record_nl": float(roc_auc_score(y[early], VA_rec[early]))}
    np.savez_compressed(o / "va_preds.npz", ids=np.array(ids, dtype=object), y=y, groups=groups, year=yrs, dense=dense,
                        VA_record=VA_rec, VAT_record=VAT_rec, VA_temporal=tmp["VA_nl0"], VA_temporal_mean=tmp["VA_nl_mean"],
                        VAT_temporal_mean=tmp["VAT_nl_mean"], VA_temporal_lin=tmp["VA_lin"])
    res["status"] = "ok"
    (o / "va_readout.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res)); print("TEMPORAL_VA_DONE", flush=True)


def readout(cell, seed=42):
    o = OUT / cell; z = np.load(o / "va_preds.npz", allow_pickle=True); res = json.loads((o / "va_readout.json").read_text())
    ids = [str(i) for i in z["ids"]]; y = z["y"].astype(int); groups = z["groups"]; yrs = z["year"]; t = res["cutoff_year"]
    sp = pd.read_csv(o / "split" / "test.csv", usecols=["row_id", "judgement"]); p = pd.read_csv(o / f"rm_out_seed{seed}" / "preds_test.csv")
    assert len(p) == len(sp) and (p.judgement.values == sp.judgement.values).all(), "preds_test.csv does not align with split/test.csv"
    tt = dict(zip(sp.row_id.astype(str), p.prob.astype(float)))
    T_temp = np.array([tt.get(i, np.nan) for i in ids], float)
    late = np.isfinite(yrs) & (yrs > t) & np.isfinite(T_temp); L = np.flatnonzero(late)
    res["n_late_with_T_temporal"] = int(late.sum()); res["n_late_without_T_temporal"] = int((np.isfinite(yrs) & (yrs > t) & ~np.isfinite(T_temp)).sum())
    yl, gl = y[L], groups[L]; A = lambda a: float(roc_auc_score(yl, np.asarray(a)[L]))
    D1 = _mod(FUSION / "direction1_mirror.py", "d1_f2")
    r = {"T_record": A(z["dense"]), "T_temporal": A(T_temp), "VA_record_nl": A(z["VA_record"]), "VA_temporal_nl": A(z["VA_temporal_mean"]),
         "VAT_record_nl": A(z["VAT_record"]),
         "gap_record": max(A(z["dense"]), A(z["VAT_record"])) - A(z["VA_record"]),
         "gap_temporal": A(T_temp) - A(z["VA_temporal_mean"])}
    r["T_drift_record_minus_temporal"] = D1.group_paired_boot(yl, z["dense"][L], T_temp[L], gl)
    r["VA_drift_record_minus_temporal"] = D1.group_paired_boot(yl, z["VA_record"][L], z["VA_temporal"][L], gl)
    # gap_temporal - gap_record, paired over groups
    rng = np.random.default_rng(7); uq = np.unique(gl); idx_by = {k: np.flatnonzero(gl == k) for k in uq}; vals = []
    dT, vT, dR, vR = T_temp[L], z["VA_temporal_mean"][L], z["dense"][L], z["VA_record"][L]
    for _ in range(2000):
        gs = rng.choice(uq, size=len(uq), replace=True); idx = np.concatenate([idx_by[k] for k in gs])
        if yl[idx].min() == yl[idx].max():
            continue
        vals.append((roc_auc_score(yl[idx], dT[idx]) - roc_auc_score(yl[idx], vT[idx])) - (roc_auc_score(yl[idx], dR[idx]) - roc_auc_score(yl[idx], vR[idx])))
    vals = np.array(vals)
    r["gap_temporal_minus_record"] = {"estimate": r["gap_temporal"] - r["gap_record"], "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "p_lt_0": float((vals < 0).mean())}
    r["kill_rule"] = "time-local residual if gap_temporal < gap_record / 2; learned model stale if T_drift > VA_drift"
    r["caveats"] = ["T_temporal trained on fewer rows than T_record (size confound; see the D scale-up)",
                    "bank criteria mined on all years; only the aggregator is refit on <= t",
                    "year = the item's posting/decision year; gap_record uses max(T,VAT), gap_temporal uses T only"]
    res["readout"] = r
    (o / "readout.json").write_text(json.dumps(res, indent=1)); print(json.dumps(r)); print("TEMPORAL_READOUT_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True)
    ap.add_argument("--build", action="store_true"); ap.add_argument("--va", action="store_true"); ap.add_argument("--readout", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.build:
        build(a.cell)
    if a.va:
        va(a.cell)
    if a.readout:
        readout(a.cell, a.seed)
