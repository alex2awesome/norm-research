#!/usr/bin/env python3
"""Articulability gap (full text-only dense T minus articulated VA) on items dated before vs after the
Llama-3.1-8B pretraining cutoff (pre: year <= 2023, post: year >= 2024).  Read-only on the repo; no fitting.

Frames:
  A (primary, all tasks)  outputs/item_gaps_v2/<cell>/items.csv : p_T, p_VA = the E-frame held-out predictions
      after the item-gap pipeline's cross-fitted isotonic calibration (same transform on both models).
  B (raw, where an E-aligned raw VA array exists) T = t0_rows dense (raw, = ledger T);
      VA = outputs/paper3_table_completion_20260929/temporal/<cell>/va_preds.npz::VA_record (fit_arm OOF, seed 0)
        or methods/taste_decomposition/fusion/t0_rows/<cell>.bank_full_oof_E.npy (full-population enriched bank OOF).
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = "/Users/spangher/Projects/stanford-research/norm-research"
os.environ["NR_REPO"] = R
sys.path.insert(0, R + "/methods/taste_decomposition/residual_battery")
import t_temporal as TT  # noqa: E402  (year_map / years_for only)

TD = R + "/methods/taste_decomposition"
OUTD = "/private/tmp/claude-502/-Users-spangher-Projects-stanford-research-norm-research/4af6bd48-d6eb-47fd-bcda-50f8ab197379/scratchpad"
CUT = 2023
NB = 3000
MIN_ROWS, MIN_GROUPS = 150, 2
EXTRA_YEAR = {"peer_revealed": "peer:revealed", "nc_agree": "nc"}
YEAR_SOURCE = {
    "press_verdict": "datasets/press-releases/press_release_modeling_dataset.csv.gz :: press_release_date (by press_release_id)",
    "jokes_community": "methods/taste_decomposition/closure/jokes_community/jokes_community_population.csv :: created_utc",
    "peer_verdict": "datasets/peer-review/vat_3y/verdict.jsonl :: year (ICLR venue year, by ntitle)",
    "peer_curation": "datasets/peer-review/vat_3y/curation.jsonl :: year (ICLR venue year, by ntitle)",
    "peer_revealed": "datasets/peer-review/vat_3y/revealed.jsonl :: year (by ntitle)",
    "nc_outcome": "datasets/notice-and-comment/v4/nc_vat_sample.jsonl :: year (fallback docket year)",
    "nc_responded": "datasets/notice-and-comment/v4/nc_vat_sample.jsonl :: year (fallback docket year)",
    "nc_agree": "datasets/notice-and-comment/v4/nc_vat_sample.jsonl :: year (fallback docket year)",
    "mathse_vote_score": "datasets/math-stackexchange/v2_va/population.csv.gz :: answer_year",
    "mathse_accepted_verdict": "datasets/math-stackexchange/v2_va/population.csv.gz :: answer_year",
    "cw_community": "methods/taste_decomposition/closure/cw_community/cw_position_covariates.csv :: created_utc",
    "aops_curation": "group string prefix (contest year of the problem, not the solution's post date)",
    "bbc_mostread": "group = capture day YYYYMMDD",
    "code_v3": "datasets/code-review/pr_merge_status.csv.gz :: pr_created_at (joined on repo/pr_number; ambiguous keys dropped)",
}


def years(cell, ids, groups):
    if cell in TT.CELLS:
        return TT.years_for(cell, ids, groups)
    if cell in EXTRA_YEAR:
        TT.CELLS[cell] = dict(year=EXTRA_YEAR[cell])
        return TT.years_for(cell, ids, groups)
    if cell == "code_v3":
        p = pd.read_csv(R + "/datasets/code-review/pr_merge_status.csv.gz", usecols=["repo", "pr_number", "pr_created_at"])
        p["key"] = p.repo.astype(str) + "/" + p.pr_number.astype(str)
        p = p[~p.key.duplicated(keep=False)]
        yr = pd.to_datetime(p.pr_created_at, errors="coerce", utc=True).dt.year
        m = {k: v for k, v in zip(p.key, yr) if pd.notna(v)}
        return np.array([m.get(str(i), np.nan) for i in ids], float)
    return None


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def side_stats(y, pT, pV, g):
    a_T, a_V = auc(y, pT), auc(y, pV)
    return {"n": int(len(y)), "n_groups": int(len(np.unique(g))), "pos_rate": float(y.mean()),
            "AUC_full_T": a_T, "AUC_VA": a_V, "gap": a_T - a_V}


def boot_diff(y, pT, pV, g, pre, seed=20261001):
    """paired grouped bootstrap: resample groups (union of both periods) with replacement; recompute
    gap_pre - gap_post on the resampled rows (same rows for T and VA)."""
    rng = np.random.default_rng(seed)
    uq, inv = np.unique(g, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(uq))]
    vals, dpre, dpost = [], [], []
    for _ in range(NB):
        pick = rng.integers(0, len(uq), len(uq))
        idx = np.concatenate([idx_by[k] for k in pick])
        a, b = idx[pre[idx]], idx[~pre[idx]]
        if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
            continue
        gp = roc_auc_score(y[a], pT[a]) - roc_auc_score(y[a], pV[a])
        gq = roc_auc_score(y[b], pT[b]) - roc_auc_score(y[b], pV[b])
        vals.append(gp - gq); dpre.append(gp); dpost.append(gq)
    v = np.array(vals)
    return {"n_draws_valid": int(len(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            "p_le_0": float((v <= 0).mean()), "boot_sd": float(v.std()),
            "gap_pre_ci95": [float(np.percentile(dpre, 2.5)), float(np.percentile(dpre, 97.5))],
            "gap_post_ci95": [float(np.percentile(dpost, 2.5)), float(np.percentile(dpost, 97.5))]}


def analyze(y, pT, pV, g, yrs, cut=CUT):
    dated = np.isfinite(yrs)
    y, pT, pV, g, yrs = y[dated], pT[dated], pV[dated], g[dated], yrs[dated]
    pre = yrs <= cut
    out = {"n_dated": int(dated.sum()), "pre": side_stats(y[pre], pT[pre], pV[pre], g[pre]),
           "post": side_stats(y[~pre], pT[~pre], pV[~pre], g[~pre]) if (~pre).any() else {"n": 0, "n_groups": 0}}
    out["pooled_dated"] = side_stats(y, pT, pV, g)
    why = []
    for s in ("pre", "post"):
        if out[s]["n"] < MIN_ROWS:
            why.append(f"{s}: n={out[s]['n']} < {MIN_ROWS}")
        if out[s]["n_groups"] < MIN_GROUPS:
            why.append(f"{s}: groups={out[s]['n_groups']} < {MIN_GROUPS}")
    if why:
        out["status"] = "skipped"; out["skip_reason"] = "; ".join(why); return out
    out["status"] = "ok"
    out["diff_gap_pre_minus_post"] = out["pre"]["gap"] - out["post"]["gap"]
    out["boot"] = boot_diff(y, pT, pV, g, pre)
    out["groups_spanning_both_periods"] = int(len(set(g[pre]) & set(g[~pre])))
    return out


def main():
    res = {"question": "articulability gap (AUC_T - AUC_VA) on items dated <= 2023-12 vs >= 2024-01 (Llama-3.1-8B pretraining cutoff Dec 2023)",
           "full_model": "T = text-only dense reward model (Llama-3.1-8B base) prediction stored in the E frame; NOT max(T, VAT)",
           "split": "year <= 2023 (pre) vs year >= 2024 (post); year resolution suffices for a 2023-12-31 split",
           "bootstrap": f"{NB} draws, groups resampled with replacement from the union of both periods; same rows for T and VA (paired)",
           "skip_rule": f"< {MIN_ROWS} rows or < {MIN_GROUPS} groups on either side",
           "frames": {"A_calibrated": "outputs/item_gaps_v2/<cell>/items.csv p_T vs p_VA (cross-fitted isotonic on both)",
                      "B_raw": "t0_rows dense (raw) vs raw E-aligned VA OOF where one exists"},
           "cells": {}}
    cells = sorted(c for c in os.listdir(R + "/outputs/item_gaps_v2") if os.path.exists(f"{R}/outputs/item_gaps_v2/{c}/items.csv"))
    for c in cells:
        ip = f"{R}/outputs/item_gaps_v2/{c}/items.csv"
        d = pd.read_csv(ip, usecols=["id", "y", "group", "p_T", "p_VA"], dtype={"id": str, "group": str})
        z = np.load(f"{TD}/fusion/t0_rows/{c}.npz", allow_pickle=True)
        assert list(map(str, z["ids"])) == d.id.tolist() and (z["y"].astype(int) == d.y.values).all(), c
        meta = json.load(open(f"{TD}/fusion/t0_rows/{c}.meta.json"))
        y = d.y.values.astype(int); g = d.group.values.astype(str)
        rec = {"n_E": int(len(d)), "group_column": meta.get("group_column"), "dense_column": meta.get("dense_column", "dense"),
               "POOLED_DO_NOT_QUOTE": bool(meta.get("POOLED_DO_NOT_QUOTE", False)),
               "sources": {"items": ip.replace(R + "/", ""), "t0_rows": f"methods/taste_decomposition/fusion/t0_rows/{c}.npz"}}
        try:
            yrs = years(c, d.id.values, d.group.values)
        except Exception as e:  # noqa: BLE001
            yrs = None; rec["year_error"] = f"{type(e).__name__}: {e}"
        if yrs is None:
            rec["status"] = "skipped"
            rec["skip_reason"] = {"hashtagwars_verdict": "no per-item date joinable locally (SemEval-2017 #HashtagWars tweets, 2015-16 era -> no post-cutoff rows by provenance)",
                                  "homepage_curation_storygrouped": "no per-item date joinable locally (items carry row_id/snapshot hash only; the dense_standard_storygrouped split dir is not on this machine)"}.get(c, "no date source")
            res["cells"][c] = rec; print(c, rec["skip_reason"], flush=True); continue
        rec["sources"]["date"] = YEAR_SOURCE.get(c)
        fin = np.isfinite(yrs)
        rec["years_E"] = {int(k): int(v) for k, v in pd.Series(yrs[fin].astype(int)).value_counts().sort_index().items()}
        rec["A_calibrated"] = analyze(y, d.p_T.values.astype(float), d.p_VA.values.astype(float), g, yrs)
        # raw frame
        raw_va, raw_src = None, None
        vp = f"{R}/outputs/paper3_table_completion_20260929/temporal/{c}/va_preds.npz"
        bp = f"{TD}/fusion/t0_rows/{c}.bank_full_oof_E.npy"
        if os.path.exists(vp):
            v = np.load(vp, allow_pickle=True)
            if list(map(str, v["ids"])) == d.id.tolist():
                raw_va, raw_src = np.asarray(v["VA_record"], float), vp.replace(R + "/", "") + "::VA_record (fit_arm E-frame grouped OOF, seed 0)"
                # cross-check the temporal machinery's own year vector
                vy = np.asarray(v["year"], float); both = np.isfinite(vy) & fin
                rec["year_check_vs_va_preds"] = {"n_both_dated": int(both.sum()), "n_equal": int((vy[both] == yrs[both]).sum())}
        if raw_va is None and os.path.exists(bp):
            raw_va, raw_src = np.load(bp).astype(float), bp.replace(R + "/", "") + " (full-population enriched-bank OOF read on E; NOT the E-refit VA)"
        if raw_va is not None:
            rec["sources"]["raw_VA"] = raw_src
            rec["B_raw"] = analyze(y, np.asarray(z["dense"], float), raw_va, g, yrs)
        # peer sensitivity: ICLR venue year Y submissions are public on OpenReview in ~Sept/Oct of Y-1
        if c.startswith("peer_"):
            rec["A_calibrated_by_submission_year"] = analyze(y, d.p_T.values.astype(float), d.p_VA.values.astype(float), g, yrs - 1)
            rec["A_calibrated_by_submission_year"]["note"] = "year := ICLR venue year - 1 (submission/public-posting year); post = ICLR 2025+ only"
            if raw_va is not None:
                rec["B_raw_by_submission_year"] = analyze(y, np.asarray(z["dense"], float), raw_va, g, yrs - 1)
        rec["status"] = rec["A_calibrated"]["status"]
        if rec["status"] != "ok":
            rec["skip_reason"] = rec["A_calibrated"]["skip_reason"]
        res["cells"][c] = rec
        a = rec["A_calibrated"]
        print(c, rec["status"], rec.get("skip_reason", ""), {k: a[k] for k in ("pre", "post")}, a.get("diff_gap_pre_minus_post"), a.get("boot", {}).get("ci95"), flush=True)
    json.dump(res, open(f"{OUTD}/cutoff_gap_20261001_B3000.json", "w"), indent=1)
    print("WROTE")


if __name__ == "__main__":
    main()
