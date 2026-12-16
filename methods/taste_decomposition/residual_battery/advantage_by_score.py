#!/usr/bin/env python3
"""Where in the RAW-SCORE distribution does the full model's advantage sit? (2026-09-20)
Per-item Mann-Whitney advantage a(i) = u_T(i) - u_VA(i) (h_gap_localization.mw_contrib) on the E rows, then
binned by the item's raw score (votes / citations / reviewer agreement) WITHIN class, plus the gap inside bands.
One cell per process. Cells: cw_community (raw_score), mathse_vote_score (score), peer_revealed (cited_by_count,
percentile, year), jokes_community (reddit score via created_utc), peer_verdict (reviewer spread: contested vs unanimous).
Output: results/residual_battery/advantage_by_score_<cell>.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
RESULTS = TD / "results" / "residual_battery"


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec); sys.modules[alias] = m; spec.loader.exec_module(m); return m


H = _mod(HERE / "h_gap_localization.py", "h_mod")
F2, fit_arm, mw_contrib, N_V = H.F2, H.fit_arm, H.mw_contrib, H.N_V


def norm_title(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(t).lower())).strip()


def raw_scores(cell, ids):
    """Return dict name -> array aligned to ids (NaN where unknown), plus a join report."""
    out, rep = {}, {}
    if cell == "cw_community":
        d = pd.read_csv(CLOSURE / "cw_community" / "cw_position_covariates.csv"); m = dict(zip(d.id.astype(str), d.raw_score))
        out["raw_score"] = np.array([m.get(i, np.nan) for i in ids], float); ts = dict(zip(d.id.astype(str), d.thread_size))
        out["thread_size"] = np.array([ts.get(i, np.nan) for i in ids], float)
    elif cell == "mathse_vote_score":
        d = pd.read_csv(REPO / "datasets/math-stackexchange/v2_va/population.csv.gz", usecols=["row_id", "score", "n_answers"]); d["row_id"] = d.row_id.astype(str)
        m = dict(zip(d.row_id, d.score)); out["raw_score"] = np.array([m.get(i, np.nan) for i in ids], float)
        na = dict(zip(d.row_id, d.n_answers)); out["n_answers"] = np.array([na.get(i, np.nan) for i in ids], float)
    elif cell == "peer_revealed":
        d = pd.read_csv(REPO / "datasets/peer-review/openalex_citations/openalex_citations_v2.csv.gz", usecols=["title", "cited_by_count", "percentile", "year"]); d["nt"] = d.title.map(norm_title)
        d = d.drop_duplicates("nt")
        key = [norm_title(i) for i in ids]
        # E ids are normalized titles; match on exact or prefix (ids may be truncated)
        by = dict(zip(d.nt, zip(d.cited_by_count, d.percentile, d.year)))
        pref = {}
        for k in key:
            if k in by:
                pref[k] = by[k]
        if len(pref) < 0.9 * len(key):
            nts = d.nt.tolist()
            for k in key:
                if k not in pref:
                    c = [t for t in nts if t.startswith(k[:40])]
                    if len(c) == 1:
                        pref[k] = by[c[0]]
        out["raw_score"] = np.array([pref.get(k, (np.nan,) * 3)[0] for k in key], float)
        out["percentile"] = np.array([pref.get(k, (np.nan,) * 3)[1] for k in key], float)
        out["year"] = np.array([pref.get(k, (np.nan,) * 3)[2] for k in key], float)
    elif cell == "jokes_community":
        jm = pd.read_json(REPO / "datasets/humor/reddit_jokes/jokes_awards_metadata.jsonl.gz", lines=True).drop_duplicates("created_utc")
        jc = pd.read_csv(CLOSURE / "jokes_community" / "jokes_community_covariates.csv")
        cu = dict(zip(jc.row_id.astype(str), jc.created_utc)); sc = dict(zip(jm.created_utc.astype(float), jm.score)); nc = dict(zip(jm.created_utc.astype(float), jm.num_comments)); ur = dict(zip(jm.created_utc.astype(float), jm.upvote_ratio))
        out["raw_score"] = np.array([sc.get(float(cu[i]), np.nan) if i in cu and pd.notna(cu[i]) else np.nan for i in ids], float)
        out["num_comments"] = np.array([nc.get(float(cu[i]), np.nan) if i in cu and pd.notna(cu[i]) else np.nan for i in ids], float)
        out["upvote_ratio"] = np.array([ur.get(float(cu[i]), np.nan) if i in cu and pd.notna(cu[i]) else np.nan for i in ids], float)
    elif cell == "peer_verdict":
        rv = pd.read_csv(REPO / "datasets/peer-review/unified_reviews.csv.gz", usecols=["paper_id", "recommendation_normalized", "is_meta_review"])
        rv = rv[(~rv.is_meta_review.astype(bool)) & rv.recommendation_normalized.notna()]
        per = rv.groupby("paper_id").recommendation_normalized.agg(["mean", "std", "count", "min", "max"]).reset_index()
        up = pd.read_csv(REPO / "datasets/peer-review/unified_papers.csv.gz", usecols=["paper_id", "title"]); up["nt"] = up.title.map(norm_title)
        per = per.merge(up, on="paper_id").drop_duplicates("nt")
        by = {r.nt: r for r in per.itertuples()}
        key = [norm_title(i) for i in ids]; hit = {}
        for k in key:
            if k in by:
                hit[k] = by[k]
        if len(hit) < 0.9 * len(key):
            nts = per.nt.tolist()
            for k in key:
                if k not in hit:
                    c = [t for t in nts if t.startswith(k[:40])]
                    if len(c) == 1:
                        hit[k] = by[c[0]]
        out["raw_score"] = np.array([hit[k].mean if k in hit else np.nan for k in key], float)     # mean recommendation
        out["reviewer_std"] = np.array([hit[k].std if k in hit else np.nan for k in key], float)
        out["reviewer_range"] = np.array([(hit[k].max - hit[k].min) if k in hit else np.nan for k in key], float)
        out["n_reviewers"] = np.array([hit[k].count if k in hit else np.nan for k in key], float)
    rep["coverage"] = {k: float(np.isfinite(v).mean()) for k, v in out.items()}
    return out, rep


def band_readout(y, T, va, vat, adv, key, name, k=5, within_class=True):
    res = {}
    ok = np.isfinite(key)
    if ok.sum() < 100:
        return {"skipped": f"coverage {int(ok.sum())}"}
    for cls, m in (("pos", y == 1), ("neg", y == 0), ("all", np.ones(len(y), bool))):
        mm = m & ok
        if mm.sum() < 80:
            continue
        r = np.empty(mm.sum()); r[np.argsort(key[mm], kind="stable")] = np.arange(mm.sum()); lab = np.minimum((r * k / mm.sum()).astype(int), k - 1)
        rows = []
        idx = np.flatnonzero(mm)
        for q in range(k):
            sel = idx[lab == q]
            rows.append({"band": q + 1, "n": int(len(sel)), "key_range": [float(np.nanmin(key[sel])), float(np.nanmax(key[sel]))], "mean_adv": float(adv[sel].mean()),
                         "mean_T": float(T[sel].mean()), "mean_VA": float(va[sel].mean())})
        rho = spearmanr(key[mm], adv[mm]).correlation
        res[cls] = {"bands": rows, "spearman_adv_vs_key": float(rho)}
    # gap inside bands of the key over ALL rows (both classes present)
    mm = ok; r = np.empty(mm.sum()); r[np.argsort(key[mm], kind="stable")] = np.arange(mm.sum()); lab = np.minimum((r * k / mm.sum()).astype(int), k - 1); idx = np.flatnonzero(mm)
    gaps = []
    for q in range(k):
        sel = idx[lab == q]
        if len(sel) >= 60 and len(set(y[sel])) == 2:
            gaps.append({"band": q + 1, "n": int(len(sel)), "pos_rate": float(y[sel].mean()), "key_range": [float(key[sel].min()), float(key[sel].max())],
                         "auc_T": float(roc_auc_score(y[sel], T[sel])), "auc_VA": float(roc_auc_score(y[sel], va[sel])), "gap": float(roc_auc_score(y[sel], T[sel]) - roc_auc_score(y[sel], va[sel]))})
    res["gap_within_bands_all_rows"] = gaps
    return res


def run(cell):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell); family = meta["family"]
    a = F2.F2C.ADAPTERS[cell](); bank, nuis, _ = F2.align(cell, a, ids_E, y, groups)
    r = fit_arm(family, bank, dense, y, groups); va, vat = r["_oof_VA_nl0"], r["_oof_VAT_nl0"]
    ids = list(map(str, ids_E))
    adv = mw_contrib(y, dense) - mw_contrib(y, va)
    keys, rep = raw_scores(cell, ids)
    out = {"cell": cell, "n_E": int(len(y)), "AUC": {"T": float(roc_auc_score(y, dense)), "VA_nl": float(roc_auc_score(y, va)), "VAT_nl": float(roc_auc_score(y, vat))}, "join": rep, "by_key": {}}
    for name, key in keys.items():
        out["by_key"][name] = band_readout(y, dense, va, vat, adv, key, name)
    if cell == "peer_verdict" and "reviewer_std" in keys:
        sd = keys["reviewer_std"]; ok = np.isfinite(sd)
        terc = np.nanpercentile(sd[ok], [33.3, 66.7]); lab = np.searchsorted(terc, sd)
        out["contested_vs_unanimous"] = {}
        for q, nm in enumerate(("unanimous (low reviewer std)", "middle", "contested (high reviewer std)")):
            sel = ok & (lab == q)
            if sel.sum() >= 60 and len(set(y[sel])) == 2:
                out["contested_vs_unanimous"][nm] = {"n": int(sel.sum()), "std_range": [float(sd[sel].min()), float(sd[sel].max())], "pos_rate": float(y[sel].mean()),
                                                     "auc_T": float(roc_auc_score(y[sel], dense[sel])), "auc_VA": float(roc_auc_score(y[sel], va[sel])),
                                                     "gap": float(roc_auc_score(y[sel], dense[sel]) - roc_auc_score(y[sel], va[sel])),
                                                     "auc_mean_recommendation": float(roc_auc_score(y[sel], keys["raw_score"][sel]))}
        out["auc_of_mean_recommendation_on_E"] = float(roc_auc_score(y[ok], keys["raw_score"][ok]))
    if cell == "peer_revealed" and "year" in keys:
        yr = keys["year"]; ok = np.isfinite(yr)
        out["by_year"] = {}
        for lo, hi, nm in ((0, 2019, "<=2019"), (2020, 2021, "2020-21"), (2022, 2100, ">=2022")):
            sel = ok & (yr >= lo) & (yr <= hi)
            if sel.sum() >= 40 and len(set(y[sel])) == 2:
                out["by_year"][nm] = {"n": int(sel.sum()), "auc_T": float(roc_auc_score(y[sel], dense[sel])), "auc_VA": float(roc_auc_score(y[sel], va[sel])), "gap": float(roc_auc_score(y[sel], dense[sel]) - roc_auc_score(y[sel], va[sel]))}
    out["runtime_sec"] = time.time() - t0
    (RESULTS / f"advantage_by_score_{cell}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[{cell}] AUC T {out['AUC']['T']:.3f} VA {out['AUC']['VA_nl']:.3f}; join {rep['coverage']}", flush=True)
    for name, res in out["by_key"].items():
        if "skipped" in res:
            print(f"  {name}: {res['skipped']}"); continue
        for cls in ("pos", "neg"):
            if cls in res:
                print(f"  {name} [{cls}] rho(adv,key)={res[cls]['spearman_adv_vs_key']:+.3f}  mean adv by band: " + " ".join(f"b{b['band']}({b['key_range'][0]:.0f}-{b['key_range'][1]:.0f}):{b['mean_adv']:+.3f}" for b in res[cls]["bands"]))
        print(f"  {name} gap within bands: " + " ".join(f"b{g['band']}[{g['key_range'][0]:.0f}-{g['key_range'][1]:.0f}]:{g['gap']:+.3f}(T{g['auc_T']:.2f}/VA{g['auc_VA']:.2f},n{g['n']})" for g in res["gap_within_bands_all_rows"]))
    for k in ("contested_vs_unanimous", "by_year"):
        if k in out:
            print(f"  {k}: " + "; ".join(f"{nm}: n={v['n']} gap={v['gap']:+.3f} (T {v['auc_T']:.3f} VA {v['auc_VA']:.3f})" for nm, v in out[k].items()))
    print(f"  -> {RESULTS / f'advantage_by_score_{cell}.json'} ({out['runtime_sec']:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True); a = ap.parse_args(); run(a.cell)
