#!/usr/bin/env python3
"""Exploratory H — WHERE does the articulability gap live, and what co-varies with it? (2026-09-19:
why articulability gaps exist in certain works)

Per-item decomposition of the AUC difference between the full model and the articulated model on
the E rows (Mann–Whitney): for a positive item i, u_M(i) = fraction of negatives it out-ranks under
model M; for a negative item, the fraction of positives ranked above it (sign-adjusted so that a
larger value is better for the model).  a(i) = u_T(i) − u_VA(i) is the item's contribution to the
gap; the class means of a(i) equal AUC_T − AUC_VA exactly.

Readouts:
  concentration   share of the total positive advantage carried by the top 10% / 25% of items
                  (a gap carried by a few works vs spread thinly)
  correlates      Spearman of a(i) with: text length, share of criteria the judge marked N/A
                  (how much of the item the bank "sees"), mean within-item judge SD (sampled leg,
                  if present), the holistic judge's score (if present), |T − .5| and |VA − .5|
                  (each model's confidence), posting-order / era covariates (if present)
  bins            gap inside quartiles of N/A share and of length
  examples        the 12 items with the largest a(i) per class (text snippets) and the 12 most
                  negative — the qualitative examples the reviewer asked for

Usage: python h_gap_localization.py --cell jokes_community [--cell cw_community]
Output: results/residual_battery/h_gap_localization_<cell>.json (+ _examples.md)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
RESULTS = TD / "results" / "residual_battery"
OUT = REPO / "outputs" / "residual_battery"
RESULTS.mkdir(parents=True, exist_ok=True)


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


F2 = _mod(FUSION / "f2_deconf.py", "f2_deconf_mod")
fit_arm = F2.fit_arm
N_V = {"jokes_community": 27, "cw_community": 15, "peer_verdict": 17, "peer_revealed": 17}


def mw_contrib(y, p):
    """Per-item Mann–Whitney contribution; mean over positives == AUC, mean over negatives == AUC."""
    pos, neg = p[y == 1], p[y == 0]
    u = np.zeros(len(y))
    sn = np.sort(neg); sp = np.sort(pos)
    for i in np.flatnonzero(y == 1):
        u[i] = (np.searchsorted(sn, p[i], side="left") + 0.5 * (np.searchsorted(sn, p[i], side="right") - np.searchsorted(sn, p[i], side="left"))) / len(neg)
    for i in np.flatnonzero(y == 0):
        u[i] = (len(pos) - np.searchsorted(sp, p[i], side="right") + 0.5 * (np.searchsorted(sp, p[i], side="right") - np.searchsorted(sp, p[i], side="left"))) / len(pos)
    return u


def texts_for(cell, ids):
    d = {}
    with gzip.open(FUSION / "t0_rows" / f"{cell}.texts.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "id" in r:
                d[str(r["id"])] = r["text"]
            if "uid" in r:  # some cells (bbc_mostread) carry only uid = "<fold>|<id>"
                d[str(r["uid"])] = r["text"]; d[str(r["uid"]).split("|", 1)[-1]] = r["text"]
    return [d.get(i, "") for i in ids]


def timing_for(cell, ids):
    cov = {}
    if cell == "cw_community":
        rows = {r["id"]: r for r in csv.DictReader(open(CLOSURE / "cw_community" / "cw_position_covariates.csv"))}
        cov["thread_rank_frac"] = np.array([float(rows[i]["thread_rank_frac"]) if i in rows and rows[i]["thread_rank_frac"] else np.nan for i in ids])
        cov["thread_size"] = np.array([float(rows[i]["thread_size"]) if i in rows and rows[i]["thread_size"] else np.nan for i in ids])
    if cell == "jokes_community":
        rows = {r["row_id"]: r for r in csv.DictReader(open(CLOSURE / "jokes_community" / "jokes_community_covariates.csv"))}
        cov["created_utc"] = np.array([float(rows[i]["created_utc"]) if i in rows and rows[i]["created_utc"] else np.nan for i in ids])
    return cov


def run(cell):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _t0 = F2.load_E(cell)
    family = meta["family"]; a = F2.F2C.ADAPTERS[cell]()
    bank, nuis, _ = F2.align(cell, a, ids_E, y, groups)
    nV = N_V[cell]; A = bank[:, nV:]
    r = fit_arm(family, bank, dense, y, groups)
    va, vat = r["_oof_VA_nl0"], r["_oof_VAT_nl0"]
    ids = list(map(str, ids_E)); texts = texts_for(cell, ids)
    uT, uVA, uVAT = mw_contrib(y, dense), mw_contrib(y, va), mw_contrib(y, vat)
    adv = uT - uVA; adv_vat = uVAT - uVA
    out = {"cell": cell, "n_E": int(len(y)), "AUC": {"T": float(roc_auc_score(y, dense)), "VA_nl": float(roc_auc_score(y, va)), "VAT_nl": float(roc_auc_score(y, vat))},
           "check_mean_adv_equals_gap": {"pos": float(adv[y == 1].mean()), "neg": float(adv[y == 0].mean()), "gap_T_minus_VA": float(roc_auc_score(y, dense) - roc_auc_score(y, va))}}
    # concentration
    conc = {}
    for cls, m in (("pos", y == 1), ("neg", y == 0)):
        v = np.sort(adv[m])[::-1]; tot_pos = v[v > 0].sum()
        conc[cls] = {"n": int(m.sum()), "share_items_with_positive_adv": float((v > 0).mean()),
                     "top10pct_share_of_positive_advantage": float(v[: max(1, len(v) // 10)].clip(min=0).sum() / tot_pos) if tot_pos > 0 else None,
                     "top25pct_share_of_positive_advantage": float(v[: max(1, len(v) // 4)].clip(min=0).sum() / tot_pos) if tot_pos > 0 else None,
                     "adv_p90": float(np.percentile(adv[m], 90)), "adv_p10": float(np.percentile(adv[m], 10)), "adv_sd": float(adv[m].std())}
    out["concentration"] = conc
    # covariates
    cov = {"length_chars": np.array([len(t) for t in texts], dtype=float),
           "na_share_of_criteria": np.isnan(A).mean(axis=1),
           "T_confidence": np.abs(dense - 0.5), "VA_confidence": np.abs(va - 0.5), "VA_score": va, "T_score": dense}
    cov.update(timing_for(cell, ids))
    sp = OUT / cell / "sampled__base.npz"
    if sp.exists():
        Xsd = []
        for f in sorted((OUT / cell).glob("sampled__*.npz")):
            z = np.load(f, allow_pickle=True)
            if list(map(str, z["ids"])) == ids and "X_sd" in z.files:
                Xsd.append(z["X_sd"].astype(float))
        if Xsd:
            cov["judge_within_item_sd"] = np.nanmean(np.column_stack(Xsd), axis=1)
    hp = OUT / cell / "holistic.npz"
    if hp.exists():
        z = np.load(hp, allow_pickle=True)
        if list(map(str, z["ids"])) == ids:
            cov["holistic_score010"] = z["score010_mean"].astype(float); cov["holistic_p_yes"] = z["p_yes"].astype(float)
    corr = {}
    for k, v in cov.items():
        m = np.isfinite(v)
        for cls, mc in (("all", np.ones(len(y), bool)), ("pos", y == 1), ("neg", y == 0)):
            mm = m & mc
            if mm.sum() > 50 and np.std(v[mm]) > 0:
                rho = spearmanr(adv[mm], v[mm]); corr.setdefault(k, {})[cls] = {"rho": float(rho.correlation), "p": float(rho.pvalue), "n": int(mm.sum())}
    out["correlates_spearman_adv_vs_covariate"] = corr
    # bins: gap inside quartiles of NA share and length
    bins = {}
    for k in ("na_share_of_criteria", "length_chars", "judge_within_item_sd", "thread_rank_frac"):
        if k not in cov:
            continue
        v = cov[k]; m = np.isfinite(v)
        if m.sum() < 200:
            continue
        qs = np.nanpercentile(v[m], [25, 50, 75]); lab = np.searchsorted(qs, v)
        bins[k] = {}
        for q in range(4):
            mq = m & (lab == q)
            if mq.sum() >= 60 and len(set(y[mq])) == 2:
                bins[k][f"q{q + 1}"] = {"n": int(mq.sum()), "range": [float(np.nanmin(v[mq])), float(np.nanmax(v[mq]))],
                                        "auc_T": float(roc_auc_score(y[mq], dense[mq])), "auc_VA": float(roc_auc_score(y[mq], va[mq])), "auc_VAT": float(roc_auc_score(y[mq], vat[mq])),
                                        "gap_T_minus_VA": float(roc_auc_score(y[mq], dense[mq]) - roc_auc_score(y[mq], va[mq]))}
    out["gap_within_bins"] = bins
    # examples
    ex = []
    for cls, m in (("pos", y == 1), ("neg", y == 0)):
        idx = np.flatnonzero(m); top = idx[np.argsort(adv[idx])[::-1][:12]]; bot = idx[np.argsort(adv[idx])[:12]]
        for tag, sel in (("largest_full_model_advantage", top), ("largest_articulated_advantage", bot)):
            for i in sel:
                ex.append({"class": cls, "kind": tag, "id": ids[i], "adv": float(adv[i]), "T": float(dense[i]), "VA": float(va[i]),
                           "na_share": float(cov["na_share_of_criteria"][i]), "len": int(cov["length_chars"][i]), "text": texts[i][:600]})
    out["examples"] = ex
    out["runtime_sec"] = time.time() - t0
    p = RESULTS / f"h_gap_localization_{cell}.json"; p.write_text(json.dumps(out, indent=1, default=float))
    with open(RESULTS / f"h_gap_localization_{cell}_examples.md", "w") as fh:
        fh.write(f"# {cell}: items carrying the gap (T − VA per-item Mann–Whitney advantage)\n\n")
        for e in ex:
            fh.write(f"## [{e['class']}] {e['kind']}  adv={e['adv']:+.3f}  T={e['T']:.2f} VA={e['VA']:.2f} NA-share={e['na_share']:.2f} len={e['len']}\n\n{e['text']}\n\n")
    print(f"[{cell}] AUC T {out['AUC']['T']:.3f} VA {out['AUC']['VA_nl']:.3f} VAT {out['AUC']['VAT_nl']:.3f}; adv mean pos {out['check_mean_adv_equals_gap']['pos']:+.4f} neg {out['check_mean_adv_equals_gap']['neg']:+.4f}; "
          f"conc pos top10% {conc['pos']['top10pct_share_of_positive_advantage']} neg {conc['neg']['top10pct_share_of_positive_advantage']}", flush=True)
    for k, v in corr.items():
        print(f"  corr {k:26s} " + " ".join(f"{c}: rho={d['rho']:+.3f} p={d['p']:.1e}" for c, d in v.items()), flush=True)
    for k, v in bins.items():
        print(f"  bins {k}: " + "; ".join(f"{q}: gap={d['gap_T_minus_VA']:+.3f} (T {d['auc_T']:.3f} VA {d['auc_VA']:.3f}, n={d['n']})" for q, d in v.items()), flush=True)
    print(f"  -> {p} ({out['runtime_sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", action="append", required=True)
    a = ap.parse_args()
    for c in a.cell:
        run(c)
    print("H_DONE", flush=True)
