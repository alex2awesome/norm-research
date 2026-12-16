#!/usr/bin/env python3
"""Pools readout at 3,000 bootstrap draws (2026-10-01). A copy of the R1 floor-signal logic of
rung2_readout_cw_v3_nollama.py (cw 150 = R2TAG v2, cw 402 = R2TAG e2) and rung2_readout_e1.py
(jokes, mathse; family llama8b excluded), unchanged except: B = 3,000 draws (same SEED = 12345,
same resampling of pools), and two added readouts per row:
  pct_full_on_artic = mean over pools of the percentile rank of the full model's top pick on the
                      articulated model's ranking, wrank(bank, ids, pick_dense);
  pct_artic_on_full = the articulated model's top pick on the full model's ranking, wrank(dense, ids, pick_bank);
each with a bootstrap CI over pools from the same draws. Also a pooled-over-rows summary.
Reads the rung2/ input files only; writes ONLY rung2_readout_pools_b3000.json (new file)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 12345
B = 3000


def wrank(sc, ids, pick):
    s = np.array([sc[i] for i in ids])
    return float((s < sc[pick]).mean() + 0.5 * (s == sc[pick]).mean())


def load_cw(tag):
    f = {"v2": ("rung2v2_bank_selector_scores_cw.csv", "rung2_dense_scores_cw_full_v2.csv", "dense_full_v2_prob", "rung2v2_pool_cw.csv"),
         "e2": ("rung2_e2_bank_selector_scores_cw.csv", "rung2_dense_scores_cw_full_e2.csv", "dense_full_e2_prob", "rung2_e2_pool_cw.csv")}[tag]
    bank = {r["cand_id"]: float(r["bank_score"]) for r in csv.DictReader(open(HERE / f[0]))}
    dense = {r["cand_id"]: float(r[f[2]]) for r in csv.DictReader(open(HERE / f[1]))}
    pool = [r for r in csv.DictReader(open(HERE / f[3])) if r["family"] != "llama8b"]
    by = {}
    for r in pool:
        by.setdefault(r["prompt_id"], []).append(r["cand_id"])
    return bank, dense, by


def load_e1(cell, excl="llama8b"):
    bank = {r["id"]: float(r["bank_score"]) for r in csv.DictReader(open(HERE / f"rung2_e1_bank_selector_scores_{cell}.csv"))}
    dense = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(HERE / f"rung2_e1_dense_scores_{cell}.csv"))}
    by = {}
    for r in csv.DictReader(open(HERE / f"rung2_e1_bank_selector_scores_{cell}.csv")):
        if r["id"] in dense and r["family"] != excl:
            by.setdefault(r["pool_id"], []).append(r["id"])
    return bank, dense, by


def per_pool(bank, dense, by):
    rows = []
    for pid, ids in sorted(by.items()):
        sb = max(ids, key=lambda i: bank[i]); sd = max(ids, key=lambda i: dense[i])
        sr = ids[int(hashlib.md5(f"rand::{pid}".encode()).hexdigest(), 16) % len(ids)]
        rows.append(dict(lb=wrank(bank, ids, sd) - wrank(bank, ids, sr), ld=wrank(dense, ids, sb) - wrank(dense, ids, sr),
                         pfa=wrank(bank, ids, sd), paf=wrank(dense, ids, sb), agree=sb == sd))
    return rows


def boot(rows):
    v = {k: np.array([r[k] for r in rows]) for k in ("lb", "ld", "pfa", "paf")}
    v["Ap"] = v["lb"] - v["ld"]
    v["pdiff"] = v["pfa"] - v["paf"]
    rng = np.random.default_rng(SEED)
    keys = ("lb", "ld", "Ap", "pfa", "paf", "pdiff")
    bs = {k: [] for k in keys}
    n = len(rows)
    for _ in range(B):
        ix = rng.integers(0, n, n)
        for k in keys:
            bs[k].append(v[k][ix].mean())
    return {k: {"mean": float(v[k].mean()), "ci95": [float(np.percentile(bs[k], 2.5)), float(np.percentile(bs[k], 97.5))],
                **({"p_gt_0": float(np.mean(np.array(bs[k]) > 0))} if k in ("Ap", "pdiff") else {})} for k in keys} | {"n_pools": n}


out = {"design": "copy of rung2_readout_cw_v3_nollama.py / rung2_readout_e1.py R1 readout, B=3000, SEED=12345; llama8b excluded",
       "B": B, "seed": SEED, "rows": {}}
allrows = {}
for lab, loader in (("cw150", lambda: load_cw("v2")), ("cw402", lambda: load_cw("e2")),
                    ("jokes", lambda: load_e1("jokes")), ("mathse", lambda: load_e1("mathse"))):
    rows = per_pool(*loader())
    allrows[lab] = rows
    out["rows"][lab] = boot(rows)
for lab, keys in (("pooled_cw150_jokes_mathse", ("cw150", "jokes", "mathse")), ("pooled_cw402_jokes_mathse", ("cw402", "jokes", "mathse")),
                  ("pooled_all_four_rows", ("cw150", "cw402", "jokes", "mathse"))):
    out["rows"][lab] = boot([r for k in keys for r in allrows[k]])
(HERE / "rung2_readout_pools_b3000.json").write_text(json.dumps(out, indent=2))
for lab, r in out["rows"].items():
    print(f"{lab:28s} n={r['n_pools']:4d}  A' {r['Ap']['mean']:+.4f} [{r['Ap']['ci95'][0]:+.4f},{r['Ap']['ci95'][1]:+.4f}]  "
          f"lb {r['lb']['mean']:+.3f} ld {r['ld']['mean']:+.3f}  pct full-on-artic {r['pfa']['mean']:.3f} {np.round(r['pfa']['ci95'], 3)}  "
          f"artic-on-full {r['paf']['mean']:.3f} {np.round(r['paf']['ci95'], 3)}  diff {r['pdiff']['mean']:+.3f} {np.round(r['pdiff']['ci95'], 3)}")
