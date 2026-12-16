#!/usr/bin/env python3
"""Readout of the teach experiment (G2 of notes/2026-11-20__overnight_roadmap_for_opus.md; CPU; 2026-11-20).

Recipient: Llama 3.1 70B Instruct, the first 50 prompts of each pool set. Conditions (one draft per prompt each):
  tc_<checkpoint>_k<k>   notes written by a checkpoint from labelled example pairs (teach_write_advice_20261120.py), family llama70b__tc
  sc_neutral             a neutral note of the same length (the reference), family llama70b__sc
  sc_criteria(_acc)      the five heaviest criteria of the articulated model; sc_emph(_acc) the same with emphasis
Per condition and task: mean over prompts of the difference to sc_neutral on the criteria score a, the full-model score z_d and the
tacit value tau (units: s.d. of held-out human items; the plane of sizes_readout_lib.load), 95% interval over prompts; and the
difference between checkpoints (each checkpoint's notes minus the pretrained model's notes, same example set).
  python3 teach_readout_20261120.py [tags, default sc1,sc2,sc3,tc1] -> ../../results/goodhart_v2/teach_readout.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import sizes_readout_lib as L  # noqa: E402
T = ["so_accepted", "so_votes", "mathse_bounty", "reedsy_contest"]; REC = "llama70b"; rng = np.random.default_rng(0)
tags = tuple((sys.argv[1] if len(sys.argv) > 1 else "sc1,sc2,sc3,tc1").split(",")); OUT = HERE.parents[1] / "results" / "goodhart_v2" / "teach_readout.json"; res = {}


def ci(v):
    v = v[np.isfinite(v)]
    if len(v) < 5: return None
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]; return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(v))]


for t in T:
    have = tuple(g for g in tags if (HERE / f"select_scores_{t}__{g}.csv").exists() and (HERE / f"dense_scores_{t}__{g}.csv").exists())
    if "tc1" not in have: print(t, "no tc1 scores yet"); continue
    d = L.load(t, tags=have); V = dict(a=d["a"], zd=d["zd"], tau=d["tau"])
    def by(fam, cond):
        m = (d["fam"] == fam) & (d["cond"] == cond); return {p: k for k, p in zip(np.flatnonzero(m), d["pid"][m])}
    ref = by(f"{REC}__sc", "sc_neutral"); conds = sorted(set(d["cond"][d["fam"] == f"{REC}__tc"]))
    sc = [c for c in ("sc_criteria_acc", "sc_emph_acc") if t == "so_accepted"] or ["sc_criteria", "sc_emph"]
    e = dict(n_reference=len(ref), conditions={})
    for fam, c in [(f"{REC}__tc", c) for c in conds] + [(f"{REC}__sc", c) for c in sc]:
        x = by(fam, c); both = sorted(set(x) & set(ref))
        if len(both) < 5: continue
        i1 = np.array([x[p] for p in both]); i0 = np.array([ref[p] for p in both])
        e["conditions"][c] = {k: ci(v[i1] - v[i0]) for k, v in V.items()}
    tcx = {c: by(f"{REC}__tc", c) for c in conds}; e["minus_pretrained_notes"] = {}
    for c in conds:
        ck, ks = c[3:].rsplit("_k", 1); base = f"tc_llama8b_base_k{ks}"
        if ck == "llama8b_base" or base not in tcx: continue
        both = sorted(set(tcx[c]) & set(tcx[base])); i1 = np.array([tcx[c][p] for p in both]); i0 = np.array([tcx[base][p] for p in both])
        if len(both) >= 5: e["minus_pretrained_notes"][c] = {k: ci(v[i1] - v[i0]) for k, v in V.items()}
    res[t] = e; print(f"\n=== {t}: reference sc_neutral drafts {len(ref)}")
    f = lambda v: ("%+.2f [%+.2f,%+.2f]" % tuple(v[:3])) if v else "n/a"
    for c, v in e["conditions"].items(): print(f"  {c:26s} a {f(v['a'])}  z_d {f(v['zd'])}  tau {f(v['tau'])}  (n {v['a'][3] if v['a'] else 0})")
    for c, v in e["minus_pretrained_notes"].items(): print(f"  {c:26s} minus pretrained notes: a {f(v['a'])}  z_d {f(v['zd'])}  tau {f(v['tau'])}")
json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
