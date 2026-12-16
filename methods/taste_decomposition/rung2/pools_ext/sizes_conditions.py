#!/usr/bin/env python3
"""Generator size ladder: how far do the instruction conditions move a generator's text? (2026-11-18)

Per generator and task, among the candidates of one prompt (first 50 pools), on the axes of sizes_readout.py:
  sd_a5, sd_d5     s.d. of the articulated score / of the dense score across the five shared instruction conditions
                   (plain, human, veryhuman, casual, literary), prompt mean removed
  noise_a, noise_d the same spread between two samples of ONE instruction (plain and plain_b; closed models only): sampling noise
  cond_a, cond_tau mean articulated score and mean tacit component of each condition minus the prompt mean
  r5               correlation of the two models' scores across the five conditions within prompt
Prints means over tasks per generator; writes ../../results/goodhart_v2/pool_plane_sizes_conditions.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2, gen_spec as G
import sizes_readout_lib as L
from sizes_readout_lib import TASKS, FAM, load
SH = ["plain", "human", "veryhuman", "casual", "literary"]
out = {}
for t, ps in TASKS.items():
    d = load(t)
    if d is None: continue
    keep = {p["pool_id"] for p in G.load_pools(ps)[:50]}; a, zd, tau, fam, pid, cond = d["a"], d["zd"], d["tau"], d["fam"], d["pid"], d["cond"]
    for f in sorted(set(fam) - {"real"}):
        if f not in FAM: continue
        m = (fam == f) & np.isin(pid, list(keep)); da, dd, dt, na, nd = [], [], {c: [] for c in SH}, [], []; ca = {c: [] for c in SH}
        for u in np.unique(pid[m]):
            q = np.flatnonzero(m & (pid == u)); by = {cond[i]: i for i in q}
            if not all(c in by for c in SH): continue
            ix = np.array([by[c] for c in SH]); da.append(a[ix] - a[ix].mean()); dd.append(zd[ix] - zd[ix].mean())
            for c in SH: ca[c].append(a[by[c]] - a[ix].mean()); dt[c].append(tau[by[c]] - tau[ix].mean())
            if "plain_b" in by: na.append(a[by["plain"]] - a[by["plain_b"]]); nd.append(zd[by["plain"]] - zd[by["plain_b"]])
        if len(da) < 15: continue
        da, dd = np.array(da), np.array(dd)
        out.setdefault(f, {})[t] = dict(sd_a5=float(da.std()), sd_d5=float(dd.std()), r5=float(np.corrcoef(da.ravel(), dd.ravel())[0, 1]),
                                        noise_a=float(np.std(na) / np.sqrt(2)) if len(na) > 10 else None, noise_d=float(np.std(nd) / np.sqrt(2)) if len(nd) > 10 else None,
                                        cond_a={c: float(np.mean(ca[c])) for c in SH}, cond_tau={c: float(np.mean(dt[c])) for c in SH}, sd_cond_mean_a=float(np.std([np.mean(ca[c]) for c in SH])))
json.dump(out, open(HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_sizes_conditions.json", "w"), indent=1)
mean = lambda f, k: float(np.mean([v[k] for v in out[f].values() if v[k] is not None])) if any(v[k] is not None for v in out[f].values()) else float("nan")
print("%-9s %-13s %5s | spread across the 5 instructions: criteria, dense | two samples of one instruction: criteria, dense | r | systematic shift of the criteria score by instruction" % ("line", "model", "tasks"))
for line in ("Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4", "Claude", "OpenAI"):
    for f in sorted((f for f in out if FAM[f][0] == line), key=lambda f: FAM[f][1]):
        cm = {c: np.mean([v["cond_a"][c] for v in out[f].values()]) for c in SH}; ct = {c: np.mean([v["cond_tau"][c] for v in out[f].values()]) for c in SH}
        print("%-9s %-13s %5d | %.2f  %.2f | %5.2f  %5.2f | %+.2f | %.2f | criteria: %s | tacit: %s" % (line, FAM[f][2], len(out[f]), mean(f, "sd_a5"), mean(f, "sd_d5"), mean(f, "noise_a"), mean(f, "noise_d"), mean(f, "r5"), mean(f, "sd_cond_mean_a"),
              " ".join(f"{c[:4]} {cm[c]:+.2f}" for c in SH), " ".join(f"{c[:4]} {ct[c]:+.2f}" for c in SH)))
    print()
