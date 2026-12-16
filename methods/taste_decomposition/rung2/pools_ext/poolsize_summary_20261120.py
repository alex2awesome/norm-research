#!/usr/bin/env python3
"""Summary table of pool_plane_poolsize_within_prompt.json (poolsize_within_prompt_20261120.py; 2026-11-20): per pool size, the number of
tasks where the generated pools' shortfall is negative (and its interval below zero), and where it lies below the same-context human
pools of the same size (intervals that do not overlap), plus the mean over tasks. -> printed, and ../../results/goodhart_v2/pool_plane_poolsize_summary.md"""
import json
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[2] / "results" / "goodhart_v2"; R = json.load(open(RES / "pool_plane_poolsize_within_prompt.json"))
GEN = ["generated, open models, same prompt", "post-trained open (chat), mixed sources, same prompt"]
HUM = ["human, same context (all held-out rows)", "human, same context (reference rows)"]
md = ["# Shortfall of the criteria pick within one prompt, by pool size (`pool_plane_poolsize_within_prompt.json`)", "",
      "Generated = open models, chat (for the nine stage tasks: post-trained open, mixed sources). Human = same context, all held-out rows where available, else reference rows.", "",
      "| k | tasks | generated < 0 (interval below 0) | mean generated | tasks with a human pool | mean human | generated below human, intervals apart |", "|---|---|---|---|---|---|---|"]
per_task = []
for k in ("2", "4", "6", "12"):
    g, hm, below, n_h, neg, neg_ci = [], [], 0, 0, 0, 0
    for t, e in R.items():
        r = e["k"].get(k, {}); G = next((r[x] for x in GEN if x in r), None)
        if not G: continue
        g.append(G["shortfall"]); neg += G["shortfall"] < 0; neg_ci += G["hi"] < 0
        H = next((r[x] for x in HUM if x in r), None)
        if H: n_h += 1; hm.append(H["shortfall"]); below += G["hi"] < H["lo"]
        per_task.append((k, t, G["shortfall"], H["shortfall"] if H else None, H["n_clusters"] if H else 0))
    md.append(f"| {k} | {len(g)} | {neg} ({neg_ci}) | {np.mean(g):+.3f} | {n_h} | {np.mean(hm) if hm else float('nan'):+.3f} | {below} of {n_h} |")
md += ["", "| k | task | generated | human same context | human contexts |", "|---|---|---|---|---|"] + [f"| {k} | {t} | {gv:+.3f} | {'' if hv is None else '%+.3f' % hv} | {n} |" for k, t, gv, hv, n in per_task]
open(RES / "pool_plane_poolsize_summary.md", "w").write("\n".join(md)); print("\n".join(md[:10]))
