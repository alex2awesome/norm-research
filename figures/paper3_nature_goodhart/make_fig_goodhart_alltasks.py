#!/usr/bin/env python3
"""For author review (not in the paper): the preference plane summarized over tasks, drawn to Nature's figure guide.

a, human-written held-out items, 15 tasks, best of 16. b, generated candidates, best of 12 within prompt, every task with
pools (the first three plus the pool extension, open-model generators; 35 tasks on 2026-11-17).
Each model's pick: one small marker per task; large marker = median over tasks; cross = interquartile range; the dashed
line runs from the average item (origin) to the median pick.
Data: methods/taste_decomposition/results/goodhart_v2/{plane_summary,pool_plane_genonly,pool_plane_ext}.json
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nature_style as NS
from nature_style import MM, W2, INK, MID, A_COL, T_COL, F_COL
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
PL = J("plane_summary.json"); G = J("pool_plane_genonly.json"); GX = J("pool_plane_ext.json")


def cloud(ax, pts, col, label, dx, dy, ha="left"):
    P = np.array(pts); med = np.median(P, 0); q = np.percentile(P, [25, 75], 0)
    ax.scatter(P[:, 0], P[:, 1], s=5, color=col, alpha=.35, lw=0, zorder=3)
    ax.plot([0, med[0]], [0, med[1]], color=col, lw=.6, ls=(0, (4, 2.5)), zorder=2)
    ax.plot(q[:, 0], [med[1]] * 2, color=col, lw=1.1, zorder=4); ax.plot([med[0]] * 2, q[:, 1], color=col, lw=1.1, zorder=4)
    ax.scatter(*med, s=24, color=col, edgecolor="white", lw=.6, zorder=5)
    ax.text(med[0] + dx, med[1] + dy, label, fontsize=6.5, ha=ha, va="center")
    return med


fig, axes = plt.subplots(1, 2, figsize=(W2, 78 * MM), sharex=True, sharey=True)
for ax in axes:
    ax.axhline(0, color=INK, lw=.5, zorder=1); ax.axvline(0, color=INK, lw=.5, zorder=1)
    ax.set_xlim(-.2, 2.0); ax.set_ylim(-1.0, 2.0); ax.set_xticks([0, .5, 1, 1.5, 2]); ax.set_yticks([-1, 0, 1, 2])
    ax.set_xlabel("Articulated value of the pick (s.d.)")
axes[0].set_ylabel("Tacit value of the pick (s.d.)")
out = {}
ax = axes[0]; n = "16"
for m, col, lab, dx, dy, ha in (("VA", A_COL, "Articulated model", 0, -.2, "center"), ("VAT", F_COL, "Fused model", .1, -.15, "left"), ("T", T_COL, "Dense model", .1, .13, "left")):
    out["human_" + m] = cloud(ax, [(PL[t]["curves"][m][n]["d_a"], PL[t]["curves"][m][n]["d_tau"]) for t in sorted(PL)], col, lab, dx, dy, ha).tolist()
ax.text(.98, .97, f"Human-written items\n{len(PL)} tasks, best of 16", transform=ax.transAxes, fontsize=6.5, va="top", ha="right", color=MID)
ax = axes[1]; S = ["CW402", "jokes", "mathse"] + sorted(k for k, r in GX.items() if "open" in r)
e = {s: (G[s]["gen_only"] if s in G else GX[s]["open"]) for s in S}
out["gen_VA"] = cloud(ax, [(e[s]["VA_pick"]["a"]["mean"], e[s]["VA_pick"]["tau"]["mean"]) for s in S], A_COL, "Articulated model", .25, .44, "left").tolist()
out["gen_T"] = cloud(ax, [(e[s]["dense_pick"]["a"]["mean"], e[s]["dense_pick"]["tau"]["mean"]) for s in S], T_COL, "Dense model", .36, .12).tolist()
ax.text(.98, .97, f"Generated candidates\n{len(S)} tasks, best of 12 per prompt", transform=ax.transAxes, fontsize=6.5, va="top", ha="right", color=MID)
for lab, ax in zip("ab", axes): NS.panel(ax, lab, dx=-.13 if lab == "a" else -.05, dy=1.01)
fig.subplots_adjust(left=.07, right=.99, top=.95, bottom=.13, wspace=.08)
NS.save(fig, HERE, "fig_goodhart_alltasks")
print(json.dumps(out, indent=1))
