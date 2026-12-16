#!/usr/bin/env python3
"""For author review (not in the paper): the criteria ladder on every task with pools (panels a and b of fig_goodhart, extended).

The articulated model is refitted on k criteria drawn at random (three draws per k; the last point is the full bank) and picks its
best of 12 generated candidates of one prompt.
a, articulated value of that pick (on the full model's axis). b, its tacit value. c, direction of the fused model's ranking among
generated candidates (0 = the criteria, 90 = tacit only), for the tasks where the fused model could be fitted; dashed, the dense model.
Thin lines are tasks; the black line is the median over tasks.
Data: results/goodhart_v2/{pool_plane_ext_ladder,pool_plane_genonly,direction_regress_*}.json
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nature_style as NS
from nature_style import W2, MM, INK, MID, LIGHT, A_COL, T_COL, F_COL
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
L = J("pool_plane_ext_ladder.json"); G = J("pool_plane_genonly.json")
KS = ["4", "8", "16", "32", "64", "all"]; X = {k: i for i, k in enumerate(KS)}
series = {}                                               # task -> {k label: dict(a, tau, angle_VAT?)}
for t, r in L.items():
    series[t] = {("all" if int(k) == r["p"] else k): e for k, e in r["ladder"].items()}
dense = [r["dense_angle"] for r in L.values()]
for s in ("CW402", "jokes", "mathse"):
    lad = G[s]["gen_only"]["ladder"]; ks = sorted(lad, key=int); d = J(f"direction_regress_{s}.json"); dk = d.get("directions", {})
    series[s] = {}
    for k in ks:
        lab = "all" if k == ks[-1] else k; e = dict(a=lad[k]["a"], tau=lad[k]["tau"])
        src = dk.get(k) or dk.get(str(k))
        if isinstance(src, dict) and "VAT" in src: e["angle_VAT"] = src["VAT"]["angle"]
        series[s][lab] = e
    if "dense_direction" in d: dense.append(d["dense_direction"]["angle"])


def panel(ax, key, col, ylab):
    M = {k: [] for k in KS}; n = 0                        # the median runs over the tasks that have every rung, so its makeup does not change along x
    for t, e in series.items():
        ks = [k for k in KS if k in e and key in e[k]]
        if len(ks) < 2: continue
        n += 1; ax.plot([X[k] for k in ks], [e[k][key] for k in ks], color=col, lw=.55, alpha=.45, zorder=2)
        if len(ks) == len(KS):
            for k in ks: M[k].append(e[k][key])
    ax.plot([X[k] for k in KS], [np.median(M[k]) for k in KS], color=INK, lw=1.4, zorder=5)
    ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS); ax.set_xlim(-.3, len(KS) - .7); ax.set_xlabel("Criteria given to the articulated model"); ax.set_ylabel(ylab)
    return (n, len(M["4"])), {k: round(float(np.median(v)), 2) for k, v in M.items() if v}


fig, axes = plt.subplots(1, 3, figsize=(W2, 62 * MM))
n1, m1 = panel(axes[0], "a", A_COL, "Articulated value of the pick (s.d.)")
n2, m2 = panel(axes[1], "tau", A_COL, "Tacit value of the pick (s.d.)"); axes[1].axhline(0, color=INK, lw=.5, zorder=1)
n3, m3 = panel(axes[2], "angle_VAT", F_COL, "Direction of the fused model's ranking")
axes[2].axhline(float(np.median(dense)), color=T_COL, lw=.9, ls=(0, (4, 2.5)), zorder=3); axes[2].axhline(0, color=INK, lw=.5, zorder=1)
axes[2].set_yticks([0, 15, 30, 45, 60, 75]); axes[2].set_yticklabels([f"{v}°" for v in (0, 15, 30, 45, 60, 75)]); axes[2].set_ylim(-8, 80)
axes[2].text(len(KS) - .75, float(np.median(dense)) + 2.5, "dense model", fontsize=6, color=MID, ha="right", va="bottom")
axes[2].text(len(KS) - .75, 1.5, "criteria only", fontsize=6, color=MID, ha="right", va="bottom"); axes[2].set_xlabel("Criteria given to the fused model")
for ax, (n, nm) in zip(axes, (n1, n2, n3)):
    ax.text(.04, {0: .96, 1: .04, 2: .115}[list(axes).index(ax)], f"{n} tasks\nmedian over the {nm} with every rung", transform=ax.transAxes, fontsize=6, color=MID, va="top" if ax is axes[0] else "bottom")
for lab, ax in zip("abc", axes): NS.panel(ax, lab, dx=-.27, dy=1.03)
fig.subplots_adjust(left=.075, right=.99, top=.93, bottom=.17, wspace=.42)
NS.save(fig, HERE, "fig_goodhart_ladder")
print(json.dumps(dict(tasks=[n1, n2, n3], median_a=m1, median_tau=m2, median_fused_angle=m3, dense_angle_median=round(float(np.median(dense)), 1)), indent=1))
