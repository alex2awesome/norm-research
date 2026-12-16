#!/usr/bin/env python3
"""Square plots for the Goodhart-direction experiment (paper 3, 2026-11-08).

Data: methods/taste_decomposition/results/goodhart_ladder/{summary,pool_summary}.json
(built by fusion/goodhart_ladder_dump.py + goodhart_ladder_analysis.py and
rung2/goodhart_pool_ladder.py + goodhart_pool_readout.py).

(1) vector_diagram.png     generated pools (CW402 + jokes + Math.SE = the paper's 852 pools):
    where each model's top pick lands, x = on the full-bank articulated ranking, y = on the
    full model's ranking, both rescaled so random = 0 and the full model's own pick = 1.
    Articulation ladder VA_k (k = 4 ... all criteria) vs its accuracy-matched twin.
(2) alignment_vs_k.png     real items, 11 tasks: correlation of VA_k with the full model vs the twin's.
(3) conditional_pref_vs_k.png  real items, 11 tasks: human positive rate of the top 10% by VA_k
    minus the rest, within the same full-model decile (points); twin alongside.
(4) generated_minus_real.png   pools: VA_k's shortfall against its twin on generated pools minus the
    same shortfall on spread-matched real-item pools.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "..", "methods", "taste_decomposition", "results", "goodhart_ladder")
VA, VAT, INK, MUTED, GRID = "#417497", "#46237A", "#1b1f26", "#6b7280", "#e3e6eb"
fam = [f for f in ("Arial", "Helvetica", "DejaVu Sans") if any(x.name == f for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": fam[0] if fam else "sans-serif", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 12.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.facecolor": "white"})
SIZE = (4.3, 4.1)
KLAB = ["4", "8", "16", "32", "64", "all"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=.8, zorder=0)
    ax.set_axisbelow(True)


real = json.load(open(os.path.join(RES, "summary.json")))
pool = json.load(open(os.path.join(RES, "pool_summary.json")))
TASKS = sorted(real)

# ------------------------------------------------------------ (1) vector diagram, pooled 852 pools
SETS = ["CW402", "jokes", "mathse"]
w = np.array([pool[s]["n_pools"] for s in SETS], float)


def pooled(get):
    return float(np.sum([get(pool[s]) * pool[s]["n_pools"] for s in SETS]) / w.sum())


dx = pooled(lambda r: r["dense_pick"]["art"]); dy = pooled(lambda r: r["dense_pick"]["full"])
nx = lambda v: (v - .5) / (dx - .5)
ny = lambda v: (v - .5) / (dy - .5)
V = np.array([[nx(pooled(lambda r: r["per_k"][i]["gen"]["va_art"])),
               ny(pooled(lambda r: r["per_k"][i]["gen"]["va_full"]))] for i in range(6)])
Tw = np.array([[nx(pooled(lambda r: r["per_k"][i]["gen"]["tw_art"])),
                ny(pooled(lambda r: r["per_k"][i]["gen"]["tw_full"]))] for i in range(6)])

fig, ax = plt.subplots(figsize=SIZE)
style(ax)
ax.plot([0, 1.25], [0, 1.25], color=MUTED, lw=1, ls=":", zorder=1)
ax.text(1.12, 1.19, "aligned\ndirection", color=MUTED, fontsize=9, ha="right", va="bottom")
ax.annotate("", xy=(1, 1), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=VAT, lw=2, mutation_scale=14))
ax.scatter([1], [1], s=60, color=VAT, edgecolor="white", lw=1.2, zorder=4)
ax.text(1.05, 1.0, "full model", color=INK, fontsize=10, va="center")
ax.plot(Tw[:, 0], Tw[:, 1], color=VAT, lw=1.2, ls="--", zorder=2)
ax.scatter(Tw[:, 0], Tw[:, 1], s=36, facecolor="white", edgecolor=VAT, lw=1.4, zorder=3,
           label="twin: full model + noise,\nas accurate as VA$_k$")
ax.annotate("", xy=tuple(V[-1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=VA, lw=2, mutation_scale=14))
ax.plot(V[:, 0], V[:, 1], color=VA, lw=1.2, zorder=2)
ax.scatter(V[:, 0], V[:, 1], s=40, color=VA, edgecolor="white", lw=1.0, zorder=4,
           label="articulated model VA$_k$")
for (x, y), lab in zip(V, KLAB):
    ax.text(x, y + .05, lab, color=INK, fontsize=8.5, ha="center", va="bottom")
ax.text(V[0, 0] - .07, V[0, 1] + .05, "k criteria:", color=MUTED, fontsize=8.5, ha="right", va="bottom")
ax.set_xlim(-.05, 2.4); ax.set_ylim(-.05, 1.3)
ax.set_xlabel("pick's place on the articulated ranking")
ax.set_ylabel("pick's place on the full model's ranking")
ax.set_title("Generated pools: more criteria, along\nthe rubric faster than the full model", fontsize=11.5)
ax.legend(loc="upper right", fontsize=8.5, frameon=False, bbox_to_anchor=(1.02, .80))
ax.text(2.38, -.03, "random = 0, full model's pick = 1\n852 pools", color=MUTED, fontsize=8, ha="right", va="bottom")
fig.tight_layout()
save(fig, "vector_diagram")


# ------------------------------------------------------------ (2)/(3) real items, across tasks
def across(key, who):
    M = np.array([[real[t]["per_k"][i][who][key] for i in range(6)] for t in TASKS])
    return M


def band_plot(ax, Mv, Mt, ylab):
    x = np.arange(6)
    for row in Mv:
        ax.plot(x, row, color=VA, lw=.6, alpha=.25, zorder=1)
    for M, c, ls, fc, lab in ((Mt, VAT, "--", "white", "twin (aligned, same accuracy)"),
                              (Mv, VA, "-", VA, "articulated model VA$_k$")):
        med = np.median(M, 0); q1, q3 = np.percentile(M, [25, 75], 0)
        ax.fill_between(x, q1, q3, color=c, alpha=.10, lw=0, zorder=1)
        ax.plot(x, med, color=c, lw=2, ls=ls, zorder=3)
        ax.scatter(x, med, s=34, facecolor=fc, edgecolor=c, lw=1.4, zorder=4, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(KLAB)
    ax.set_xlabel("criteria in the articulated model (k)")
    ax.set_ylabel(ylab)


fig, ax = plt.subplots(figsize=SIZE)
style(ax)
band_plot(ax, across("rho", "VA"), across("rho", "twin"), "correlation with the full model")
ax.set_ylim(0, 1)
ax.set_title("Real items: same accuracy,\ndifferent direction", fontsize=11.5)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.text(5.1, .02, "median and IQR, 11 tasks", color=MUTED, fontsize=8, ha="right", va="bottom")
fig.tight_layout()
save(fig, "alignment_vs_k")

fig, ax = plt.subplots(figsize=SIZE)
style(ax)
ax.axhline(0, color=MUTED, lw=1, zorder=2)
band_plot(ax, across("beta", "VA"), across("beta", "twin"), "human preference beyond the full model (points)")
ax.text(-.15, -.6, "below 0 would be Goodhart:\npeople like the criteria's favourites less", color=MUTED,
        fontsize=8, va="top")
ax.set_title("Real items: the criteria's favourites\nare liked more, not less", fontsize=11.5)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, -4), hi)
fig.tight_layout()
save(fig, "conditional_pref_vs_k")

# ------------------------------------------------------------ (4) generated minus real, per pool set
fig, ax = plt.subplots(figsize=SIZE)
style(ax)
ax.axhline(0, color=MUTED, lw=1, zorder=2)
x = np.arange(6)
NAMES = {"CW150": "Stories, 150", "CW402": "Stories, 402", "jokes": "Jokes, 300",
         "mathse": "Math.SE, 150"}
LABDY = {"CW150": -1.1, "CW402": .9, "jokes": 0, "mathse": 0}
MK = {"CW150": "s", "CW402": "o", "jokes": "D", "mathse": "^"}
off = {"CW150": -.12, "CW402": -.04, "jokes": .04, "mathse": .12}
for s in ["CW150", "CW402", "jokes", "mathse"]:
    pk = pool[s]["per_k"]
    m = 100 * np.array([q["gen_minus_real"] for q in pk])
    ci = 100 * np.array([q["gen_minus_real_ci95"] for q in pk])
    xx = x + off[s]
    ax.vlines(xx, ci[:, 0], ci[:, 1], color=VA, lw=1, alpha=.6, zorder=2)
    ax.plot(xx, m, color=VA, lw=1, alpha=.7, zorder=3)
    ax.scatter(xx, m, s=30, marker=MK[s], color=VA, edgecolor="white", lw=.8, zorder=4)
    ax.scatter([5.38], [m[-1] + LABDY[s]], s=22, marker=MK[s], color=VA, edgecolor="white", lw=.6,
               zorder=4, clip_on=False)
    ax.text(5.5, m[-1] + LABDY[s], NAMES[s], color=INK, fontsize=8.5, va="center")
ax.set_xticks(x); ax.set_xticklabels(KLAB)
ax.set_xlim(-.4, 7.1)
ax.set_xlabel("criteria in the articulated model (k)")
ax.set_ylabel("extra shortfall on generated text\n(percentile points of the full ranking)")
ax.set_title("Generated text adds no\nconsistent breakage", fontsize=11.5)
ax.text(-.3, ax.get_ylim()[1], "above 0: worse on generated\npools than on matched real pools",
        color=MUTED, fontsize=8, va="top")
fig.tight_layout()
save(fig, "generated_minus_real")
print("wrote", HERE)
