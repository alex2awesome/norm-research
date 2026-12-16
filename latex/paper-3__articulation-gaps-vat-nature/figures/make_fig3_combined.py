#!/usr/bin/env python3
"""Combined main-text Figure 3 (2026-08-26): the two articulability-gap
box panels of fig5_gaps.pdf (make_fig5_ranges.py) PLUS the verifiable-share
panel of fig_verifiability_boxplots.pdf (make_verifiability_boxplots.py),
squeezed into one row. Data is imported verbatim from both source scripts'
canonical dicts -- edit numbers THERE, then rerun this."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # side effect: rewrites the source PDFs (harmless)
    return mod


f5 = load("make_fig5_ranges")          # V (gap rows), DOMS, CHANS
vb = load("make_verifiability_boxplots")  # data (field -> channel -> share), order

GAPC, GECC = "#c9552e", "#7a3b26"
VC = "#3a7d44"
MARK = {"verdict": "s", "curated": "D", "community": "o"}

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 3, figsize=(13.6, 2.75),
                         gridspec_kw={"width_ratios": [6.6, 3.2, 5.4],
                                      "wspace": .30})

# ---- panels (a) + (b): relative articulability gap, by domain / by channel --
for ax, groups, key_idx, hide in ((axes[0], f5.DOMS, 0, False),
                                  (axes[1], f5.CHANS, 1, True)):
    rng = np.random.default_rng(7)
    data = [[row[4] for row in f5.V if row[key_idx] == g] for g in groups]
    bp = ax.boxplot(data, positions=range(len(groups)), widths=.58,
                    patch_artist=True, whis=(0, 100),
                    medianprops=dict(color=GECC, lw=1.6),
                    flierprops=dict(marker=""), capwidths=.3)
    for p in bp["boxes"]:
        p.set_facecolor(GAPC); p.set_alpha(.28); p.set_edgecolor(GECC)
    for w in bp["whiskers"] + bp["caps"]:
        w.set_color(GECC); w.set_linewidth(.9)
    for i, d in enumerate(data):
        ax.scatter(rng.normal(i, .05, len(d)), d, s=13, color=GAPC, zorder=5, alpha=.9)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("\n", " ") for g in groups], fontsize=8.6,
                       rotation=32, ha="right", rotation_mode="anchor")
    ax.set_ylim(-1.5, 46)
    ax.axhline(0, color="gray", lw=.5, ls=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.4)
    ax.set_xlim(-.6, len(groups) - .4)
    if hide:
        ax.set_yticklabels([])
axes[0].set_ylabel("articulability gap, % of\nrecoverable signal", fontsize=9.2)
axes[0].set_title("(a) articulability gap --- by domain", fontsize=9.4,
                  style="italic", color="#333", pad=3)
axes[1].set_title("(b) by channel", fontsize=9.4, style="italic",
                  color="#333", pad=3)

# ---- panel (c): verifiable share of articulable signal, by field -----------
ax = axes[2]
for i, f in enumerate(vb.order):
    vals = list(vb.data[f].values())
    ax.boxplot([vals], positions=[i], widths=.5, showcaps=False,
               medianprops=dict(color=VC, lw=1.8),
               boxprops=dict(color="#888"), whiskerprops=dict(color="#888"))
    for ch, v in vb.data[f].items():
        ax.scatter([i], [v], marker=MARK[ch], s=34, zorder=3,
                   color=VC, edgecolor="white", lw=.6)
ax.set_xticks(range(len(vb.order)))
ax.set_xticklabels([f.replace("\n", " ") for f in vb.order], fontsize=8.6,
                   rotation=32, ha="right", rotation_mode="anchor")
ax.set_ylabel("verifiable share of\narticulable signal", fontsize=9.2)
ax.set_ylim(0, 1.05)
ax.axhline(1.0, color="#bbb", lw=.7, ls=":")
ax.tick_params(axis="y", labelsize=8.4)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_title("(c) verifiable share --- by field", fontsize=9.4,
             style="italic", color="#333", pad=3)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker=m, ls="", color=VC,
                          markeredgecolor="white", label=ch)
                   for ch, m in MARK.items()],
          frameon=False, loc="lower left", fontsize=7.6, ncol=1,
          borderpad=.1, handletextpad=.2, labelspacing=.25)

plt.savefig(os.path.join(HERE, "fig3_combined.pdf"), bbox_inches="tight")
print("wrote fig3_combined.pdf")
