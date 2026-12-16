#!/usr/bin/env python3
"""Figure 3 v2 (2026-08-26): grouped boxplots of the TWO nested shares,
one pair of boxes per group:
  amber = articulable share of recoverable signal  (best articulated -.5)/(best -.5)
  green = verifiable share of articulable signal   (V -.5)/(A_best -.5)
LHS grouped by domain, RHS grouped by channel. Data imported verbatim from the
two canonical source scripts (make_fig5_ranges.V rows; make_verifiability_
boxplots.CELLS) -- edit numbers THERE and rerun this."""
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
    spec.loader.exec_module(mod)
    return mod


f5 = load("make_fig5_ranges")            # V rows: (domain, channel, best, gap, rel_gap)
vb = load("make_verifiability_boxplots")  # CELLS: field -> channel -> (V, VA, VAn)

A_C, A_E = "#d99000", "#96660a"   # articulable share (amber, the A palette)
V_C, V_E = "#3a7d44", "#2c5e33"   # verifiable share (green, the V palette)

# ---- articulable share rows: (domain, channel, value%) ----------------------
artic = [(d, ch, 100 - rel) for d, ch, a, g, rel in f5.V]

# ---- verifiable share rows, domains harmonized to the fig5 naming -----------
DOM_MAP = {"Notice &\nComment": "Regulatory", "Patents": "Regulatory",
           "Coding": "Code"}
verif = []
for field, chs in vb.CELLS.items():
    dom = DOM_MAP.get(field, field)
    for ch, (V, VA, VAn) in chs.items():
        a_best = max(x for x in (V, VA, VAn) if x is not None)
        verif.append((dom, ch, 100 * (V - .5) / (a_best - .5)))

DOMS = f5.DOMS                      # ordered by median relative gap (ascending)
CHANS = f5.CHANS

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(10.6, 2.9),
                         gridspec_kw={"width_ratios": [7, 3.4], "wspace": .12})

W, OFF = .30, .19
for ax, groups, key in ((axes[0], DOMS, 0), (axes[1], CHANS, 1)):
    rng = np.random.default_rng(7)
    for series, off, col, ecol in ((artic, -OFF, A_C, A_E), (verif, +OFF, V_C, V_E)):
        data = [[v for row in series if row[key] == g for v in [row[2]]]
                for g in groups]
        bp = ax.boxplot(data, positions=[i + off for i in range(len(groups))],
                        widths=W, patch_artist=True, whis=(0, 100),
                        medianprops=dict(color=ecol, lw=1.6),
                        flierprops=dict(marker=""), capwidths=.16)
        for p in bp["boxes"]:
            p.set_facecolor(col); p.set_alpha(.30); p.set_edgecolor(ecol)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(ecol); w.set_linewidth(.9)
        for i, d in enumerate(data):
            ax.scatter(rng.normal(i + off, .035, len(d)), d, s=12, color=col,
                       zorder=5, alpha=.9)
    for i in range(1, len(groups), 2):
        ax.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("\n", " ") for g in groups], fontsize=8.8,
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylim(24, 103)
    ax.axhline(100, color="#bbb", lw=.7, ls=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.6)
    ax.set_xlim(-.6, len(groups) - .4)

axes[0].set_ylabel("share (\\%)".replace("\\", ""), fontsize=9.6)
axes[0].set_title("by domain", fontsize=9.8, style="italic", color="#333", pad=3)
axes[1].set_title("by preference channel", fontsize=9.8, style="italic",
                  color="#333", pad=3)
axes[1].set_yticklabels([])

from matplotlib.patches import Patch
fig.legend(handles=[
    Patch(facecolor=A_C, alpha=.45, edgecolor=A_E,
          label="articulable share of recoverable signal"),
    Patch(facecolor=V_C, alpha=.45, edgecolor=V_E,
          label="verifiable share of articulable signal"),
], frameon=False, fontsize=8.6, ncol=2, loc="lower center",
   bbox_to_anchor=(0.5, -0.30), handlelength=1.4, columnspacing=2.0)

plt.savefig(os.path.join(HERE, "fig3_grouped.pdf"), bbox_inches="tight")
print("wrote fig3_grouped.pdf")
