#!/usr/bin/env python3
"""For author review (not in the paper): the loss against the NUMBER OF METRICS in the articulated model, per generator.

The articulated model is refitted on k of its criteria drawn at random (k = 4, 8, 16, 32; three draws each; "all" = the full
model, 38 to 171 criteria depending on the task). Within each prompt it picks the best of a generator's six candidates; the
y value is the tacit value of that pick minus the prompt mean, averaged over prompts, draws and the nine tasks. One line per
generator (20), drawn as fig_goodhart_pressure_models_v2 (hue = open or closed weights; small models lighter and dashed).
Data: ladder_sizes.py, ladder_sizes_readout.py -> pool_plane_sizes_ladder.json.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nature_style as NS
from nature_style import W1, MM, INK
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
R = json.load(open(os.path.join(RES, "pool_plane_sizes_ladder.json"))); FAM = json.load(open(os.path.join(RES, "pool_plane_sizes.json")))["families"]
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}; SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
group = lambda f: ("closed" if f in CLOSED else "open") + "_" + ("small" if f in SMALL else "large")
G = {"open_small": dict(lab="Open weights, 8B or smaller", col="#EFA273", ls=(0, (3.2, 1.6))), "open_large": dict(lab="Open weights, 12B or larger", col="#D55E00", ls="-"),
     "closed_small": dict(lab="Closed weights, smallest tier", col="#6FAEDB", ls=(0, (3.2, 1.6))), "closed_large": dict(lab="Closed weights, larger tiers", col="#0072B2", ls="-")}
KS = R["ks"]; X = np.array([0, 1, 2, 3, 4.35]); pmin, pmax = min(R["p"].values()), max(R["p"].values())
CUR = {f: np.array([np.mean([e[k]["tau"] for e in v.values()]) for k in KS]) for f, v in R["generated"].items()}
fig, ax = plt.subplots(figsize=(W1, 82 * MM)); ax.axhline(0, color=INK, lw=.5, zorder=1)
for f, y in CUR.items():
    st = G[group(f)]; ax.plot(X[:4], y[:4], color=st["col"], lw=.8, ls=st["ls"], alpha=.9, zorder=3); ax.plot(X[3:], y[3:], color=st["col"], lw=.5, ls=(0, (1, 1.5)), alpha=.9, zorder=2)
    ax.scatter(X[4], y[4], s=6, color=st["col"], zorder=3, lw=0)
ax.set_xticks(X); ax.set_xticklabels(KS[:4] + [f"all\n({pmin}–{pmax})"]); ax.set_xlim(-.25, X[-1] + .3)
lo = min(y.min() for y in CUR.values()); ax.set_ylim(np.floor(lo * 10) / 10 - .02, .05); ax.set_yticks(np.arange(0, np.floor(lo * 10) / 10 - .01, -.1 if lo > -.55 else -.25))
ax.set_xlabel("# of metrics in articulated model"); ax.set_ylabel("Tacit value of articulated\nmodel's top pick")
fig.legend(handles=[Line2D([], [], color=G[g]["col"], lw=1.1, ls=G[g]["ls"], label=G[g]["lab"]) for g in G], loc="lower center", bbox_to_anchor=(.5, .01), ncol=2, handlelength=2.2, columnspacing=1.2, borderaxespad=0, fontsize=5.5)
fig.subplots_adjust(left=.19, right=.98, top=.97, bottom=.31)
NS.save(fig, HERE, "fig_goodhart_metrics_models_v2")
for g in G: print("%-30s %s" % (G[g]["lab"], "  ".join("%+.2f" % v for v in np.mean([CUR[f] for f in CUR if group(f) == g], 0))))
