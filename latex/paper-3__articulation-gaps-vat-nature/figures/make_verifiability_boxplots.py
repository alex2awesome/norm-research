#!/usr/bin/env python3
"""fig:verifiability-boxplots — per field, the verifiable share of articulable
signal across preference signals (channels). Share = (V - .5)/(A_best - .5)
with A_best = max(V, VA, VA_new) per cell (verifiable metrics are a subset of
articulable ones, so share <= 1 by construction). Numbers = the same canonical
channel dicts as make_fig2_channels.py / make_fig2_community.py (notebook
master-ladder frame, 2026-08-18/19 state)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# field: {channel: (V, VA, VA_new)}
CELLS = {
 "Math":             {"verdict": (.591, .632, None), "curated": (.708, .771, .772),
                      "community": (.575, .611, .640)},
 "Coding":           {"verdict": (.550, .631, .638), "curated": (.743, .754, None),
                      "community": (.638, .710, None)},
 "Notice &\nComment": {"verdict": (.711, .775, .791), "curated": (.591, .612, None)},
# "Patents":          {"verdict": (.627, .668, None)},  # WITHDRAWN 2026-09-10: label-conditional candidate set (gold ref appended to positives only)
 "Peer\nreview":     {"verdict": (.610, .654, .668), "curated": (.531, .529, .589),
                      "community": (.695, .655, .724)},
 "Journalism":       {"verdict": (.653, .681, .744), "curated": (.643, .729, None),
                      "community": (.672, .737, .778)},
 "Humor":            {"verdict": (.569, .529, .703), "community": (.634, .689, .721)},
 "Creative\nwriting": {"curated": (.573, .605, None), "community": (.609, .650, .665)},  # V rebased 2026-09-08 to matched 7,008-row population (was .589, retired 2,000-row frame)
}

MARK = {"verdict": "s", "curated": "D", "community": "o"}


def share(V, VA, VAn):
    a_best = max(x for x in (V, VA, VAn) if x is not None)
    return (V - .5) / (a_best - .5)


data = {f: {ch: share(*v) for ch, v in chs.items()} for f, chs in CELLS.items()}
order = sorted(data, key=lambda f: -np.median(list(data[f].values())))

plt.rcParams.update({"font.size": 11, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, ax = plt.subplots(figsize=(9.6, 3.4))
for i, f in enumerate(order):
    vals = list(data[f].values())
    ax.boxplot([vals], positions=[i], widths=.5, showcaps=False,
               medianprops=dict(color="#369661", lw=2),
               boxprops=dict(color="#888"), whiskerprops=dict(color="#888"))
    for ch, v in data[f].items():
        ax.scatter([i], [v], marker=MARK[ch], s=42, zorder=3,
                   color="#369661", edgecolor="white", lw=.6)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order)
ax.set_ylabel("verifiable share of\narticulable signal")
ax.set_ylim(0, 1.05)
ax.axhline(1.0, color="#bbb", lw=.7, ls=":")
ax.spines[["top", "right"]].set_visible(False)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker=m, ls="", color="#369661",
                          markeredgecolor="white", label=ch)
                   for ch, m in MARK.items()],
          frameon=False, loc="lower left", fontsize=9, ncol=3)
plt.tight_layout()
plt.savefig("fig_verifiability_boxplots.pdf", bbox_inches="tight")

for f in order:
    v = {ch: round(x, 3) for ch, x in data[f].items()}
    print(f.replace(chr(10), " "), v, "median", round(np.median(list(v.values())), 3))
