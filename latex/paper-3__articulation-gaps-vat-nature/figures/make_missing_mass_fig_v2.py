#!/usr/bin/env python3
"""Proposed replacement for fig_missing_mass_appendix.pdf (Figure S1), for author review (2026-11-11).

Two panels over the seven campaigns of the truncation backtest (methods/taste_decomposition/results/u13_backtest_extended.json):
  a  share of each round's proposals that are criteria not seen before (Good-Turing missing mass, f1/N)
  b  held-out AUC of the articulated model after each round, minus its AUC before mining (cumulative gain)
One line per campaign, same colour in both panels, labelled at the line end in panel b.
"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
J = json.load(open(HERE.parents[2] / "methods/taste_decomposition/results/u13_backtest_extended.json"))["campaigns"]
INK, GRID, MUTED = "#1b1f26", "#e6e8ec", "#6b7280"
# campaign -> (label, colour [Okabe-Ito], marker)
C = {"BBC most-read": ("Most-read news", "#E69F00", "v"), "r/Jokes upvotes": ("Joke upvotes", "#555555", "X"),
     "Spotlight/oral pick": ("Paper prizes", "#CC79A7", "D"), "Citation percentile": ("Citations", "#882255", "d"),
     "#HashtagWars picks": ("HashtagWars picks", "#000000", "x"), "Story upvotes (WP)": ("Story upvotes", "#56B4E9", "P"),
     "N&C responded": ("Agency responded", "#009E73", "^")}
fam = [f for f in ("Helvetica", "Arial", "DejaVu Sans") if any(x.name == f for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": fam[0], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "savefig.facecolor": "white"})
MM = 1 / 25.4
fig, (a, b) = plt.subplots(1, 2, figsize=(183 * MM, 72 * MM))
for ax in (a, b):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=.4); ax.set_axisbelow(True); ax.set_xlabel("Mining round"); ax.set_xticks(range(0, 8))
ends = []
for name, (lab, col, mk) in C.items():
    v = J[name]; rs = sorted(int(k) for k in v["rounds"])
    mu = [(r, v["rounds"][str(r)]["mu"]) for r in rs if v["rounds"][str(r)].get("mu") is not None]
    a.plot([r for r, _ in mu], [m for _, m in mu], color=col, marker=mk, ms=3.2, lw=.9, mec="white", mew=.3)
    g = [(0, 0.0)] + [(r, v["rounds"][str(r)]["VA"] - v["VA0"]) for r in rs]
    b.plot([r for r, _ in g], [x for _, x in g], color=col, marker=mk, ms=3.2, lw=.9, mec="white", mew=.3)
    ends.append([g[-1][1], g[-1][0], lab, col])
a.set_xlim(.6, 7.4); a.set_ylim(0, 1); a.set_ylabel("Share of the round's proposals that are new criteria")
a.axhspan(.28, .88, color="#000000", alpha=.035, lw=0)
a.text(7.35, .91, "every round: 28-88% new", ha="right", va="bottom", fontsize=6.2, color=MUTED)
b.set_xlim(-.2, 7.4 + 3.1); b.set_xticks(range(0, 8)); b.axhline(0, color=INK, lw=.5)
b.set_ylabel("Held-out AUC gain over the starting criteria")
# end labels, spread vertically so they do not collide
ends.sort(); gap = .0052
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap: ends[i][0] = ends[i - 1][0] + gap
for (y, x, lab, col), (y0, *_rest) in zip(ends, sorted([[J[n]["rounds"][str(max(int(k) for k in J[n]["rounds"]))]["VA"] - J[n]["VA0"]] for n in C])):
    b.plot([x + .12, 7.55], [y0, y], color=col, lw=.4, alpha=.6)
    b.text(7.65, y, lab, color=INK, fontsize=6.3, va="center")
a.set_title("New criteria keep appearing", fontsize=7.5, fontweight="bold", loc="left", pad=5)
b.set_title("but they add little held-out accuracy", fontsize=7.5, fontweight="bold", loc="left", pad=5)
for lab, ax in zip("ab", (a, b)): ax.text(-.13, 1.06, lab, transform=ax.transAxes, fontsize=8, fontweight="bold")
fig.subplots_adjust(left=.07, right=.99, top=.9, bottom=.14, wspace=.2)
for ext, dpi in (("pdf", None), ("png", 500)): fig.savefig(HERE / f"fig_missing_mass_v2.{ext}", dpi=dpi)
print({n: [round(J[n]["rounds"][str(r)]["VA"] - J[n]["VA0"], 3) for r in sorted(int(k) for k in J[n]["rounds"])] for n in C})
