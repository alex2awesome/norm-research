#!/usr/bin/env python3
"""Fig 4 v2 — organizational scale and the two layers of verifiability (N&C, agree-y).

2x2: org variable (FTE headcount | docket throughput) x verifiable layer
(shallow regex V | deep verifier V_deep), per-agency held-out AUC on agree-y.
Double dissociation: headcount tracks SHALLOW checkability (rho=.50*), practice
(docket throughput) tracks DEEP verifiability (rho=.64**); cross-terms null.
Bottom strip: the requested combinations (recomputed per agency in
v4/nc_orgsize_combined.json, replication-gated): combining V+V_deep DILUTES the
throughput signal (+.30 ns); the full V+V_deep+A stack keeps it (+.48*); FTE is
null against every combination.

Data: nc_size_vat_merged.json (stored per-agency arms) + nc_orgsize_combined.json.
All stats recomputed from files at build time.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

V4 = Path("/Users/spangher/Projects/stanford-research/norm-research/datasets/notice-and-comment/v4")
rows = json.load(open(V4 / "nc_size_vat_merged.json"))
comb = json.load(open(V4 / "nc_orgsize_combined.json"))

C_SIG, C_NULL = "#46237a", "#9a9a9a"

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))

CELLS = [("fte", "V", "headcount $\\rightarrow$ shallow $V$"),
         ("dockets", "Vdeep", "throughput $\\rightarrow$ deep $V$")]

for ci, (xk, yk, title) in enumerate(CELLS):
        ax = axes[ci]
        pts = [(row[xk], row[yk], row["agency"]) for row in rows
               if row.get(xk) is not None
               and not (isinstance(row[xk], float) and np.isnan(row[xk]))
               and row.get(yk) is not None]
        x = np.array([p[0] for p in pts], float)
        y = np.array([p[1] for p in pts], float)
        rho, pv = spearmanr(x, y)
        sig = pv < .05
        col = C_SIG if sig else C_NULL
        ax.scatter(x, y, s=30, color=col, alpha=.85, zorder=3)
        for xi, yi, name in pts:
            ax.annotate(name, (xi, yi), fontsize=5.8, color="#888888",
                        xytext=(3, 2), textcoords="offset points")
        z = np.polyfit(np.log10(x), y, 1)
        xs = np.logspace(np.log10(x.min()), np.log10(x.max()), 40)
        ax.plot(xs, z[0] * np.log10(xs) + z[1], "-", color=col,
                lw=1.4 if sig else .9, alpha=.75 if sig else .4, zorder=2)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=9.8,
                     color="#222222" if sig else "#888888")
        ax.annotate(f"$\\rho$ = {rho:+.2f}{'*' * (int(pv < .05) + int(pv < .01))}  (p={pv:.3f})",
                    xy=(.04, .9), xycoords="axes fraction", fontsize=9.2,
                    fontweight="bold" if sig else "normal",
                    color="#222222" if sig else "#999999")
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, lw=.35, color="#e6e6e6")
        ax.set_axisbelow(True)
        ax.set_ylabel(("shallow $V$" if ci == 0 else "deep $V$") + " AUC (agree-y)",
                      fontsize=9.5)
axes[0].set_xlabel("agency headcount, FTE (log)", fontsize=9.5)
axes[1].set_xlabel("lifetime rulemaking dockets (log)", fontsize=9.5)

cc = comb["correlations"]
strip = ("combined $V \\cup V_{deep}$:  dockets $\\rho$=%+.2f (ns),  FTE $\\rho$=%+.2f (ns)"
         "        full $V+V_{deep}+A$ stack:  dockets $\\rho$=%+.2f$^*$ (p=%.3f),  FTE $\\rho$=%+.2f (ns)") % (
    cc["Vcombined__dockets"]["rho"], cc["Vcombined__fte"]["rho"],
    cc["ALL__dockets"]["rho"], cc["ALL__dockets"]["p"], cc["ALL__fte"]["rho"])
fig.text(.5, .015, strip, ha="center", fontsize=9.2, color="#444444")

fig.tight_layout(rect=(0, .06, 1, 1))
out = __file__.replace("make_orgsize_nc.py", "orgsize_nc.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
