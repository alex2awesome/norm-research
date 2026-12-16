#!/usr/bin/env python3
"""For author review (not in the paper): why a task falls in its regime (35 tasks, pool_plane_regimes.json).

a  The two quantities that define the regimes: the tacit value of the articulated model's pick among human-written items
   (random pools of 12 human items) against the same among generated candidates. On the diagonal the two are equal; a task
   below it loses more on generated text. Bars are 95% intervals.
b  Agreement of the two models (correlation of their scores within a pool) on human text against generated text.
c  The generated-text value against the agreement on human text.
Markers as fig_goodhart_regimes.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
import nature_style as NS
from nature_style import MM, W2, INK, MID, LIGHT, RULE, T_COL, T_MID, T_TINT
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
ROWS = json.load(open(os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2", "pool_plane_regimes.json")))["rows"]
ORDER = ["specific", "inseparable", "shared", "none"]
REG = {"specific": (T_COL, "white", .4, "o", "Loss specific to generated text"), "inseparable": (T_MID, "white", .4, "o", "Loss present, not separable from human text"),
       "shared": (T_TINT, T_COL, .6, "s", "Loss also present among human text"), "none": ("white", INK, .7, "D", "No loss")}
n_of = {g: sum(r["regime"] == g for r in ROWS) for g in ORDER}; B = {r["task"]: r for r in ROWS}


def pt(ax, r, x, y, s=15):
    fc, ec, ew, mk, _ = REG[r["regime"]]
    ax.scatter([x], [y], s=s * (.8 if mk == "D" else 1), marker=mk, facecolor=fc, edgecolor=ec, lw=ew, zorder=4 + (r["regime"] == "specific"), clip_on=False)


def note(ax, text, xy, dxy, ha="left", va="center"):
    ax.annotate(text, xy=xy, xytext=(xy[0] + dxy[0], xy[1] + dxy[1]), fontsize=5.5, color=MID, ha=ha, va=va, arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.4, shrinkA=1, shrinkB=2.6), zorder=6)


fig, axes = plt.subplots(1, 3, figsize=(W2, 78 * MM))
# ---- a
ax = axes[0]; lim = (-1.0, .62)
ax.plot(lim, lim, color=INK, lw=.5, zorder=1); ax.axhline(0, color=RULE, lw=.5, zorder=0); ax.axvline(0, color=RULE, lw=.5, zorder=0)
for r in ROWS:
    ax.plot([r["human_lo"], r["human_hi"]], [r["tau"]] * 2, color=LIGHT, lw=.4, zorder=2); ax.plot([r["human"]] * 2, [r["tau_lo"], r["tau_hi"]], color=LIGHT, lw=.4, zorder=2); pt(ax, r, r["human"], r["tau"])
ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal"); ax.set_xticks([-1, -.5, 0, .5]); ax.set_yticks([-1, -.5, 0, .5])
ax.set_xlabel("Tacit value of the pick among\nhuman-written items (s.d.)"); ax.set_ylabel("Tacit value of the pick among\ngenerated candidates (s.d.)")
ax.text(.40, .47, "equal loss", fontsize=5.5, color=MID, rotation=45, ha="center", va="bottom", rotation_mode="anchor")
ax.text(.04, .97, "below the line:\nlarger loss on\ngenerated text", transform=ax.transAxes, fontsize=5.5, color=MID, ha="left", va="top", linespacing=1.15)
for t, d, ha in (("reedsy_contest", (.13, -.06), "left"),):
    if t in B: note(ax, B[t]["name"].split(" (")[0], (B[t]["human"], B[t]["tau"]), d, ha=ha)
# ---- b
ax = axes[1]; lim = (-.2, .95)
ax.plot(lim, lim, color=INK, lw=.5, zorder=1)
for r in ROWS: pt(ax, r, r["r_human"], r["r_generated"])
rg = np.array([r["r_generated"] for r in ROWS]); rh = np.array([r["r_human"] for r in ROWS])
ax.axhline(np.median(rg), color=MID, lw=.5, ls=(0, (2, 2)), zorder=1); ax.text(lim[0] + .03, np.median(rg) + .015, f"median {np.median(rg):.2f}", fontsize=5.5, color=MID, ha="left", va="bottom")
ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal"); ax.set_xticks([0, .3, .6, .9]); ax.set_yticks([0, .3, .6, .9])
ax.set_xlabel("Agreement of the two models\non human text (r)"); ax.set_ylabel("Agreement on generated text (r)")
ax.text(.05, .97, f"below the line:\nlower on generated text\n({(rg < rh).sum()} of {len(ROWS)} tasks)", transform=ax.transAxes, fontsize=5.5, color=MID, ha="left", va="top", linespacing=1.15)
# ---- c
ax = axes[2]; tau = np.array([r["tau"] for r in ROWS]); k = np.polyfit(rh, tau, 1); xs = np.array([rh.min(), rh.max()])
ax.axhline(0, color=INK, lw=.5, zorder=1); ax.plot(xs, np.polyval(k, xs), color=MID, lw=.6, zorder=2)
for r in ROWS: pt(ax, r, r["r_human"], r["tau"])
rho, p = spearmanr(rh, tau)
ax.set_xlim(-.05, .95); ax.set_ylim(-1.0, .62); ax.set_xticks([0, .3, .6, .9]); ax.set_yticks([-1, -.5, 0, .5]); ax.set_box_aspect(1)
ax.set_xlabel("Agreement of the two models\non human text (r)"); ax.set_ylabel("Tacit value of the pick among\ngenerated candidates (s.d.)")
ax.text(.95, .95, f"Spearman ρ = {rho:.2f}".replace("-", "−"), transform=ax.transAxes, fontsize=5.5, color=MID, ha="right", va="top")
for lab, a in zip("abc", axes): NS.panel(a, lab, dx=-.3, dy=1.03)
fig.legend(handles=[Line2D([], [], ls="", marker=REG[g][3], ms=4.2 * (.85 if REG[g][3] == "D" else 1), mfc=REG[g][0], mec=REG[g][1], mew=REG[g][2], label=f"{REG[g][4]} ({n_of[g]})") for g in ORDER],
           loc="lower center", bbox_to_anchor=(.5, .01), ncol=4, handletextpad=.2, columnspacing=1.4, borderaxespad=0)
fig.subplots_adjust(left=.085, right=.99, top=.93, bottom=.27, wspace=.52)
NS.save(fig, HERE, "fig_goodhart_regime_map")
print("tasks", len(ROWS), "| rho(agreement on human text, generated-text value) %.2f p %.4f" % (rho, p), "| median agreement human %.2f generated %.2f" % (np.median(rh), np.median(rg)))
print([t for t in B if "joke" in t.lower() or "wigleaf" in t.lower() or "reedsy" in t.lower()])
