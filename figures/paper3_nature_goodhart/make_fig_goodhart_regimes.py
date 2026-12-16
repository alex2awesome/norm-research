#!/usr/bin/env python3
"""For author review (not in the paper): the generated-text test over every task with pools, separated into regimes.

Three figures from methods/taste_decomposition/results/goodhart_v2/pool_plane_regimes.json (rung2/pools_ext/regimes_ext.py),
drawn to Nature's figure guide (nature_style.py):

  fig_goodhart_regimes    every task, grouped by regime. a, tacit value of the articulated model's pick among 12 generated
                          candidates of one prompt (filled) and among 12 human-written items (open). b, their difference.
                          Lines are 95% bootstrap intervals.
  fig_goodhart_patterns   a, agreement of the two models (r) on human-written items against generated candidates of one
                          prompt. b, the tacit value against agreement on human-written items. c, the dense model's
                          percentile of the articulated pick, human-written items against generated candidates.
  fig_goodhart_groups     the tacit value by field, by kind of decision and by kind of prompt; one marker per task, bar = mean.

Regime rule (two intervals per task): specific = the excess over human text lies below zero; shared = the human-text
value itself lies below zero and the excess does not; inseparable = neither; none = the tacit value is not below zero.
Regimes are drawn in one hue from dark to light in that order, with a second cue in the marker shape.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
import nature_style as NS
from nature_style import MM, W2, INK, MID, LIGHT, RULE, A_COL, T_COL, T_MID, T_TINT, HUM
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
D = json.load(open(os.path.join(RES, "pool_plane_regimes.json"))); ROWS = D["rows"]
ORDER = ["specific", "inseparable", "shared", "none"]                          # dark to light
#          regime        face     edge   edge width  marker  label
REG = {"specific":    (T_COL,  "white", .4, "o", "Loss specific to generated text"),
       "inseparable": (T_MID,  "white", .4, "o", "Loss present, not separable from human text"),
       "shared":      (T_TINT, T_COL,   .6, "s", "Loss also present among human text"),
       "none":        ("white", INK,    .7, "D", "No loss")}
N = len(ROWS); n_of = {g: sum(r["regime"] == g for r in ROWS) for g in ORDER}
B = {r["task"]: r for r in ROWS}


def pt(ax, r, x, y, s=15, z=4):
    fc, ec, ew, mk, _ = REG[r["regime"]]
    ax.scatter([x], [y], s=s * (.8 if mk == "D" else 1), marker=mk, facecolor=fc, edgecolor=ec, lw=ew, zorder=z + (1 if r["regime"] == "specific" else 0), clip_on=False)


def glyph(g, ms=4.2):
    fc, ec, ew, mk, lab = REG[g]
    return Line2D([], [], ls="", marker=mk, ms=ms * (.85 if mk == "D" else 1), mfc=fc, mec=ec, mew=ew, label=f"{lab} ({n_of[g]})")


def regime_key(fig, y):
    fig.legend(handles=[glyph(g) for g in ORDER], loc="lower center", bbox_to_anchor=(.5, y), ncol=4, handletextpad=.2, columnspacing=1.4, borderaxespad=0)


def note(ax, text, xy, dxy, ha="left", va="center"):
    ax.annotate(text, xy=xy, xytext=(xy[0] + dxy[0], xy[1] + dxy[1]), fontsize=5.5, color=MID, ha=ha, va=va,
                arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.4, shrinkA=1, shrinkB=2.6), zorder=6)


# =================================================================================================== forest, by regime
FOREST = ["specific", "shared", "inseparable", "none"]                         # reading order: clearest case first
ypos, heads, y = {}, [], 0.0
for g in FOREST:
    heads.append((g, y)); y += 1.05
    for r in sorted((r for r in ROWS if r["regime"] == g), key=lambda r: r["tau"]):
        ypos[r["task"]] = y; y += 1.0
    y += .8
ymax = y - .8
fig = plt.figure(figsize=(W2, 161 * MM))
ax1 = fig.add_axes([.375, .062, .34, .905]); ax2 = fig.add_axes([.752, .062, .236, .905], sharey=ax1)
XT = ax1.get_yaxis_transform()
for ax in (ax1, ax2):
    ax.plot([0, 0], [ymax - .35, -.62], color=INK, lw=.5, zorder=1); ax.set_ylim(ymax - .35, -2.5); ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelleft=False)
for r in ROWS:
    yy = ypos[r["task"]]
    ax1.plot([r["human_lo"], r["human_hi"]], [yy + .19] * 2, color=HUM, lw=.6, zorder=2)
    ax1.scatter([r["human"]], [yy + .19], s=9, facecolor="white", edgecolor=HUM, lw=.6, zorder=3)
    ax1.plot([r["tau_lo"], r["tau_hi"]], [yy - .15] * 2, color=A_COL, lw=1.1, zorder=4)
    ax1.scatter([r["tau"]], [yy - .15], s=14, color=A_COL, edgecolor="white", lw=.4, zorder=5)
    sig = r["excess_hi"] < 0 or r["excess_lo"] > 0
    ax2.plot([r["excess_lo"], r["excess_hi"]], [yy] * 2, color=INK, lw=.9, zorder=3)
    ax2.scatter([r["excess"]], [yy], s=14, facecolor=INK if sig else "white", edgecolor="white" if sig else INK, lw=.4 if sig else .7, zorder=4)
    ax1.text(-.03, yy, r["name"], transform=XT, ha="right", va="center", fontsize=6.2)
    ax1.text(-1.085, yy, r["field"], transform=XT, ha="left", va="center", fontsize=5.6, color=MID)
for g, yy in heads:
    fc, ec, ew, mk, lab = REG[g]
    ax1.plot([-1.085, 1.0], [yy - .62] * 2, transform=XT, color=RULE, lw=.5, clip_on=False, zorder=0)
    ax2.plot([0, 1.0], [yy - .62] * 2, transform=ax2.get_yaxis_transform(), color=RULE, lw=.5, clip_on=False, zorder=0)
    ax1.scatter([-1.073], [yy], transform=XT, s=13 * (.8 if mk == "D" else 1), marker=mk, facecolor=fc, edgecolor=ec, lw=ew, clip_on=False, zorder=5)
    ax1.text(-1.045, yy, lab, transform=XT, ha="left", va="center", fontsize=7, fontweight="bold")
    ax1.text(-.03, yy, f"{n_of[g]} task{'s' if n_of[g] != 1 else ''}", transform=XT, ha="right", va="center", fontsize=6, color=MID)
ax1.set_xlim(-1.05, .62); ax2.set_xlim(-1.05, .62); ax1.set_xticks([-1, -.5, 0, .5]); ax2.set_xticks([-1, -.5, 0, .5])
ax1.set_xlabel("Tacit value of the articulated model's pick (s.d.)"); ax2.set_xlabel("Excess over human-written text (s.d.)")
k1 = [Line2D([], [], color=A_COL, lw=1.1, marker="o", ms=3.8, mec="white", mew=.4, label="12 generated candidates"),
      Line2D([], [], color=HUM, lw=.6, marker="o", ms=3.2, mfc="white", mec=HUM, mew=.6, label="12 human-written items")]
k2 = [Line2D([], [], color=INK, lw=.9, marker="o", ms=3.8, mec="white", mew=.4, label="interval excludes zero"),
      Line2D([], [], color=INK, lw=.9, marker="o", ms=3.4, mfc="white", mec=INK, mew=.7, label="includes zero")]
ax1.legend(handles=k1, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=1, handlelength=1.5, labelspacing=.25, borderaxespad=0, handletextpad=.4)
ax2.legend(handles=k2, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=1, handlelength=1.5, labelspacing=.25, borderaxespad=0, handletextpad=.4)
ax1.text(-1.085, 1.004, "a", transform=ax1.transAxes, fontsize=8, fontweight="bold", va="bottom"); ax2.text(-.07, 1.004, "b", transform=ax2.transAxes, fontsize=8, fontweight="bold", va="bottom")
NS.save(fig, HERE, "fig_goodhart_regimes")

# ================================================================================================ patterns, three panels
fig, axes = plt.subplots(1, 3, figsize=(W2, 67 * MM))
ax = axes[0]
ax.plot([-.2, .92], [-.2, .92], color=LIGHT, lw=.5, ls=(0, (4, 3)), zorder=1); ax.axhline(0, color=INK, lw=.5, zorder=1)
for r in ROWS: pt(ax, r, r["r_human"], r["r_generated"])
ax.set_xlim(0, .92); ax.set_ylim(-.2, .92); ax.set_box_aspect(1); ax.set_xticks([0, .2, .4, .6, .8]); ax.set_yticks([-.2, 0, .2, .4, .6, .8])
ax.set_xlabel("Agreement of the two models,\nhuman-written items (r)"); ax.set_ylabel("Agreement, generated candidates\nof one prompt (r)")
ax.text(.70, .755, "equal", fontsize=5.5, color=MID, rotation=40, ha="center", va="center")
note(ax, "Story upvotes", (B["CW402"]["r_human"], B["CW402"]["r_generated"]), (-.06, -.02), "right")
note(ax, "Wigleaf", (B["cw_wigleaf_curation"]["r_human"], B["cw_wigleaf_curation"]["r_generated"]), (.05, .09))
note(ax, "Reedsy", (B["reedsy_contest"]["r_human"], B["reedsy_contest"]["r_generated"]), (-.07, -.05), "right")
ax = axes[1]; ax.axhline(0, color=INK, lw=.5, zorder=1)
for r in ROWS: pt(ax, r, r["r_human"], r["tau"])
rho, p = spearmanr([r["r_human"] for r in ROWS], [r["tau"] for r in ROWS])
ax.text(.97, .955, f"Spearman ρ = {rho:.2f}".replace("-", "−") + f", n = {N} tasks", transform=ax.transAxes, fontsize=6, ha="right", va="top")
ax.set_xlim(0, .92); ax.set_ylim(-1.0, .6); ax.set_xticks([0, .2, .4, .6, .8]); ax.set_yticks([-1, -.5, 0, .5]); ax.set_box_aspect(1)
ax.set_xlabel("Agreement of the two models,\nhuman-written items (r)"); ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")
note(ax, "Reedsy", (B["reedsy_contest"]["r_human"], B["reedsy_contest"]["tau"]), (-.07, -.07), "right")
note(ax, "Wigleaf", (B["cw_wigleaf_curation"]["r_human"], B["cw_wigleaf_curation"]["tau"]), (.07, -.09))
note(ax, "#HashtagWars", (B["hashtagwars_verdict"]["r_human"], B["hashtagwars_verdict"]["tau"]), (-.02, -.15), "center")
ax = axes[2]
ax.plot([.4, .92], [.4, .92], color=LIGHT, lw=.5, ls=(0, (4, 3)), zorder=1); ax.axhline(.5, color=INK, lw=.5, zorder=1)
for r in ROWS: pt(ax, r, r["pct_human"], r["pct_generated"])
ax.set_xlim(.5, .92); ax.set_ylim(.4, .92); ax.set_box_aspect(1); ax.set_xticks([.5, .6, .7, .8, .9]); ax.set_yticks([.4, .5, .6, .7, .8, .9])
ax.set_xlabel("Dense model's percentile of the\narticulated pick, human-written items"); ax.set_ylabel("Same percentile,\ngenerated candidates")
ax.text(.915, .507, "chance", fontsize=5.5, color=MID, ha="right", va="bottom"); ax.text(.83, .855, "equal", fontsize=5.5, color=MID, rotation=39, ha="center", va="center")
note(ax, "Wigleaf", (B["cw_wigleaf_curation"]["pct_human"], B["cw_wigleaf_curation"]["pct_generated"]), (-.01, .075), "center")
for lab, ax in zip("abc", axes): NS.panel(ax, lab, dx=-.3, dy=1.03)
fig.subplots_adjust(left=.085, right=.99, top=.94, bottom=.3, wspace=.5)
regime_key(fig, .012)
NS.save(fig, HERE, "fig_goodhart_patterns")

# =============================================================================================== by field and by kind of decision
# 2026-11-17: fields in the order and with the names of Figure 1 of the paper; no regime shading, no counts, no prompt panel
GROUPS = (("field", ["Math", "Coding", "Journalism", "Law & policy", "Humor", "Academia", "Fiction"],
           {"Coding": "Code", "Law & policy": "Law", "Academia": "Peer Review", "Fiction": "Creative\nWriting"}),
          ("label", ["verdict", "curated", "community"], {"verdict": "Gatekeeper\nverdict", "curated": "Expert\ncuration", "community": "Community\nvote"}))
fig, axes = plt.subplots(1, 2, figsize=(W2, 58 * MM), sharey=True, gridspec_kw=dict(width_ratios=[7, 3.2]))
out = {}
for ax, lab, (key, cats, names) in zip(axes, "ab", GROUPS):
    ax.axhline(0, color=INK, lw=.5, zorder=1)
    for i, c in enumerate(cats):
        s = sorted((r for r in ROWS if r[key] == c), key=lambda r: r["tau"]); m = float(np.mean([r["tau"] for r in s]))
        off = (np.arange(len(s)) % 5 - 2) * .1 if len(s) > 4 else (np.arange(len(s)) - (len(s) - 1) / 2) * .14
        ax.scatter(i + off, [r["tau"] for r in s], s=15, color=A_COL, edgecolor="white", lw=.4, zorder=4, clip_on=False)
        ax.plot([i - .34, i + .34], [m, m], color=INK, lw=1.0, zorder=3)
        out[f"{key}|{c}"] = [len(s), round(m, 2)]
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([names.get(c, c) for c in cats]); ax.set_xlim(-.6, len(cats) - .4)
    ax.tick_params(axis="x", length=0, pad=4); ax.spines["bottom"].set_visible(False)
    if lab != "a": ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    NS.panel(ax, lab, dx=-.115 if lab == "a" else -.04, dy=1.02)
axes[0].set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)"); axes[0].set_ylim(-1.0, .6); axes[0].set_yticks([-1, -.5, 0, .5])
fig.subplots_adjust(left=.08, right=.99, top=.92, bottom=.17, wspace=.05)
NS.save(fig, HERE, "fig_goodhart_groups")
print(json.dumps(dict(n_tasks=N, regimes=n_of, spearman_tau_r_human=[round(float(rho), 3), float(p)], group_means=out), indent=1))
