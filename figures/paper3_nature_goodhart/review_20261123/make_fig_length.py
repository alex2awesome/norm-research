#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): how much of the tacit value of the criteria model's pick goes with text length.

Data (read only): pool_plane_ext_length.json (length_check_ext.py; open-model candidates, Qwen 2.5 14B and Phi-4, every instruction
condition; 32 tasks). Per task:
  tau_raw            tacit value of the criteria model's pick minus its prompt's mean           [mean, 2.5%, 97.5%], bootstrap over prompts
  tau_len_removed    the same after log length is regressed out of tau among generated candidates
  tau_both_removed   ... and the pick is made on the criteria score with log length regressed out as well
  r_len_a, r_len_dense            correlation of log length (characters) with the criteria / full-model score among generated candidates
  r_len_a_real, r_len_dense_real  the same among the held-out human rows
  pick_len_pct       within-prompt length percentile of the criteria model's pick (share of the pool at or below its length)
  len_median_real, len_median_generated   median length in characters
Task names and fields from pool_plane_regimes.json (the names of the 35-task figures).
"""
import os
from _common import *
from matplotlib.lines import Line2D

F, FR = "pool_plane_ext_length.json", "pool_plane_regimes.json"
L = J(F); RG = {r["task"]: r for r in J(FR)["rows"]}
assert all(t in RG for t in L)
missing = [RG[t]["name"] for t in RG if t not in L]
# rows: fields in the order of FIELDS, tasks within a field from the most negative raw value up
rows, y, heads = [], 0., []
for key, fname in FIELDS:
    ts = sorted([t for t in L if RG[t]["field"] == key], key=lambda t: L[t]["tau_raw"][0])
    if not ts: continue
    heads.append((fname, y)); y -= 1.0
    for t in ts: rows.append((t, y)); y -= 1
    y -= .35
YMIN = y + .35
fig = plt.figure(figsize=(W2, 172 * MM))
gs = fig.add_gridspec(1, 4, left=.235, right=.985, top=.95, bottom=.13, wspace=.12, width_ratios=[1.55, 1.15, .7, .95])
axs = [fig.add_subplot(gs[0, j]) for j in range(4)]
for ax in axs:
    ax.set_ylim(YMIN - .4, .7); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    for _, yh in heads[1:]: ax.axhline(yh + .67, color=RULE, lw=.4, zorder=0)
# a: tacit value, raw and with length removed
ax = axs[0]; ax.axvline(0, color=INK, lw=.5, zorder=1)
V = (("tau_raw", .25, "o", False, "As reported"), ("tau_len_removed", 0., "D", True, "Length removed from tacit value"),
     ("tau_both_removed", -.25, "o", True, "Length removed from tacit value and from the criteria score that picks"))
for t, yy in rows:
    for k, dy, mk, fill, _ in V:
        e = L[t][k]; ax.hlines(yy + dy, e[1], e[2], color=T_COL, lw=.55, zorder=2)
        ax.scatter([e[0]], [yy + dy], s=10 if mk == "o" else 6, marker=mk, facecolor=T_COL if fill else "white", edgecolor="white" if fill else T_COL, lw=.3 if fill else .7, zorder=3)
ax.set_xlim(-1.0, .6); ax.set_xticks([-1, -.5, 0, .5]); ax.set_xticklabels(["−1", "−0.5", "0", "0.5"])
ax.set_xlabel("Tacit value of the criteria model's pick\nrelative to its prompt's mean (s.d.)", fontsize=6.2)
for t, yy in rows: ax.text(-.03, yy, RG[t]["name"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.6)
for fname, yh in heads: ax.text(-.03, yh, fname, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.2, fontweight="bold")
ax.legend(handles=[Line2D([], [], color=T_COL, lw=.55, marker=mk, ms=3.2 if mk == "o" else 2.4, mfc=T_COL if fill else "white", mec="white" if fill else T_COL, mew=.3 if fill else .7, label=lab)
                   for _, _, mk, fill, lab in V], loc="upper left", bbox_to_anchor=(-.62, -.085), fontsize=5.5, handletextpad=.3, borderaxespad=0, labelspacing=.35, frameon=False)
panel(ax, "a", dx=-.95, dy=1.0)
# b: correlation of log length with each score
ax = axs[1]; ax.axvline(0, color=INK, lw=.5, zorder=1)
for t, yy in rows:
    for kg, kh, dy, col in (("r_len_a", "r_len_a_real", .17, A_COL), ("r_len_dense", "r_len_dense_real", -.17, T_MID)):
        ax.plot([L[t][kh], L[t][kg]], [yy + dy] * 2, color=LIGHT, lw=.6, zorder=2)
        ax.scatter([L[t][kh]], [yy + dy], s=8, facecolor="white", edgecolor=col, lw=.7, zorder=3); ax.scatter([L[t][kg]], [yy + dy], s=8, facecolor=col, edgecolor="white", lw=.3, zorder=4)
ax.set_xlim(-.8, .85); ax.set_xticks([-.5, 0, .5]); ax.set_xticklabels(["−0.5", "0", "0.5"])
ax.set_xlabel("Correlation of log length\nwith the score (r)", fontsize=6.2)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, mfc=A_COL, mec=A_COL, label="Criteria score (upper)"), Line2D([], [], ls="", marker="o", ms=3, mfc=T_MID, mec=T_MID, label="Full-model score (lower)"),
                   Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=MID, mew=.7, label="Human items"), Line2D([], [], ls="", marker="o", ms=3, mfc=MID, mec=MID, label="Generated candidates")],
          loc="upper left", bbox_to_anchor=(0, -.085), fontsize=5.5, handletextpad=.2, borderaxespad=0, labelspacing=.35, frameon=False)
panel(ax, "b", dx=-.05, dy=1.0)
# c: length percentile of the pick
ax = axs[2]; ax.axvline(.5, color=INK, lw=.5, zorder=1)
for t, yy in rows: ax.scatter([L[t]["pick_len_pct"]], [yy], s=10, facecolor=A_COL, edgecolor="white", lw=.3, zorder=3)
ax.set_xlim(.2, .9); ax.set_xticks([.25, .5, .75]); ax.set_xticklabels(["0.25", "0.5", "0.75"])
ax.set_xlabel("Length percentile of\nthe criteria pick", fontsize=6.2)
note(ax, "Share of its pool at or\nbelow the pick's length;\na random pick averages\nslightly above 0.5", x=0, y=-.085)
panel(ax, "c", dx=-.08, dy=1.0)
# d: median length
ax = axs[3]
for t, yy in rows:
    h, g = L[t]["len_median_real"], L[t]["len_median_generated"]
    ax.plot([h, g], [yy, yy], color=LIGHT, lw=.6, zorder=2)
    ax.scatter([h], [yy], s=9, facecolor="white", edgecolor=HUM, lw=.7, zorder=3); ax.scatter([g], [yy], s=9, facecolor=INK, edgecolor="white", lw=.3, zorder=4)
ax.set_xscale("log"); ax.set_xlim(35, 60000); ax.set_xticks([1e2, 1e3, 1e4]); ax.set_xticklabels(["100", "1,000", "10,000"]); ax.minorticks_off()
ax.set_xlabel("Median length\n(characters)", fontsize=6.2)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=HUM, mew=.7, label="Human items"), Line2D([], [], ls="", marker="o", ms=3, mfc=INK, mec=INK, label="Generated candidates")],
          loc="upper left", bbox_to_anchor=(0, -.085), fontsize=5.5, handletextpad=.2, borderaxespad=0, labelspacing=.35, frameon=False)
panel(ax, "d", dx=-.05, dy=1.0)

npl = [L[t]["n_pools"] for t in L]; nneg = {k: sum(L[t][k][0] < 0 for t in L) for k, *_ in V}; nbelow = {k: sum(L[t][k][2] < 0 for t in L) for k, *_ in V}
caption = (f"a, Tacit value of the criteria model's pick among the generated candidates of one prompt (open-model generators, every instruction condition), as reported, after "
           f"removing log length from tacit value, and after also removing it from the criteria score that makes the pick, in s.d. of held-out human items; whiskers are 95% "
           f"bootstrap intervals that resample prompts, or contests and weeks where pools share one ({min(npl)} to {max(npl)} pools per task). Negative in {nneg['tau_raw']}, {nneg['tau_len_removed']} and {nneg['tau_both_removed']} "
           f"of {len(L)} tasks, interval below zero in {nbelow['tau_raw']}, {nbelow['tau_len_removed']} and {nbelow['tau_both_removed']}. "
           f"b, Correlation of log length with each model's score among human items and among generated candidates; c, the within-prompt length percentile of the criteria "
           f"model's pick; d, median length. The file covers {len(L)} of the 35 tasks (not the paper's first three: {', '.join(m.split(' (')[0] for m in missing[:-1])} and {missing[-1].split(' (')[0]}); "
           f"the positive Wigleaf Top 50 value comes from the temperature 1.3 condition, which both models favour.")
save(fig, "fig_length", "Text length and the tacit value of the pick", caption, [os.path.join(RES, F), os.path.join(RES, FR)])
