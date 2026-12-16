#!/usr/bin/env python3
"""fig_pick_symmetry_and_percentiles_b: is the generated-text result one axis that the criteria stop resolving? (author review, not in the paper)

Data: pool_plane_one_vector_check.json (rung2/pools_ext/one_vector_check.py, 19 November), nine tasks of the generator ladder,
generator sources in four groups (the script's G dictionary; the chat-prompt open-weight group there has 12 sources):
  a  curve   mean full-model score (z_d) by bin of criteria score (a), both in s.d. of the task's human texts; mean over the nine tasks,
             a bin shown when at least five tasks have enough texts in it (human: 5 texts per task and bin; generated: 20)
  b  slopes  per (task, source): mean over prompts of the slope of z_d on a among one prompt's drafts (at least four drafts, 20 prompts),
             against the slope across the task's human texts (b, the slope that defines the tacit value)
  c  pick    tacit value of the criteria pick (pick minus prompt mean) when the full-model score is calibrated on human texts with a
             straight line (the definition used elsewhere), an isotonic curve, or binned means (ten bins); mean over sources and tasks
No intervals are stored in this file.
"""
from _common import *

D = J("pool_plane_one_vector_check.json")
GROUPS = [("pretrained (doc)", "Pretrained, document prompt"), ("post-trained (doc)", "Post-trained, document prompt"),
          ("post-trained open (chat)", "Post-trained open-weight, chat prompt"), ("closed-weight (chat)", "Closed-weight, chat prompt")]
assert set(D["curve"]) == {"human texts"} | {g for g, _ in GROUPS} and set(D["slopes"]) == {g for g, _ in GROUPS}
BINS = D["bins"]; assert BINS == ["<-1.5", "-1.5..-1", "-1..-.5", "-.5..0", "0..+.5", "+.5..+1", "+1..+1.5", ">+1.5"]
xb = np.arange(len(BINS)); EDGES = [-1.5, -1, -.5, 0, .5, 1, 1.5]                      # tick k + .5 is the edge between bins k and k + 1
nsrc = {g: len({r[1] for r in D["slopes"][g]}) for g, _ in GROUPS}
assert all("caption" not in r[0] for g in D["slopes"] for r in D["slopes"][g])          # no retired task in the file

fig = plt.figure(figsize=(W2, 168 * MM))
w, gap, x0 = .19, .045, .085
hum = np.array([np.nan if v is None else v for v in D["curve"]["human texts"]], float)
for i, (g, lab) in enumerate(GROUPS):
    # a: curves
    ax = fig.add_axes([x0 + i * (w + gap), .66, w, .28])
    ax.axhline(0, color=LIGHT, lw=.5, zorder=1)
    v = np.array([np.nan if x is None else x for x in D["curve"][g]], float)
    ax.plot(xb, hum, color=HUM, lw=.9, ls=(0, (3, 1.6)), marker="o", ms=2.6, mfc="white", mec=HUM, mew=.7, zorder=2)
    ax.plot(xb, v, color=INK, lw=1.0, marker="o", ms=2.6, zorder=3)
    ax.set_xticks(np.array(range(len(EDGES))) + .5); ax.set_xticklabels([f"{e:g}".replace("-", "−") for e in EDGES], fontsize=5.5)
    ax.set_xlim(-.5, len(BINS) - .5); ax.set_ylim(-1.15, 1.75); ax.set_yticks([-1, -.5, 0, .5, 1, 1.5])
    ax.set_title(f"{lab}", fontsize=6, loc="left", pad=3)
    ax.set_xlabel("Criteria score (s.d.)")
    if i == 0:
        ax.set_ylabel("Mean full-model score (s.d.)"); panel(ax, "a", dx=-.42, dy=1.08)
        ok = ~np.isnan(hum); ax.text(xb[ok][-1] - .2, hum[ok][-1] + .02, "human\ntexts", fontsize=5.5, color=INK, ha="right", va="bottom", linespacing=1.1)
        ax.text(3.0, v[3] + .2, "generated", fontsize=5.5, color=INK, ha="right", va="bottom")
    else:
        ax.tick_params(labelleft=False)
    # b: slopes
    ax = fig.add_axes([x0 + i * (w + gap), .29, w, .24])
    R = D["slopes"][g]; xs = np.array([r[5] for r in R]); ys = np.array([r[2] for r in R])
    ax.plot([0, 1.3], [0, 1.3], color=LIGHT, lw=.6, ls=(0, (4, 2.5)), zorder=1); ax.axhline(0, color=INK, lw=.5, zorder=1)
    ax.scatter(xs, ys, s=5, color=MID, lw=0, alpha=.8, zorder=3)
    ax.set_xlim(0, 1.0); ax.set_ylim(-1.1, 1.3); ax.set_xticks([0, .5, 1]); ax.set_yticks([-1, -.5, 0, .5, 1])
    ax.set_xlabel("Slope across human texts")
    if i == 0:
        ax.set_ylabel("Slope within one prompt's drafts"); panel(ax, "b", dx=-.42, dy=1.06)
        ax.text(1.02, 1.0, "equal", fontsize=5.5, color=MID, ha="left", va="center", clip_on=False)
    else:
        ax.tick_params(labelleft=False)

# c: tacit value of the pick under three calibrations
ax = fig.add_axes([.31, .055, .3, .12])
CAL = [("linear", "Straight line", "o", True), ("isotonic", "Isotonic curve", "s", False), ("binned", "Binned means", "D", False)]
yy = np.arange(len(GROUPS))
ax.axvline(0, color=INK, lw=.5, zorder=1)
for j, (k, lab, mk, fill) in enumerate(CAL):
    v = np.array([D["pick"][g][k] for g, _ in GROUPS])
    ax.scatter(v, yy + (j - 1) * .22, s=11 if mk != "D" else 9, marker=mk, facecolor=A_COL if fill else "white", edgecolor=A_COL, lw=.7, zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([lab for _, lab in GROUPS], fontsize=5.5); ax.set_ylim(len(GROUPS) - .5, -.6)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
ax.set_xlim(-.5, .05); ax.set_xticks([-.5, -.4, -.3, -.2, -.1, 0]); ax.set_xlabel("Tacit value of the criteria model's pick (s.d.)")
for j, (k, lab, mk, fill) in enumerate(CAL):
    fig.add_artist(plt.Line2D([.665], [.15 - .022 * j], marker=mk, ms=3.3 if mk != "D" else 2.9, mfc=A_COL if fill else "white", mec=A_COL, mew=.7, ls="", transform=fig.transFigure))
    fig.text(.677, .15 - .022 * j, f"Full-model score calibrated on human texts\nwith a {lab.lower()}" if j == 0 else f"... with an {lab.lower()}" if k == "isotonic" else f"... with {lab.lower()} (ten bins)",
             fontsize=6, va="center", ha="left", linespacing=1.2)
panel(ax, "c", dx=-.75, dy=1.06)

for g, lab in GROUPS:
    R = D["slopes"][g]; print("%-40s sources %2d  within slope mean %+.2f  share of source-task slopes < 0 %.2f  pick linear %+.2f isotonic %+.2f binned %+.2f" % (
        lab, nsrc[g], np.mean([r[2] for r in R]), np.mean([r[2] < 0 for r in R]), D["pick"][g]["linear"], D["pick"][g]["isotonic"], D["pick"][g]["binned"]))
print("human slope across texts: mean %.2f, range %.2f-%.2f" % (np.mean(sorted({r[5] for r in D["slopes"][GROUPS[0][0]]})), min(r[5] for r in D["slopes"][GROUPS[0][0]]), max(r[5] for r in D["slopes"][GROUPS[0][0]])))
save(fig, "fig_pick_symmetry_and_percentiles_b", "Full-model score against criteria score: human texts and generated drafts",
     f"""a, Mean full-model score by bin of criteria score, both in s.d. of each task's human texts, for human texts (grey, dashed) and for the drafts
     of each group of generators (black); mean over the nine tasks of the generator ladder, bins shown when at least five tasks have enough texts.
     b, Slope of the full-model score on the criteria score among one prompt's drafts (mean over prompts), one point per generator source and task,
     against the slope across the task's human texts that defines the tacit value (dashed: equal). c, Tacit value of the criteria model's pick
     when the full-model score is calibrated on human texts with a straight line, an isotonic curve or binned means. Groups have
     {', '.join(str(nsrc[g]) for g, _ in GROUPS)} sources; the file stores no intervals.""",
     [os.path.join(RES, "pool_plane_one_vector_check.json")])
