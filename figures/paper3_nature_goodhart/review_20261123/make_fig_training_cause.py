#!/usr/bin/env python3
"""For author review (not in the paper): what tuning a writer on the full model's or the criteria model's rankings does to its drafts.

Copies of Tulu 3 8B (supervised checkpoint) tuned (LoRA, DPO loss) on the SAME within-prompt pairs of their own drafts, labelled by the
full model, by the criteria model or by a coin; three seeds each. Evaluation drafts: six per prompt on 50 held-out prompts.
  a-c  change against the untuned checkpoint's drafts of the same prompts, in the criteria score a, the full-model score z_d and tacit
       value tau (s.d. of the task's human reference items); mean over the three seeds; 95% interval over the 50 prompts; raw and after
       subtracting (within-prompt slope of the score on log length among untuned drafts) x (change in log length).
       Source: train_cause_review_length_and_slope.json, levels[label][score]["raw" | "adjusted_untuned_slope"].
  d    length ratio: geometric mean over prompts of the copy's mean draft length over the untuned one; [mean of seeds, seed 1, 2, 3]
       (train_cause_length_ratio.json; no interval stored).
Not shown: the full-minus-criteria contrast on z_d and tau (train_cause_length_adjusted.json, train_cause_readout.json
full_minus_crit_by_seed). The Review of the overnight report calls it circular (the full copy was tuned on z_d; tau = z_d - b a).
train_cause_length_adjusted.json is read only to check that its length slopes are the ones used here.
"""
import os
from matplotlib.lines import Line2D
from _common import *

NAME = "fig_training_cause"
F_REV, F_RATIO, F_ADJ = "train_cause_review_length_and_slope.json", "train_cause_length_ratio.json", "train_cause_length_adjusted.json"
REV, RATIO, ADJ = J(F_REV), J(F_RATIO), J(F_ADJ)
# task key in the review file -> (key in the length-ratio file, readable name as in make_fig_goodhart_models.py, field); field order of FIELDS
TASKS = [("mathse_bounty", "mathse_bounty", "Math.SE bounty", "Math"), ("so_accepted", "so", "Stack Overflow accepted", "Coding"), ("bbc_mostread", "bbc", "BBC most-read", "Journalism")]
assert [f for *_, f in TASKS] == [k for k, _ in FIELDS if k in {f for *_, f in TASKS}]
LABS = [("full", "full-model rankings", T_COL), ("crit", "criteria-model rankings", A_COL), ("random", "coin flips", MID)]
SCORES = [("a", "Criteria score", "crit"), ("zd", "Full-model score", "full"), ("tau", "Tacit value", None)]     # (key, axis name, label whose own target it is)

# the length slopes of the circular-contrast file must be the ones of the review file (same adjustment)
for t, *_ in TASKS:
    assert ADJ[t]["length_slope_untuned_within_prompt"] == REV[t]["length_slope_untuned"], t

# row positions: tasks top to bottom, three tuning targets within a task
GAP = 1.0; Y, y = {}, 0.0
for t, *_ in TASKS:
    for lab, *_ in LABS:
        Y[(t, lab)] = -y; y += 1
    y += GAP
D = .17                                                         # raw above, adjusted below the row centre

fig = plt.figure(figsize=(W2, 100 * MM))
gs = fig.add_gridspec(1, 4, left=.175, right=.985, top=.885, bottom=.18, wspace=.2, width_ratios=[1, 1, 1, .78])
axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
ylim = (min(Y.values()) - .7, 1.0)

for j, (ax, (sk, sname, own)) in enumerate(zip(axes[:3], SCORES)):
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for t, *_ in TASKS:
        for lab, _, col in LABS:
            y0 = Y[(t, lab)]; e = REV[t]["levels"][lab][sk]
            if lab == own: ax.axhspan(y0 - .45, y0 + .45, color="#efefef", lw=0, zorder=0)
            forest(ax, [y0 + D], [e["raw"][0]], [e["raw"][1]], [e["raw"][2]], color=col, fill=False, ms=11)
            forest(ax, [y0 - D], [e["adjusted_untuned_slope"][0]], [e["adjusted_untuned_slope"][1]], [e["adjusted_untuned_slope"][2]], color=col, fill=True, ms=11)
    ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-.45, .8); ax.set_xticks([-.4, -.2, 0, .2, .4, .6, .8]); ax.set_xticklabels(["−0.4", "", "0", "", "0.4", "", "0.8"])
    ax.set_xlabel(f"Change in {sname.lower()}\nagainst the untuned writer (s.d.)")
    ax.set_title(sname, fontsize=7, loc="left", pad=4, x=.02)
    panel(ax, "abc"[j], dx=-.1, dy=1.02)

# d: draft length relative to the untuned writer
ax = axes[3]; ax.axvline(1, color=INK, lw=.5, zorder=1)
for t, tr, *_ in TASKS:
    for lab, _, col in LABS:
        y0 = Y[(t, lab)]; v = RATIO[tr][lab]
        ax.scatter(v[1:], [y0] * 3, s=5, facecolor="white", edgecolor=col, lw=.5, zorder=3)
        ax.plot([v[0]] * 2, [y0 - .3, y0 + .3], color=col, lw=1.3, zorder=4)
ax.set_xscale("log"); ax.set_xlim(.68, 1.6); ax.set_xticks([.75, 1, 1.25, 1.5]); ax.set_xticklabels(["0.75", "1", "1.25", "1.5"]); ax.minorticks_off()
ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("Draft length relative to\nthe untuned writer (ratio)"); ax.set_title("Draft length", fontsize=7, loc="left", pad=4, x=.02); panel(ax, "d", dx=-.13, dy=1.02)

# row labels in the left margin (ink), a short swatch in the tuning target's colour, the task name above each block
import matplotlib.transforms as mtrans
TR = mtrans.blended_transform_factory(fig.transFigure, axes[0].transData)
fig.text(.012, max(Y.values()) + 1.45, "Copy of the writer tuned on", transform=TR, ha="left", va="center", fontsize=6, color=MID)
for t, _, tname, _ in TASKS:
    top = Y[(t, LABS[0][0])]
    fig.text(.012, top + .72, tname, transform=TR, ha="left", va="center", fontsize=6.5)
    for lab, lname, col in LABS:
        fig.add_artist(Line2D([.02, .034], [Y[(t, lab)]] * 2, transform=TR, color=col, lw=1.8, solid_capstyle="butt"))
        fig.text(.04, Y[(t, lab)], lname, transform=TR, ha="left", va="center", fontsize=6)

note(axes[0], "Shaded row: the score that copy was tuned on\n(its own target; a rise there is expected).", x=0, y=-.165)
note(axes[2], "Tacit value = full-model score − b × criteria\nscore, so no row here is a clean cross effect.", x=0, y=-.165)
note(axes[3], "Bar: mean of three seeds;\ndots: seeds. No interval stored.", x=0, y=-.165)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK, mew=.8, label="As measured"),
                    Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec=INK, mew=.8, label="After removing what the change in draft length predicts"),
                    Line2D([], [], color=INK, lw=.7, label="95% interval over the 50 prompts")],
           loc="upper left", bbox_to_anchor=(.175, .995), ncol=3, handletextpad=.4, columnspacing=1.6, borderaxespad=0, fontsize=6)

RES_P = lambda f: os.path.join(RES, f)
caption = """a-c, Change in the criteria score (a), the full-model score (b) and tacit value (c) of drafts written for 50 held-out prompts by
copies of Tulu 3 8B (supervised checkpoint) tuned on pairs of their own drafts ranked by the full model, by the criteria model or by a coin,
against the untuned checkpoint's drafts of the same prompts (s.d. of the task's human reference items; mean over three seeds per tuning target;
whiskers are 95% bootstrap intervals over the 50 prompts); open markers as measured, filled markers after subtracting what the change in draft
length predicts (within-prompt slope of each score on log length among the untuned drafts; a linear adjustment).
Shaded rows are own effects, expected by construction; the cross effects are the full-model score of the copies tuned on criteria-model
rankings and the criteria score of the copies tuned on full-model rankings.
The full-minus-criteria contrast on the full-model score and on tacit value is circular (one copy was tuned on the full-model score, and tacit
value is that score minus b times the criteria score, b being the slope of the full-model score on the criteria score among human items) and is not shown.
d, Draft length of each copy relative to the untuned drafts (geometric mean over prompts; three seeds, no interval stored).
On Stack Overflow some drafts of the full-tuned copies lie where the normal score against the human items saturates, which compresses that gain."""
save(fig, NAME, "Tuning a writer on full-model, criteria-model or coin rankings: change in each score", caption, [RES_P(F_REV), RES_P(F_RATIO), RES_P(F_ADJ)])

for t, _, tname, _ in TASKS:
    for lab, lname, _ in LABS:
        r = REV[t]["levels"][lab]
        print(f"{tname:24s} {lab:6s} a raw {r['a']['raw'][0]:+.3f} adj {r['a']['adjusted_untuned_slope'][0]:+.3f} | zd raw {r['zd']['raw'][0]:+.3f} adj {r['zd']['adjusted_untuned_slope'][0]:+.3f} | tau raw {r['tau']['raw'][0]:+.3f} adj {r['tau']['adjusted_untuned_slope'][0]:+.3f} | len {RATIO[dict((a, b) for a, b, *_ in TASKS)[t]][lab][0]}")
