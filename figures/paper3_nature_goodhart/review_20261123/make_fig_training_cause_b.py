#!/usr/bin/env python3
"""For author review (not in the paper): the tuned copies' drafts within one prompt (companion to fig_training_cause).

  a  within-prompt slope of the full-model score on the criteria score among a writer's six drafts, over the human slope b; seeds pooled
     within a tuning target; 95% interval from a bootstrap over the 50 prompts.
     Source: train_cause_review_length_and_slope.json, slope_ratio[untuned | full | crit | random] {point, ci}.
  b  the same, minus the coin copies (same training, no signal): slope_ratio[full_minus_coin | crit_minus_coin | untuned_minus_coin].
  c  tacit value of the criteria model's pick minus the pool mean (pool = one copy's six drafts of one prompt), copy minus untuned writer,
     one marker per seed with its 95% interval over prompts. Source: train_cause_readout.json, copies[<copy>]["pick"] = [mean, lo, hi, n].
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_training_cause_b"
F_REV, F_RD = "train_cause_review_length_and_slope.json", "train_cause_readout.json"
REV, RD = J(F_REV), J(F_RD)
TASKS = [("mathse_bounty", "Math.SE bounty"), ("so_accepted", "Stack Overflow accepted"), ("bbc_mostread", "BBC most-read")]     # field order: Math, Code, Journalism
LABS = [("full", "full-model rankings", T_COL), ("crit", "criteria-model rankings", A_COL), ("random", "coin flips", MID), ("untuned", "not tuned", INK)]
COPY = "tulu8b_sft__tr_{}_s{}"

Y, y = {}, 0.0
for t, _ in TASKS:
    for lab, *_ in LABS:
        Y[(t, lab)] = -y; y += 1
    y += .9
ylim = (min(Y.values()) - .7, 1.0)

fig = plt.figure(figsize=(W2, 104 * MM))
gs = fig.add_gridspec(1, 3, left=.2, right=.985, top=.93, bottom=.2, wspace=.22, width_ratios=[1.1, 1, 1])
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax in axes:
    ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)

# a: slope ratio
ax = axes[0]; ax.axvline(0, color=INK, lw=.5, zorder=1); ax.axvline(1, color=LIGHT, lw=.5, ls=(0, (2, 2)), zorder=1)
for t, _ in TASKS:
    for lab, _, col in LABS:
        e = REV[t]["slope_ratio"][lab]; forest(ax, [Y[(t, lab)]], [e["point"]], [e["ci"][0]], [e["ci"][1]], color=col, fill=lab != "untuned", ms=11)
ax.set_xlim(-.15, 1.1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "", "0.5", "", "1"])
ax.set_xlabel("Within-prompt slope of the full-model score\non the criteria score, over the human slope")
ax.text(1, ylim[1] - .05, "human\nslope", ha="center", va="top", fontsize=5.5, color=MID)
ax.set_title("Link between the two scores", fontsize=7, loc="left", pad=4, x=.02); panel(ax, "a", dx=-.09, dy=1.02)

# b: against the coin copies
ax = axes[1]; ax.axvline(0, color=INK, lw=.5, zorder=1)
for t, _ in TASKS:
    for lab, _, col in LABS:
        if lab == "random":
            ax.text(0.03, Y[(t, lab)], "reference", transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData), fontsize=5.5, color=MID, va="center"); continue
        v = REV[t]["slope_ratio"][f"{lab}_minus_coin"]; forest(ax, [Y[(t, lab)]], [v[0]], [v[1]], [v[2]], color=col, fill=lab != "untuned", ms=11)
ax.set_xlim(-.5, .35); ax.set_xticks([-.4, -.2, 0, .2]); ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2"])
ax.set_xlabel("The same, minus the copies\ntuned on coin flips")
ax.set_title("Against the coin copies", fontsize=7, loc="left", pad=4, x=.02); panel(ax, "b", dx=-.09, dy=1.02)

# c: shortfall of the criteria pick, copy minus untuned, per seed
ax = axes[2]; ax.axvline(0, color=INK, lw=.5, zorder=1)
for t, _ in TASKS:
    for lab, _, col in LABS:
        if lab == "untuned":
            ax.text(0.03, Y[(t, lab)], "reference", transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData), fontsize=5.5, color=MID, va="center"); continue
        for k, s in enumerate((1, 2, 3)):
            v = RD[t]["copies"][COPY.format(lab, s)]["pick"]; forest(ax, [Y[(t, lab)] + .22 - .22 * k], [v[0]], [v[1]], [v[2]], color=col, ms=6, lw=.6)
ax.set_xlim(-.75, .45); ax.set_xticks([-.6, -.3, 0, .3]); ax.set_xticklabels(["−0.6", "−0.3", "0", "0.3"])
ax.set_xlabel("Change in tacit value of the criteria\npick minus the pool mean (s.d.)")
ax.set_title("Shortfall of the criteria model's pick", fontsize=7, loc="left", pad=4, x=.02); panel(ax, "c", dx=-.09, dy=1.02)

TR = mtrans.blended_transform_factory(fig.transFigure, axes[0].transData)
fig.text(.012, max(Y.values()) + 1.45, "Writer (Tulu 3 8B, supervised)", transform=TR, ha="left", va="center", fontsize=6, color=MID)
for t, tname in TASKS:
    fig.text(.012, Y[(t, LABS[0][0])] + .72, tname, transform=TR, ha="left", va="center", fontsize=6.5)
    for lab, lname, col in LABS:
        fig.add_artist(Line2D([.02, .034], [Y[(t, lab)]] * 2, transform=TR, color=col, lw=1.8, solid_capstyle="butt"))
        fig.text(.04, Y[(t, lab)], ("tuned on " + lname) if lab != "untuned" else lname, transform=TR, ha="left", va="center", fontsize=6)

note(axes[0], "Seeds pooled within a tuning target; whiskers:\n95% interval over the 50 prompts.", x=0, y=-.16)
note(axes[1], "Negative: a weaker link than in\nthe coin copies' drafts.", x=0, y=-.16)
note(axes[2], "One marker per seed (three per target),\nwhisker: 95% interval over the 50 prompts.\nNegative: the pick falls further short.", x=0, y=-.16)

RES_P = lambda f: os.path.join(RES, f)
caption = """Drafts of the copies of Tulu 3 8B (supervised checkpoint) tuned on full-model, criteria-model or coin rankings, on 50 held-out prompts with
six drafts per prompt. a, Within-prompt slope of the full-model score on the criteria score among one writer's drafts, divided by the slope among
the task's human reference items (seeds pooled within a tuning target; whiskers are 95% bootstrap intervals over the 50 prompts). b, The same
slope ratio minus that of the copies tuned on coin flips, with its bootstrap interval. c, Tacit value of the criteria model's pick among one
copy's six drafts minus the pool mean, copy minus the untuned writer, one marker per seed with its 95% interval over prompts (s.d. of the
task's human reference items). Under full-model tuning the within-prompt spread of the full-model score also narrows, and the spread control
used for the pretrained and post-trained comparison was not applied here."""
save(fig, NAME, "Tuned copies: link between the scores within a prompt and the criteria pick's shortfall", caption, [RES_P(F_REV), RES_P(F_RD)])

for t, tname in TASKS:
    s = REV[t]["slope_ratio"]
    print(tname, {g: s[g]["point"] for g in ("untuned", "random", "full", "crit")}, "full-coin", s["full_minus_coin"], "crit-coin", s["crit_minus_coin"],
          "pick label means", {l: RD[t]["labels"][l]["pick"][0] for l in ("full", "crit", "random")})
