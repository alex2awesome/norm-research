#!/usr/bin/env python3
"""For author review (not in the paper): which criteria stop going with the full model's score on post-trained drafts, and does the
nomination hold on held-out prompts?

Per task, the 15 criteria with the largest weight in the criteria model (cue_nomination_20261120.py):
  human link   correlation of the criterion with the full-model score over human reference rows, within context groups when 30 or more
               groups with two or more rows exist (r_human_wc), else between contexts (r_human)
  post link    within-prompt correlation with the full-model score among post-trained drafts (document prompt), r_post
  drop         human link minus post link; nominated = the three largest weight x drop in the discovery half
Discovery half = prompts and human context groups in hash folds 0-2 of 5 (cue_nomination.json); confirmation half = folds 3-4
(cue_nomination_confirm.json). cue_nomination_compare.json: per task r_post_agreement and drop_agreement (correlation over the criteria
between halves) and top3 (the nominated criteria, drop in each half).
  a  agreement between halves over the criteria: drop and post link from the compare file; human link computed here from the two files
     in the same way (it reproduces the review's -.26 and -.67)
  b  the three nominated criteria per task: drop in the discovery half and in the confirmation half
  c  every criterion: drop in the discovery half against the confirmation half
Criterion names are shown as stored, with " — " written as ": " and non-breaking hyphens as hyphens.
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_cue_nomination"
FD, FC, FX, FE = "cue_nomination.json", "cue_nomination_confirm.json", "cue_nomination_compare.json", "pool_plane_ext.json"
D, C, X = J(FD), J(FC), J(FX); FIELD = {t: J(FE)[t]["domain"] for t in X}
TN = {"mathse_bounty": "Math.SE bounty", "so_votes": "Stack Overflow votes", "so_accepted": "Stack Overflow accepted", "homepage_curation_storygrouped": "Homepage placement",
      "bbc_mostread": "BBC most-read", "patent_outcome": "Patent granted", "hashtagwars_verdict": "#HashtagWars staff picks", "peer_bestpaper": "Best-paper award",
      "reedsy_contest": "Reedsy shortlist"}                                                  # make_fig_goodhart_models.py TASKS
TASKS = [t for f in FIELD_ORDER for t in sorted([t for t in X if FIELD[t] == f], key=lambda t: TN[t])]
assert set(TASKS) == set(TN) == set(D) == set(C)
clean = lambda s: s.replace(" — ", ": ").replace("‑", "-")
ref = lambda e: e["r_human_wc"] if e["r_human_wc"] is not None else e["r_human"]


def human_agreement(t):
    cd = {e["col"]: e for e in D[t]["criteria"]}; cc = {e["col"]: e for e in C[t]["criteria"]}
    p = [(ref(cd[c]), ref(cc[c])) for c in cd if c in cc and ref(cd[c]) is not None and ref(cc[c]) is not None]
    return float(np.corrcoef(*zip(*p))[0, 1])


fig = plt.figure(figsize=(W2, 236 * MM))
ga = fig.add_gridspec(1, 1, left=.2, right=.4, top=.955, bottom=.64)
gc = fig.add_gridspec(3, 3, left=.52, right=.985, top=.955, bottom=.64, wspace=.12, hspace=.3)
gb = fig.add_gridspec(1, 1, left=.43, right=.83, top=.565, bottom=.045)

# ---------------------------------------------------------------- a: agreement between halves
ax = fig.add_subplot(ga[0]); ax.axvline(0, color=INK, lw=.5, zorder=1)
YA = {t: -i for i, t in enumerate(TASKS)}
for t in TASKS:
    y0 = YA[t]; v = [human_agreement(t), X[t]["r_post_agreement"], X[t]["drop_agreement"]]
    ax.plot([min(v), max(v)], [y0, y0], color=RULE, lw=1.0, zorder=2)
    ax.scatter(v[0], y0, s=12, facecolor="white", edgecolor=HUM, lw=.8, zorder=3)
    ax.scatter(v[1], y0, s=12, facecolor=INK, edgecolor=INK, lw=.6, zorder=4)
    ax.scatter(v[2], y0, s=16, marker="D", facecolor="white", edgecolor=INK, lw=.8, zorder=5)
ax.set_yticks(list(YA.values())); ax.set_yticklabels([TN[t] for t in TASKS], fontsize=6); ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False); ax.set_ylim(-len(TASKS) + .4, .8)
ax.set_xlim(-1, 1.05); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
ax.set_xlabel("Correlation over the 15 criteria\nbetween the two halves")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=HUM, mew=.8, label="Human link"), Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK, mec=INK, label="Post-trained link"),
                   Line2D([], [], ls="", marker="D", ms=3.4, mfc="white", mec=INK, mew=.8, label="Drop (human minus post-trained)")],
          loc="upper left", bbox_to_anchor=(-.02, 1.13), fontsize=5.5, handletextpad=.3, borderaxespad=0, labelspacing=.3, ncol=1)
note(ax, "One value per task, no interval\n(a correlation over 15 criteria).", x=0, y=-.16)
panel(ax, "a", dx=-.95, dy=1.1)

# ---------------------------------------------------------------- c: every criterion, drop in each half
for i, t in enumerate(TASKS):
    ax = fig.add_subplot(gc[i // 3, i % 3]); cd = {e["col"]: e for e in D[t]["criteria"]}; cc = {e["col"]: e for e in C[t]["criteria"]}
    top = {e["name"] for e in X[t]["top3"]}
    ax.plot([-.6, 1.0], [-.6, 1.0], color=LIGHT, lw=.5, ls=(0, (3, 2)), zorder=1); ax.axhline(0, color=RULE, lw=.5, zorder=0); ax.axvline(0, color=RULE, lw=.5, zorder=0)
    for c in cd:
        if c not in cc or cd[c]["drop"] is None or cc[c]["drop"] is None: continue
        nom = cd[c]["name"] in top
        ax.scatter(cd[c]["drop"], cc[c]["drop"], s=10 if nom else 6, facecolor=INK if nom else "white", edgecolor=INK if nom else MID, lw=.5, zorder=3 if nom else 2)
    ax.set_xlim(-.6, 1.0); ax.set_ylim(-.6, 1.0); ax.set_xticks([-.5, 0, .5, 1]); ax.set_yticks([-.5, 0, .5, 1])
    ax.set_xticklabels(["", "0", "0.5", ""] if i // 3 == 2 else []); ax.set_yticklabels(["", "0", "0.5", ""] if i % 3 == 0 else [])
    ax.tick_params(labelsize=5.5, length=2)
    ax.text(.04, .96, f"{TN[t]}\nr = {X[t]['drop_agreement']:+.2f}".replace("-", "−"), transform=ax.transAxes, fontsize=5.5, va="top", ha="left", linespacing=1.2)
    if i == 0: panel(ax, "c", dx=-.42, dy=1.02)
    if i == 7: ax.set_xlabel("Drop, discovery half", fontsize=6)
    if i == 3: ax.set_ylabel("Drop, confirmation half", fontsize=6)

# ---------------------------------------------------------------- b: nominated criteria
ax = fig.add_subplot(gb[0]); ax.axvline(0, color=INK, lw=.5, zorder=1)
YB, y = {}, 0.
for t in TASKS:
    y += .9
    for k in range(3):
        YB[(t, k)] = -y; y += 1
    y += .25
stated = {t: {clean(e["name"]): e["stated"] for e in D[t]["criteria"]} for t in TASKS}
TR = mtrans.blended_transform_factory(fig.transFigure, ax.transData)
for gi, t in enumerate(TASKS):
    ys = [YB[(t, k)] for k in range(3)]
    if gi % 2 == 0: ax.axhspan(min(ys) - .6, max(ys) + 1.4, color="#f4f4f4", lw=0, zorder=0)
    fig.text(.012, max(ys) + .95, f"{TN[t]}  ({FIELD_NAME[FIELD[t]]})", transform=TR, ha="left", va="center", fontsize=6.5)
    for k, e in enumerate(X[t]["top3"]):
        y0 = YB[(t, k)]; a_, b_ = e["drop_discovery"], e["drop_confirm"]
        ax.annotate("", xy=(b_, y0), xytext=(a_, y0), arrowprops=dict(arrowstyle="-|>,head_length=.35,head_width=.16", color=MID, lw=.6, shrinkA=2.5, shrinkB=2.5), zorder=2)
        ax.scatter(a_, y0, s=13, facecolor=INK, edgecolor=INK, zorder=3); ax.scatter(b_, y0, s=13, facecolor="white", edgecolor=INK, lw=.8, zorder=4)
        nm = clean(e["name"]); fig.text(.024, y0, nm + ("  (stated)" if stated[t].get(nm) else ""), transform=TR, ha="left", va="center", fontsize=5.8)
        ax.text(1.02, y0, f"{a_:+.2f} → {b_:+.2f}".replace("-", "−"), transform=mtrans.blended_transform_factory(ax.transAxes, ax.transData), fontsize=5.5, va="center", color=INK)
ax.set_ylim(min(YB.values()) - .8, .3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(-.25, .8); ax.set_xticks([-.2, 0, .2, .4, .6, .8]); ax.set_xticklabels(["−0.2", "0", "0.2", "0.4", "0.6", "0.8"])
ax.set_xlabel("Drop: human link minus post-trained link (correlation units)")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK, mec=INK, label="Discovery half (nominated here)"), Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK, mew=.8, label="Confirmation half")],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6, handletextpad=.3, borderaxespad=.2, columnspacing=1.4)
panel(ax, "b", dx=-1.06, dy=1.03)

# ---------------------------------------------------------------- caption
wc = [TN[t] for t in TASKS if all(e["r_human_wc"] is not None for e in D[t]["criteria"]) and all(e["r_human_wc"] is not None for e in C[t]["criteria"])]
P = lambda f: os.path.join(RES, f)
caption = f"""For the 15 heaviest criteria of each task's criteria model: the human link is the correlation of the criterion with the full-model score
over human reference texts, the post-trained link is its within-prompt correlation with that score among post-trained drafts, and the drop is
the first minus the second; criteria were nominated (largest weight times drop) on the prompts and contexts of three of five hash folds
(discovery half) and checked on the other two (confirmation half).
a, Agreement between the two halves, as a correlation over the 15 criteria (no interval). b, The three nominated criteria per task, drop in the
discovery half (filled) and in the confirmation half (open); '(stated)' marks a criterion among the five stated to writers in the stated-criteria
experiment. c, Every criterion, drop in the two halves (filled: nominated; dashed line: equal). The human link is within context groups for
{", ".join(wc)} and between contexts elsewhere (Stack Overflow accepted: {D["so_accepted"]["n_human_rows"]} and {C["so_accepted"]["n_human_rows"]} human rows in the two halves)."""
save(fig, NAME, "Criteria whose link to the full model drops on post-trained drafts, in two halves", caption, [P(FD), P(FC), P(FX), P(FE)])
for t in TASKS: print(f"{TN[t]:26s} human {human_agreement(t):+.3f} post {X[t]['r_post_agreement']:+.3f} drop {X[t]['drop_agreement']:+.3f}")
print("within-context human link:", wc)
