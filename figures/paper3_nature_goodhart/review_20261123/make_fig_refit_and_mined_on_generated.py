#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): can the criteria, re-weighted on generated drafts or extended by criteria mined on
generated drafts, pick what the full model picks?

Data (read only):
  refit_generated.json             refit_generated_20261119.py: nine tasks, drafts of the 18 pretrained / post-trained pairs under the
                                   document prompt (36 sources). Per source: human_fitted | refit_same | refit_other = [r_within,
                                   gain share, pools]; refit = gradient boosting on the criteria model's own columns with z_d as target,
                                   five folds by prompt, trained on all sources of one stage (same stage or the other stage).
  mined_on_generated_eval.json     mined_on_generated/eval_new_criteria.py: nine tasks, four pairs (8 sources), weights fitted on prompts
                                   of hash folds 0-2, every readout on folds 3-4. sets[name][stage] = [r_within, gain share, pools].
gain share = sum over pools of (z_d of the score's pick minus the pool mean) / sum over pools of (largest z_d minus the pool mean), i.e. the
share of the full model's own best gain that the score's pick obtains. Plotted: shortfall = 1 - gain share. Neither file stores intervals.
"""
import os
from _common import *
from matplotlib.lines import Line2D

TASKS = [("mathse_bounty", "Math.SE bounty", "Math"), ("so_votes", "Stack Overflow votes", "Code"), ("so_accepted", "Stack Overflow accepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage placement", "Journalism"), ("bbc_mostread", "BBC most-read", "Journalism"), ("patent_outcome", "Patent granted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars staff picks", "Humor"), ("peer_bestpaper", "Best-paper award", "Peer Review"), ("reedsy_contest", "Reedsy shortlist", "Creative Writing")]
F1, F2 = "refit_generated.json", "mined_on_generated_eval.json"; RF, MG = J(F1), J(F2); TID = [t for t, _, _ in TASKS]
assert set(RF) == set(TID) and set(MG) == set(TID)
PRE, POST = "#8FB3CC", A_COL           # pretrained = light tint of the criteria blue, post-trained = the criteria blue
SC = {"pre": PRE, "post": POST}
short = lambda g: 1 - g


def refit_val(t, stage, key):
    """mean over the sources of one stage of the gain share (as refit_generated_20261119.py prints it)"""
    return float(np.mean([v[key][1] for v in RF[t]["sources"].values() if v["stage"] == stage]))


nsrc = {s: {len([v for v in RF[t]["sources"].values() if v["stage"] == s]) for t in TID} for s in ("pre", "post")}
assert nsrc == {"pre": {18}, "post": {18}}, nsrc
MK = {"human": dict(marker="o", fill=False, ms=15, lab="Criteria score fitted on human text"),
      "same": dict(marker="o", fill=True, ms=15, lab="Refit on drafts of the same stage"),
      "other": dict(marker="D", fill=True, ms=8, lab="Refit on drafts of the other stage"),
      "exist": dict(marker="o", fill=True, ms=15, lab="Existing criteria, refit"),
      "plus": dict(marker="^", fill=True, ms=17, lab="Existing plus mined criteria, refit"),
      "new": dict(marker="x", fill=True, ms=14, lab="Mined criteria alone, refit")}


def pt(ax, x, y, col, k, z=4):
    m = MK[k]
    if m["marker"] == "x": ax.scatter([x], [y], s=m["ms"], marker="x", color=col, lw=.8, zorder=z)
    else: ax.scatter([x], [y], s=m["ms"], marker=m["marker"], facecolor=col if m["fill"] else "white", edgecolor=col if not m["fill"] else "white", lw=.8 if not m["fill"] else .3, zorder=z)


fig = plt.figure(figsize=(W2, 165 * MM))
gs = fig.add_gridspec(2, 2, left=.2, right=.985, top=.9, bottom=.07, height_ratios=[1.3, 1], hspace=.56, wspace=.08)
OFF = .17; Y = np.arange(len(TASKS))[::-1] + 1.6
panels = [("a", "Refit of the existing criteria on generated drafts\n(18 model pairs, 36 sources, five folds by prompt)", [("human", "human_fitted"), ("same", "refit_same"), ("other", "refit_other")], None),
          ("b", "Criteria mined on generated drafts\n(four model pairs, eight sources, held-out prompts)", [("human", "human-fitted a"), ("exist", "existing [gbm]"), ("plus", None), ("new", "new only [gbm]")], None)]
plus_key = next(k for k in MG[TID[0]]["sets"] if k.startswith("existing + new") and k.endswith("[gbm]"))
for j, (letter, title, keys, _) in enumerate(panels):
    ax = fig.add_subplot(gs[0, j]); bands(ax, [(y, y) for y in Y[::2]])
    for y, t in zip(list(Y) + [0], TID + ["__mean__"]):
        for stage, dy in (("pre", OFF), ("post", -OFF)):
            vals = {}
            for k, key in keys:
                key = key or plus_key
                if t == "__mean__":
                    vals[k] = np.mean([refit_val(u, stage, key) if j == 0 else MG[u]["sets"][key][stage][1] for u in TID])
                else: vals[k] = refit_val(t, stage, key) if j == 0 else MG[t]["sets"][key][stage][1]
            last = "same" if j == 0 else "plus"
            ax.plot([short(vals["human"]), short(vals[last])], [y + dy] * 2, color=LIGHT, lw=.8, zorder=2)
            for k in vals: pt(ax, short(vals[k]), y + dy, SC[stage], k)
    ax.set_xlim(0, 1.0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylim(-.7, Y[0] + .7); ax.set_yticks(list(Y) + [0])
    if j == 0:
        ax.set_yticklabels([n for _, n, f in TASKS] + ["Mean over tasks"], fontsize=6); ax.tick_params(axis="y", length=0)
    else: ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=6.2, pad=4, linespacing=1.15)
    ax.set_xlabel("Shortfall: share of the full model's best gain\nthat the pick of this score misses", fontsize=6.2)
    hd = [Line2D([], [], ls="", marker=MK[k]["marker"], ms=3.4 if MK[k]["marker"] != "D" else 2.6, mfc=(MID if MK[k]["fill"] else "white") if MK[k]["marker"] != "x" else MID,
                 mec=MID, mew=.8, label=MK[k]["lab"]) for k, _ in keys]
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0, -.25), ncol=2, fontsize=5.4, handletextpad=.2, borderaxespad=0, labelspacing=.3, columnspacing=1.0, frameon=False)
    panel(ax, letter, dx=-.36 if j == 0 else -.04, dy=1.07)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.4, mfc=PRE, mec=PRE, label="Pretrained drafts (upper row of each task)"),
                    Line2D([], [], ls="", marker="o", ms=3.4, mfc=POST, mec=POST, label="Post-trained drafts (lower row)")],
           loc="lower left", bbox_to_anchor=(.2, .965), ncol=2, fontsize=5.8, handletextpad=.2, columnspacing=1.6, borderaxespad=0, frameon=False)

# ------------------------------------------------------------------------------------------------ c: mean over tasks, remaining share
ax = fig.add_subplot(gs[1, :])
ROWS = [("Refit (18 pairs)", None, None),
        ("Fitted on human text", 0, "human_fitted"), ("Refit, same stage", 0, "refit_same"), ("Refit, other stage", 0, "refit_other"),
        ("Mined criteria (four pairs)", None, None),
        ("Fitted on human text", 1, "human-fitted a"), ("Existing criteria, refit (boosting)", 1, "existing [gbm]"), ("Existing plus mined, refit (boosting)", 1, plus_key),
        ("Mined alone, refit (boosting)", 1, "new only [gbm]"), ("Existing criteria, refit (linear)", 1, "existing [ridge]"),
        ("Existing plus mined, refit (linear)", 1, next(k for k in MG[TID[0]]["sets"] if k.startswith("existing + new") and k.endswith("[ridge]"))),
        ("Mined alone, refit (linear)", 1, "new only [ridge]"), ("Human-fitted score plus mined (linear)", 1, next(k for k in MG[TID[0]]["sets"] if k.startswith("a + new")))]
yy = -np.arange(len(ROWS), dtype=float); yy[4:] -= .4; yy[0] += .0
ref = {}
for (lab, ex, key), y in zip(ROWS, yy):
    if ex is None:
        ax.text(-.005, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, fontweight="bold"); continue
    ax.text(-.005, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.9)
    out = []
    for stage, dy in (("pre", .17), ("post", -.17)):
        g = np.mean([refit_val(u, stage, key) if ex == 0 else MG[u]["sets"][key][stage][1] for u in TID]); s_ = short(g)
        if key in ("human_fitted", "human-fitted a"): ref[(ex, stage)] = s_
        ax.plot([0, s_], [y + dy] * 2, color=SC[stage], lw=2.2, solid_capstyle="butt", zorder=3)
        out.append(s_ / ref[(ex, stage)])
    ax.text(1.03, y, "%.2f   %.2f" % tuple(out), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.8)
ax.text(1.03, yy[0] + .35, "Shortfall as a share of\nthe human-fitted shortfall\npretrained  post-trained", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=5.4, color=MID, linespacing=1.15)
ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_ylim(yy[-1] - .6, .6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.axvline(0, color=INK, lw=.5)
ax.set_xlabel("Shortfall, mean over the nine tasks", fontsize=6.2)
pa = fig.axes[0].get_position(); ax.set_position([pa.x0 + .1, .07, .5, ax.get_position().height])
panel(ax, "c", dx=-.5, dy=1.02)

ntr = [MG[t]["n_train"] for t in TID]; nte = [MG[t]["n_test"] for t in TID]
npool = min(MG[t]["sets"]["human-fitted a"][s][2] for t in TID for s in ("pre", "post"))
caption = (f"Shortfall of a score's pick is the share of the full model's own best gain within a prompt (largest full-model score minus the prompt mean, summed over prompts) "
           f"that the draft ranked first by the score does not obtain; 0 means the score picks what the full model picks. "
           f"a, The existing criteria with weights fitted on human text, and the same criteria re-weighted on generated drafts with the full-model score as target "
           f"(boosted trees, five folds by prompt), by task; each value is the mean over the 18 sources of a stage. "
           f"b, Criteria mined by GPT-5.6 Luna from pairs of drafts with equal criteria score and different full-model score, evaluated on held-out prompts "
           f"({min(nte):,} to {max(nte):,} drafts per task; weights fitted on {min(ntr):,} to {max(ntr):,}; at least {npool} pools of one prompt and source per stage and task). "
           f"c, Means over tasks, with the shortfall relative to the human-fitted score of the same experiment; neither file stores intervals, so none are drawn.")
save(fig, "fig_refit_and_mined_on_generated", "Refit and mined criteria on generated drafts", caption, [os.path.join(RES, F1), os.path.join(RES, F2)])
