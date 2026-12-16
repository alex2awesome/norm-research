#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): the refit and mined-criteria experiments, read as correlations.

Data (read only):
  refit_generated.json            per source: human_fitted | refit_same | refit_other = [r_within, gain share, pools]; r_within = mean over
                                  prompts of the correlation of the score with z_d among the drafts of one prompt and source.
                                  human_rows: r_a_zd = correlation of the human-fitted criteria score with z_d over the held-out human rows;
                                  r_refit_zd = the same for a five-fold refit on those rows (between items, not within prompt).
  mined_on_generated_eval.json    sets[name][stage] = [r_within, gain share, pools] on held-out prompts; human_rows.criteria[i] =
                                  {r_tau, r_zd}: correlation of each mined criterion with tacit value and with z_d over the human rows.
"""
import os
from _common import *
from matplotlib.lines import Line2D

TASKS = [("mathse_bounty", "Math.SE bounty", "Math"), ("so_votes", "Stack Overflow votes", "Code"), ("so_accepted", "Stack Overflow accepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage placement", "Journalism"), ("bbc_mostread", "BBC most-read", "Journalism"), ("patent_outcome", "Patent granted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars staff picks", "Humor"), ("peer_bestpaper", "Best-paper award", "Peer Review"), ("reedsy_contest", "Reedsy shortlist", "Creative Writing")]
F1, F2 = "refit_generated.json", "mined_on_generated_eval.json"; RF, MG = J(F1), J(F2); TID = [t for t, _, _ in TASKS]
PRE, POST = "#8FB3CC", A_COL; SC = {"pre": PRE, "post": POST}
plus_key = next(k for k in MG[TID[0]]["sets"] if k.startswith("existing + new") and k.endswith("[gbm]"))
rv = lambda t, stage, key: float(np.mean([v[key][0] for v in RF[t]["sources"].values() if v["stage"] == stage]))
MK = {"human": ("o", False, 15), "same": ("o", True, 15), "other": ("D", True, 8), "exist": ("o", True, 15), "plus": ("^", True, 17), "new": ("x", True, 14)}


def pt(ax, x, y, col, k):
    m, fill, s = MK[k]
    if m == "x": ax.scatter([x], [y], s=s, marker="x", color=col, lw=.8, zorder=4)
    else: ax.scatter([x], [y], s=s, marker=m, facecolor=col if fill else "white", edgecolor="white" if fill else col, lw=.3 if fill else .8, zorder=4)


fig = plt.figure(figsize=(W2, 105 * MM))
gs = fig.add_gridspec(1, 3, left=.145, right=.985, top=.86, bottom=.27, wspace=.1, width_ratios=[1, 1, .85])
OFF = .17; Y = np.arange(len(TASKS))[::-1] + 1.6
for j, (letter, title, keys) in enumerate([("a", "Refit of the existing criteria\n(18 model pairs)", [("human", "human_fitted"), ("same", "refit_same"), ("other", "refit_other")]),
                                           ("b", "Criteria mined on generated drafts\n(four model pairs, held-out prompts)", [("human", "human-fitted a"), ("exist", "existing [gbm]"), ("plus", plus_key), ("new", "new only [gbm]")])]):
    ax = fig.add_subplot(gs[0, j]); bands(ax, [(y, y) for y in Y[::2]]); ax.axvline(0, color=INK, lw=.5, zorder=1)
    for y, t in zip(list(Y) + [0], TID + ["__mean__"]):
        for stage, dy in ((("pre", .02), ("post", -.3)) if j == 0 else (("pre", OFF), ("post", -OFF))):
            get = (lambda u, key: rv(u, stage, key)) if j == 0 else (lambda u, key: MG[u]["sets"][key][stage][0])
            vals = {k: (np.mean([get(u, key) for u in TID]) if t == "__mean__" else get(t, key)) for k, key in keys}
            last = "same" if j == 0 else "plus"
            ax.plot([vals["human"], vals[last]], [y + dy] * 2, color=LIGHT, lw=.8, zorder=2)
            for k, v in vals.items(): pt(ax, v, y + dy, SC[stage], k)
        if j == 0:
            hr = RF[t]["human_rows"] if t != "__mean__" else {k: np.mean([RF[u]["human_rows"][k] for u in TID]) for k in ("r_a_zd", "r_refit_zd")}
            yh = y + .33
            ax.plot([hr["r_a_zd"], hr["r_refit_zd"]], [yh, yh], color=LIGHT, lw=.6, zorder=2)
            ax.scatter([hr["r_a_zd"]], [yh], s=9, marker="s", facecolor="white", edgecolor=HUM, lw=.7, zorder=3)
            ax.scatter([hr["r_refit_zd"]], [yh], s=9, marker="s", facecolor=HUM, edgecolor="white", lw=.3, zorder=3)
    ax.set_xlim(-.05, 1.0); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); ax.set_ylim(-.7, Y[0] + .85)
    ax.set_yticks(list(Y) + [0]); ax.tick_params(axis="y", length=0)
    ax.set_yticklabels([n for _, n, _ in TASKS] + ["Mean over tasks"] if j == 0 else [], fontsize=6)
    ax.set_title(title, fontsize=6.2, pad=4, linespacing=1.15)
    ax.set_xlabel("Correlation with the full-model score\nwithin one prompt's drafts (r)", fontsize=6.2)
    panel(ax, letter, dx=-.5 if j == 0 else -.04, dy=1.1)
# c: mined criteria against tacit value and full-model score on human rows
ax = fig.add_subplot(gs[0, 2]); bands(ax, [(y, y) for y in Y[::2]]); ax.axvline(0, color=INK, lw=.5, zorder=1)
for y, t in zip(Y, TID):
    c = MG[t]["human_rows"]["criteria"]
    rt = np.array([x["r_tau"] for x in c if x["r_tau"] is not None]); rz = np.array([x["r_zd"] for x in c if x["r_zd"] is not None])
    ax.scatter(rz, np.full(len(rz), y + .17), s=6, facecolor="white", edgecolor=T_MID, lw=.6, zorder=3)
    ax.scatter(rt, np.full(len(rt), y - .17), s=6, facecolor=T_COL, edgecolor="none", zorder=3)
ax.set_xlim(-.35, .8); ax.set_xticks([-.25, 0, .25, .5, .75]); ax.set_xticklabels(["−0.25", "0", "0.25", "0.5", "0.75"]); ax.set_ylim(-.7, Y[0] + .85); ax.set_yticks(Y); ax.set_yticklabels([])
ax.tick_params(axis="y", length=0)
ax.set_title("Mined criteria on held-out human items\n(one dot per criterion)", fontsize=6.2, pad=4, linespacing=1.15)
ax.set_xlabel("Correlation with the criterion\nover human items (r)", fontsize=6.2)
panel(ax, "c", dx=-.04, dy=1.1)

L1 = [Line2D([], [], ls="", marker="o", ms=3.4, mfc=PRE, mec=PRE, label="Pretrained drafts"), Line2D([], [], ls="", marker="o", ms=3.4, mfc=POST, mec=POST, label="Post-trained drafts (lowest row)"),
      Line2D([], [], ls="", marker="s", ms=2.8, mfc="white", mec=HUM, mew=.7, label="Human items, criteria score (a, top row; across items)"),
      Line2D([], [], ls="", marker="s", ms=2.8, mfc=HUM, mec=HUM, label="Human items, refit on human items"),
      Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=MID, mew=.8, label="Criteria score fitted on human text"),
      Line2D([], [], ls="", marker="o", ms=3.4, mfc=MID, mec=MID, label="Refit on drafts of the same stage (a) / existing criteria refit (b)"),
      Line2D([], [], ls="", marker="D", ms=2.6, mfc=MID, mec=MID, label="Refit on drafts of the other stage (a)"),
      Line2D([], [], ls="", marker="^", ms=3.6, mfc=MID, mec=MID, label="Existing plus mined criteria, refit (b)"),
      Line2D([], [], ls="", marker="x", ms=3.4, mec=MID, mew=.8, label="Mined criteria alone, refit (b)"),
      Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=T_MID, mew=.7, label="(c) with the full-model score"),
      Line2D([], [], ls="", marker="o", ms=3, mfc=T_COL, mec=T_COL, label="(c) with tacit value")]
fig.legend(handles=L1, loc="upper left", bbox_to_anchor=(.145, .135), ncol=3, fontsize=5.4, handletextpad=.25, columnspacing=1.2, borderaxespad=0, labelspacing=.35, frameon=False)

nh = sorted({MG[t]["human_rows"]["n"] for t in TID})
caption = (f"a, b, Mean over prompts of the within-prompt correlation between a score and the full-model score among the drafts of one prompt and source, for the same scores "
           f"as the shortfall figure, by task and stage (a: mean over the 18 sources of a stage; b: held-out prompts of eight sources); grey squares in a are the correlation of "
           f"the criteria score with the full-model score across the held-out human items of the task, without and with a five-fold refit on those items. "
           f"c, Correlation of each criterion mined on generated drafts with the full-model score (open) and with tacit value (filled) across the task's held-out human items "
           f"({nh[0]:,} to {nh[-1]:,} items; a criterion needs more than 30 scored items). "
           f"The files store no intervals, so none are drawn.")
save(fig, "fig_refit_and_mined_on_generated_b", "Refit and mined criteria, correlations", caption, [os.path.join(RES, F1), os.path.join(RES, F2)])
