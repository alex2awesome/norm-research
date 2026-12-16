#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): the stated-criteria experiment.

Data (read only): stated_criteria_readout.json (stated_readout.py). Per writer and task, the same 50 prompts were written under a neutral
note, under the task's five heaviest criteria ("criteria") and under the same five with emphasis ("emphasis"). Stored per condition:
the per-prompt difference to the neutral draft, [mean, 2.5%, 97.5%] over 2,000 resamples of prompts, for
  stated  mean judge score of the five stated criteria (each standardised on the human reference rows)
  a       criteria (articulated) model score;  zd  full (dense) model score;  tau  tacit value (zd - b a - mu) / sigma;  all in s.d. of human items
  loglen  change in log length (characters)
Writer names are read from stated_readout.py (NAME) without running it.
"""
import ast, os
from _common import *
from matplotlib.lines import Line2D

PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext")
NAME = next(ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(PE, "stated_readout.py")).read()).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "NAME")
TASKS = [("mathse_bounty", "Math.SE bounty", "Math"), ("so_votes", "Stack Overflow votes", "Code"), ("so_accepted", "Stack Overflow accepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage placement", "Journalism"), ("bbc_mostread", "BBC most-read", "Journalism"), ("patent_outcome", "Patent granted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars staff picks", "Humor"), ("peer_bestpaper", "Best-paper award", "Peer Review"), ("reedsy_contest", "Reedsy shortlist", "Creative Writing")]
F = "stated_criteria_readout.json"; R = J(F)
W = [w for w in NAME if w in R]; NW = len(W); Y = np.arange(NW)[::-1].astype(float)
TID = [t for t, _, _ in TASKS]
assert all(set(R[w]) == set(TID) for w in W)
WLAB = {w: NAME[w].replace(" (document header)", "\n(note under a document header)") for w in W}
Q = [("stated", "Stated five criteria\n(judge score)", A_COL), ("a", "Criteria score", A_COL), ("zd", "Full-model score", T_MID), ("tau", "Tacit value", T_COL)]
COL = {k: c for k, _, c in Q}

fig = plt.figure(figsize=(W2, 150 * MM))
# ---------------------------------------------------------------------------------------- a: mean over tasks per writer
gs_a = fig.add_gridspec(1, 5, left=.2, right=.985, top=.915, bottom=.65, wspace=.22)
XL = {"stated": (-.25, 1.35), "a": (-.65, .85), "zd": (-.75, .55), "tau": (-1.1, .95)}
for j, (k, lab, col) in enumerate(Q + [("loglen", "Length, emphasis over\nneutral (ratio)", INK)]):
    ax = fig.add_subplot(gs_a[0, j]); ax.axvline(1 if k == "loglen" else 0, color=INK, lw=.5, zorder=1)
    for y, w in zip(Y, W):
        ve = np.array([R[w][t]["emphasis"][k][0] for t in TID]); vc = np.array([R[w][t]["criteria"][k][0] for t in TID])
        if k == "loglen": ve, vc = np.exp(ve), np.exp(vc)
        ax.scatter(ve, np.full(len(ve), y), s=5, facecolor=col, edgecolor="none", alpha=.3, zorder=2)
        ax.scatter([vc.mean() if k != "loglen" else np.exp(np.log(vc).mean())], [y], s=16, facecolor="white", edgecolor=col, lw=.8, zorder=3)
        ax.scatter([ve.mean() if k != "loglen" else np.exp(np.log(ve).mean())], [y], s=16, facecolor=col, edgecolor="white", lw=.4, zorder=4)
    if k == "loglen":
        ax.set_xscale("log"); ax.set_xlim(.65, 2.6); ax.set_xticks([.75, 1, 1.5, 2]); ax.set_xticklabels(["0.75", "1", "1.5", "2"]); ax.minorticks_off()
    else: ax.set_xlim(*XL[k])
    ax.set_ylim(-.6, NW - .4); ax.set_title(lab, fontsize=6.2, pad=3)
    if j == 0:
        ax.set_yticks(Y); ax.set_yticklabels([WLAB[w] for w in W], fontsize=6); ax.tick_params(axis="y", length=0)
        panel(ax, "a", dx=-1.08, dy=1.115)
    else: ax.set_yticks([]); ax.spines["left"].set_visible(False)
    if j == 2: ax.set_xlabel("Change from the neutral draft (s.d. of human items)", fontsize=6.2, x=-.1)
A0 = fig.axes[0]
A0.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec="white", mew=.4, label="Emphasised criteria, mean over tasks"),
                   Line2D([], [], ls="", marker="o", ms=2.4, mfc=INK, mec="none", alpha=.3, label="the same, one task"),
                   Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK, mew=.8, label="Criteria without emphasis, mean over tasks")],
          loc="upper left", bbox_to_anchor=(0, -.2), ncol=3, fontsize=5.6, handletextpad=.3, columnspacing=1.4, borderaxespad=0, frameon=False)
fig.text(.2, .555, "Right of zero: the drafts written under the stated criteria score higher than the neutral drafts of the same prompts. Length: geometric mean "
         "over tasks of the length ratio.", fontsize=5.5, color=MID, ha="left", va="top")

# ---------------------------------------------------------------------------------------- b: by task, emphasis minus neutral
gs_b = fig.add_gridspec(1, 9, left=.2, right=.985, top=.425, bottom=.1, wspace=.16)
OFF = {"a": .24, "zd": 0., "tau": -.24}
for j, (t, nm, fld) in enumerate(TASKS):
    ax = fig.add_subplot(gs_b[0, j]); ax.axvline(0, color=INK, lw=.5, zorder=1); bands(ax, [(y, y) for y in Y[::2]])
    for y, w in zip(Y, W):
        e = R[w][t]["emphasis"]
        for k, dy in OFF.items(): forest(ax, [y + dy], [e[k][0]], [e[k][1]], [e[k][2]], color=COL[k], ms=5.5, lw=.55)
    ax.set_xlim(-1.45, 1.35); ax.set_xticks([-1, 0, 1]); ax.set_ylim(-.6, NW - .4); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(nm.replace(" ", "\n", 1), fontsize=5.8, pad=3, linespacing=1.1); ax.text(.5, 1.115, fld, transform=ax.transAxes, fontsize=5.3, color=MID, ha="center", va="bottom")
    if j == 0:
        ax.set_yticks(Y); ax.set_yticklabels([WLAB[w] for w in W], fontsize=6); ax.tick_params(axis="y", length=0)
        panel(ax, "b", dx=-1.55, dy=1.115)
TB = fig.axes[-9:]; x0, x1 = TB[0].get_position().x0, TB[-1].get_position().x1; yb = TB[0].get_position().y0
fig.text((x0 + x1) / 2, yb - .035, "Emphasised criteria minus neutral note, same prompt (s.d. of human items)", fontsize=6.2, ha="center", va="top")
fig.legend(handles=[Line2D([], [], color=COL[k], lw=.6, marker="o", ms=2.8, mec="white", mew=.3, label=lab) for k, lab in
                    (("a", "Criteria score"), ("zd", "Full-model score"), ("tau", "Tacit value"))] ,
           loc="upper left", bbox_to_anchor=(x0, yb - .06), ncol=3, fontsize=5.6, handletextpad=.3, columnspacing=1.4, borderaxespad=0, frameon=False)
fig.text(x0 + .33, yb - .062, "Within each row, top to bottom; whiskers: 95% intervals over the 50 prompts (resampled).", fontsize=5.5, color=MID, ha="left", va="top")

nmin = min(R[w][t][c]["n"] for w in W for t in TID for c in ("criteria", "emphasis"))
caption = (f"Seven writers drafted the same 50 prompts of nine tasks three times: under a neutral note, under five of the task's most heavily weighted criteria, and under the same "
           f"five with emphasis; every value is the per-prompt difference to the neutral draft in s.d. of the task's held-out human items (prompts with drafts in both conditions, "
           f"{nmin} to 50 per task). "
           f"a, Per writer, mean over the nine tasks of the change in the judge's score of the five stated criteria, the criteria score, the full-model score and tacit value, "
           f"and the length ratio; small dots are tasks (emphasised condition). "
           f"b, The same three scores by task under the emphasised criteria, with 95% intervals over 2,000 resamples of prompts. "
           f"The pretrained Llama 3.1 8B received the criteria as a note under a document header; the resampling shares one random stream across writers, so an interval "
           f"close to zero can shift slightly when the set of writers changes.")
save(fig, "fig_stated_criteria", "Criteria stated in the writing prompt", caption, [os.path.join(RES, F)])
