#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): the stated-criteria experiment, one row per stated criterion.

Data (read only): stated_per_criterion.json (stated_per_criterion_20261120.py; tags sc1 and sc2 only, so Claude Sonnet 5.5, which ran
under its own tag, is not in this file). Per task, writer and stated criterion:
  emphasis   [mean, 2.5%, 97.5%, n]: emphasised criteria minus neutral note, judge score of that criterion, s.d. over the human reference
             rows; interval over prompts; n = prompts with a score in both conditions
  r_human_discovery / r_post_discovery, r_human_confirm / r_post_confirm   from the cue nomination tables (cue_nomination_20261120.py):
             correlation of the criterion with the full model's score among human reference rows (within context groups where 30 or more
             exist, else between items) and within prompt among post-trained drafts under the document prompt (18 models); discovery half =
             prompts of hash folds 0-2, confirmation half = folds 3-4. Absent for criteria outside the 15 heaviest of the cue table.
Estimates that rest on fewer than 10 prompts are not drawn.
"""
import os, textwrap
from _common import *
from matplotlib.lines import Line2D

TASKS = [("mathse_bounty", "Math.SE bounty", "Math"), ("so_votes", "Stack Overflow votes", "Code"), ("so_accepted", "Stack Overflow accepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage placement", "Journalism"), ("bbc_mostread", "BBC most-read", "Journalism"), ("patent_outcome", "Patent granted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars staff picks", "Humor"), ("peer_bestpaper", "Best-paper award", "Peer Review"), ("reedsy_contest", "Reedsy shortlist", "Creative Writing")]
F = "stated_per_criterion.json"; R = J(F); NMIN = 10
WRITERS = [w for w in ("Llama 3.1 8B pretrained", "Llama 3.1 8B Instruct", "Tulu 3 8B SFT", "Tulu 3 8B final", "Llama 3.1 70B Instruct", "Claude Sonnet 5.5", "GPT-5.6 Luna")
           if all(w in R[t] for t, _, _ in TASKS)]
assert all(set(R[t]) == set(WRITERS) for t, _, _ in TASKS), "writer sets differ by task"
clean = lambda s: s.replace("—", ":").replace("‑", "-").replace(" :", ":")

# rows: a header per task, then its five criteria in the stored order
rows, y = [], 0.
for t, nm, fld in TASKS:
    rows.append(("head", t, f"{nm} ({fld})", y)); y -= 1.05
    for c in R[t][WRITERS[0]]["criteria"]:
        rows.append(("crit", t, c["name"], y)); y -= 1
    y -= .25
YMIN = y + .25

fig = plt.figure(figsize=(W2, 196 * MM))
L, RGT, TOP, BOT = .265, .985, .95, .1
gs = fig.add_gridspec(1, len(WRITERS) + 1, left=L, right=RGT, top=TOP, bottom=BOT, wspace=.13, width_ratios=[1] * len(WRITERS) + [1.25])
dropped = zero_ties = 0
for j, w in enumerate(WRITERS):
    ax = fig.add_subplot(gs[0, j]); ax.axvline(0, color=INK, lw=.5, zorder=1)
    for kind, t, nm, yy in rows:
        if kind != "crit": continue
        c = next(x for x in R[t][w]["criteria"] if x["name"] == nm)
        e = c.get("emphasis")
        if e is None or e[3] < NMIN: dropped += 1; continue
        forest(ax, [yy], [e[0]], [e[1]], [e[2]], color=A_COL, ms=6, lw=.55); zero_ties += e[1] == e[2] == 0
    ax.set_xlim(-1.8, 3.8); ax.set_xticks([-1, 0, 1, 2, 3]); ax.set_ylim(YMIN - .3, .9); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(w.replace(" Instruct", "\nInstruct").replace(" pretrained", "\npretrained").replace(" SFT", "\nSFT").replace(" final", "\nfinal").replace("GPT-5.6 Luna", "GPT-5.6\nLuna"),
                 fontsize=5.8, pad=3, linespacing=1.1)
    for kind, t, nm, yy in rows:
        if kind == "head": ax.axhline(yy - .55, color=RULE, lw=.4, zorder=0)
    if j == 0:
        for kind, t, nm, yy in rows:
            if kind == "head": ax.text(-.06, yy, nm, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, fontweight="bold")
            else: ax.text(-.06, yy, textwrap.shorten(clean(nm), 56, placeholder="..."), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=5.4)
        panel(ax, "a", dx=-2.45, dy=1.035)
# link column
ax = fig.add_subplot(gs[0, -1]); ax.axvline(0, color=INK, lw=.5, zorder=1)
for kind, t, nm, yy in rows:
    if kind == "head": ax.axhline(yy - .55, color=RULE, lw=.4, zorder=0); continue
    c = next(x for x in R[t][WRITERS[0]]["criteria"] if x["name"] == nm)
    for half, dy in (("discovery", .2), ("confirm", -.2)):
        h, p = c.get("r_human_" + half), c.get("r_post_" + half)
        if h is None or p is None: continue
        ax.plot([h, p], [yy + dy] * 2, color=LIGHT, lw=.7, zorder=2)
        ax.scatter([h], [yy + dy], s=7, facecolor="white", edgecolor=INK, lw=.6, zorder=3); ax.scatter([p], [yy + dy], s=7, facecolor=INK, edgecolor="white", lw=.3, zorder=4)
ax.set_xlim(-.3, 1.0); ax.set_xticks([0, .5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_ylim(YMIN - .3, .9); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_title("Correlation with the\nfull-model score (r)", fontsize=5.8, pad=3, linespacing=1.1)
panel(ax, "b", dx=-.12, dy=1.035)
WA = fig.axes[:len(WRITERS)]; x0, x1 = WA[0].get_position().x0, WA[-1].get_position().x1
fig.text((x0 + x1) / 2, BOT - .03, "Emphasised criteria minus neutral note: judge score of this criterion (s.d. of human items)", fontsize=6.2, ha="center", va="top")
fig.text(ax.get_position().x0, BOT - .052, "Upper pair: prompts of\nfolds 0 to 2; lower pair:\nfolds 3 to 4", fontsize=5.3, color=MID, ha="left", va="top", linespacing=1.2)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=INK, mew=.6, label="Human items"),
                    Line2D([], [], ls="", marker="o", ms=3, mfc=INK, mec="white", mew=.3, label="Post-trained drafts")],
           loc="upper left", bbox_to_anchor=(ax.get_position().x0 - .01, BOT - .024), ncol=1, fontsize=5.5, handletextpad=.2, borderaxespad=0, frameon=False, labelspacing=.25)

ntot = sum(1 for k, *_ in rows if k == "crit") * len(WRITERS)
caption = (f"a, For each of the five criteria stated in a task's writing prompt (45 criteria, nine tasks) and each of {len(WRITERS)} writers, the change in the judge's score of that "
           f"criterion when the criteria are stated with emphasis, relative to a neutral note on the same prompt, in s.d. of the criterion over held-out human items; whiskers are 95% "
           f"intervals over prompts; {dropped} of {ntot} estimates rest on fewer than {NMIN} prompts with a score in both conditions and are not drawn. "
           f"b, Correlation of each criterion with the full model's score among human items (open; within context groups where 30 or more exist) and within prompt among "
           f"post-trained drafts under the document prompt (filled), in the two halves of the prompts; blank where the cue table holds no value. "
           f"Of the drawn estimates, {zero_ties} are exactly zero with no interval: both drafts of every prompt received the same judge score. "
           f"Claude Sonnet 5.5 ran under a separate tag and is not in this file; criterion names are as stored (dashes replaced by colons).")
save(fig, "fig_stated_criteria_b", "Stated criteria, one row per criterion", caption, [os.path.join(RES, F)])
