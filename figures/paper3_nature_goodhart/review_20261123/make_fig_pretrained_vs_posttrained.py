#!/usr/bin/env python3
"""Review figure (2026-11-23, not in the paper): pretrained against post-trained generators, 18 model pairs, nine tasks.

Data (read only):
  pool_plane_ptx.json            ptx_readout.py: per source and task, tau_pick = [mean, 2.5%, 97.5%] = tacit value of the criteria
                                 model's pick minus the pool mean of tacit value, bootstrap over pools (500 draws); sources "<model>__doc"
                                 = document-style prompt with the same human examples for both members of a pair (drafts differ by
                                 weights and sampling only); a value needs 20 pools of 4 or more drafts.
  prepost_three_versions.json    prepost_three_versions_20261120.py: post-trained minus pretrained over the 18 pairs, three versions:
                                 a_unfiltered (by_pair, mean, 95% interval over pairs), b_weak_draft_filter (pools dropped when any draft
                                 is below a threshold on criteria score or full-model score; pools_kept by stage), c_spread_controlled
                                 (coefficient of a post-trained indicator in a regression of the within-prompt slope of z_d on a on
                                 1/spread, per task; mean over tasks with a bootstrap over pairs).
The 18 pairs and the nine tasks are read from competence_pairs_20261119.py (the list the three-version script imports), without running it.
"""
import ast, os
from _common import *
from matplotlib.lines import Line2D

PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext")
_defs = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(open(os.path.join(PE, "competence_pairs_20261119.py")).read()).body
         if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("T", "P", "NAME")}
PAIRS = [(name, pre, post) for name, (post, pre) in zip(_defs["NAME"], _defs["P"])]
# readable task names and fields (as make_fig_goodhart_models.py), fields in the order of FIELDS
TASKS = [("mathse_bounty", "Math.SE bounty", "Math"), ("so_votes", "Stack Overflow votes", "Code"), ("so_accepted", "Stack Overflow accepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage placement", "Journalism"), ("bbc_mostread", "BBC most-read", "Journalism"), ("patent_outcome", "Patent granted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars staff picks", "Humor"), ("peer_bestpaper", "Best-paper award", "Peer Review"), ("reedsy_contest", "Reedsy shortlist", "Creative Writing")]
assert sorted(t for t, _, _ in TASKS) == sorted(_defs["T"])
assert [f for _, _, f in TASKS] == sorted([f for _, _, f in TASKS], key=[n for _, n in FIELDS].index)

F_PTX, F_3V = "pool_plane_ptx.json", "prepost_three_versions.json"
S = J(F_PTX)["sources"]; V3 = J(F_3V)
PRE_COL, POST_COL = T_MID, T_COL

# family groups for the light bands behind rows (first word(s) of the pair name)
fam = lambda n: " ".join(n.split()[:2]) if not n.startswith("Llama") else "Llama"
NP = len(PAIRS); Y = np.arange(NP)[::-1].astype(float)
groups, start = [], 0
for i in range(1, NP + 1):
    if i == NP or fam(PAIRS[i][0]) != fam(PAIRS[start][0]): groups.append((Y[i - 1], Y[start])); start = i

fig = plt.figure(figsize=(W2, 168 * MM))
gs_top = fig.add_gridspec(1, 10, left=.115, right=.985, top=.9, bottom=.505, wspace=.18)
OFF = .19
missing = []
for j, (t, nm, fld) in enumerate(TASKS + [("__mean__", "Mean over\nthe tasks", "")]):
    ax = fig.add_subplot(gs_top[0, j]); bands(ax, groups)
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for y, (pn, pre, post) in zip(Y, PAIRS):
        if t == "__mean__":
            tp, tq = S[pre]["tasks"], S[post]["tasks"]; com = [u for u, _, _ in TASKS if u in tp and u in tq]
            a = np.mean([tp[u]["tau_pick"][0] for u in com]); b = np.mean([tq[u]["tau_pick"][0] for u in com])
            ax.plot([a, b], [y, y], color=LIGHT, lw=.9, zorder=2)
            ax.scatter([a], [y], s=11, facecolor=PRE_COL, edgecolor="white", lw=.3, zorder=3); ax.scatter([b], [y], s=11, facecolor=POST_COL, edgecolor="white", lw=.3, zorder=4)
            if len(com) < len(TASKS): ax.text(-1.45, y, f"{len(com)} tasks", fontsize=5, color=MID, va="center", ha="left")
            continue
        ep, eq = S[pre]["tasks"].get(t), S[post]["tasks"].get(t)
        if ep is None or eq is None: missing.append((pn, nm))
        if ep and eq: ax.plot([ep["tau_pick"][0], eq["tau_pick"][0]], [y + OFF, y - OFF], color=LIGHT, lw=.6, zorder=2)
        for e, dy, col in ((ep, OFF, PRE_COL), (eq, -OFF, POST_COL)):
            if e: forest(ax, [y + dy], [e["tau_pick"][0]], [e["tau_pick"][1]], [e["tau_pick"][2]], color=col, ms=6, lw=.55)
    ax.set_xlim(-1.5, .65); ax.set_xticks([-1, 0]); ax.set_xticks([-1.5, -.5, .5], minor=True); ax.tick_params(axis="x", which="minor", length=1.5, width=.4)
    ax.set_ylim(-.7, NP - .3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_title(nm.replace(" ", "\n", 1) if t != "__mean__" else nm, fontsize=5.8, pad=3, linespacing=1.1)
    if t != "__mean__": ax.text(.5, 1.115, fld, transform=ax.transAxes, fontsize=5.3, color=MID, ha="center", va="bottom")
    if j == 0:
        ax.set_yticks(Y); ax.set_yticklabels([p[0] for p in PAIRS], fontsize=5.8); ax.tick_params(axis="y", length=0, pad=2)
        panel(ax, "a", dx=-1.05, dy=1.115)
    if j == 9:
        for sp in ("bottom",): ax.spines[sp].set_color(INK)
TA = fig.axes; x0, x1 = TA[0].get_position().x0, TA[-1].get_position().x1; yb = TA[0].get_position().y0
fig.text((x0 + x1) / 2, yb - .032, "Tacit value of the criteria model's pick, relative to the mean of its pool (s.d. of human items)", fontsize=6.2, ha="center", va="top")
fig.text(x0, yb - .056, "Each row is one model pair; both members wrote under the same document prompt with the same human examples. Left of zero: the criteria model's pick\n"
         "has less tacit value than the average draft of its prompt.", fontsize=5.5, color=MID, ha="left", va="top")
# direct labels for the two stages, above the first panel
ax0 = fig.axes[0]
ax0.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, mfc=PRE_COL, mec="white", mew=.3, label="Pretrained"),
                    Line2D([], [], ls="", marker="o", ms=3.2, mfc=POST_COL, mec="white", mew=.3, label="Post-trained")],
           loc="lower left", bbox_to_anchor=(-1.08, 1.0), ncol=1, fontsize=5.6, handletextpad=.2, borderaxespad=0, labelspacing=.25, frameon=False)

# ------------------------------------------------------------------------------------------------ bottom: the three versions
gs_bot = fig.add_gridspec(2, 2, left=.115, right=.985, top=.355, bottom=.075, width_ratios=[1.55, 1], height_ratios=[1.55, 1], wspace=.62, hspace=.22)
axb = fig.add_subplot(gs_bot[0, 0]); axc = fig.add_subplot(gs_bot[1, 0], sharex=axb); axd = fig.add_subplot(gs_bot[:, 1])
A, B = V3["a_unfiltered"], [e for e in V3["b_weak_draft_filter"] if "mean" in e]
X = np.arange(len(B) + 1); lab = ["No filter"] + [("%.2f" % e["threshold"]).replace("-", "\u2212") for e in B]
est = [A["mean"]] + [e["mean"] for e in B]; lo = [A["low"]] + [e["low"] for e in B]; hi = [A["high"]] + [e["high"] for e in B]
cnt = [(A["lower_in"], A["pairs"])] + [(e["lower_in"], e["pairs"]) for e in B]
axb.axhline(0, color=INK, lw=.5, zorder=1)
bp = np.array([v for v in A["by_pair"].values() if v is not None])
axb.scatter(np.full(len(bp), -.36), bp, s=4, facecolor=LIGHT, edgecolor="none", zorder=2)
axb.vlines(X, lo, hi, color=INK, lw=.7, zorder=3); axb.scatter(X, est, s=14, facecolor=INK, edgecolor="white", lw=.4, zorder=4)
for x, (k, n) in zip(X, cnt): axb.text(x, .205, f"{k}/{n}", fontsize=5, color=MID, ha="center", va="bottom")
axb.set_ylabel("Post-trained minus pretrained,\ntacit value of the pick (s.d.)", fontsize=6.2); axb.set_ylim(-.31, .24); axb.set_yticks([-.3, -.2, -.1, 0, .1, .2])
plt.setp(axb.get_xticklabels(), visible=False)
note(axb, "Top row: pairs with a lower post-trained value / pairs with a value. Grey dots: the 18 pairs, no filter.", x=.0, y=1.17)
for st, col in (("pretrained", PRE_COL), ("post-trained", POST_COL)):
    k = [1.0] + [e["pools_kept"][st] for e in B]
    axc.plot(X, k, color=col, lw=1.0, marker="o", ms=2.4, mec="white", mew=.3, zorder=3)
    axc.text(X[4] + (.12 if st == "post-trained" else -.12), k[4] + (.07 if st == "post-trained" else -.07), st.capitalize(), fontsize=5.5, va="bottom" if st == "post-trained" else "top", ha="left" if st == "post-trained" else "right")
axc.set_ylim(0, 1.05); axc.set_yticks([0, .5, 1]); axc.set_ylabel("Share of pools\nkept", fontsize=6.2)
axc.set_xticks(X); axc.set_xticklabels(lab, fontsize=5.5); axc.set_xlim(-.6, X[-1] + .4)
axc.set_xlabel("Pools dropped when any draft scores below this value on either model (s.d.)", fontsize=6.2)
panel(axb, "b", dx=-.2, dy=1.14); panel(axc, "c", dx=-.2, dy=1.0)

C = V3["c_spread_controlled"]; tid = [t for t, _, _ in TASKS]
yy = np.arange(len(TASKS))[::-1] + 1.6
axd.axvline(0, color=INK, lw=.5, zorder=1)
axd.scatter([C["by_task"][t] for t in tid], yy, s=9, facecolor=MID, edgecolor="white", lw=.3, zorder=3)
forest(axd, [0], [C["post_trained_coefficient"]], [C["low"]], [C["high"]], color=INK, ms=16)
axd.set_yticks(list(yy) + [0]); axd.set_yticklabels([n for _, n, _ in TASKS] + ["Mean over tasks"], fontsize=5.8); axd.tick_params(axis="y", length=0)
axd.set_ylim(-.8, yy[0] + .7); axd.set_xlim(-.6, .15); axd.set_xticks([-.6, -.4, -.2, 0])
axd.set_xlabel("Post-trained coefficient on the within-prompt\nslope of full-model score on criteria score", fontsize=6.2)
note(axd, "Regression per task over the 36 sources, controlling for\nthe within-prompt spread of the criteria score.", x=-.0, y=1.1)
panel(axd, "d", dx=-.82, dy=1.1)

cap_missing = "; ".join(f"{p} has no value for {n}" for p, n in missing)
k = B[[e["threshold"] for e in B].index(-1.0)]
caption = (f"a, Tacit value of the criteria model's pick among the drafts of one prompt (up to six), minus the prompt's mean, in s.d. of held-out human items, for 18 pretrained and "
           f"post-trained model pairs writing under the same document prompt on nine tasks; whiskers are 95% bootstrap intervals over pools ({cap_missing}); the last column is the "
           f"mean over the tasks both members have. "
           f"b, Post-trained minus pretrained, mean over the 18 pairs with a 95% bootstrap interval over pairs, without a filter and after dropping every pool that holds a draft "
           f"below the threshold on either score; c, the share of pools each stage keeps (at -1.0: pretrained {k['pools_kept']['pretrained']:.2f}, post-trained "
           f"{k['pools_kept']['post-trained']:.2f}). "
           f"The filter drops pretrained pools more often than post-trained pools at every threshold and conditions on the two outcome scores, so it is shown as a curve. "
           f"d, Coefficient of a post-trained indicator on the within-prompt slope of full-model score on criteria score, controlling for the spread of the criteria score, "
           f"by task and as the mean over tasks with a 95% bootstrap interval over pairs; b needs five pools per task and model and a needs 20, so for Llama 3.2 3B the task sets differ.")
save(fig, "fig_pretrained_vs_posttrained", "Pretrained against post-trained generators", caption, [os.path.join(RES, F_PTX), os.path.join(RES, F_3V)])
