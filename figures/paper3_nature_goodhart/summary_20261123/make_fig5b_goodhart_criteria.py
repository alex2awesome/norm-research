"""Companion to fig5: the more criteria the articulated model uses, the more tacit value its pick gives up.
The articulated model is refitted on k of its criteria drawn at random (k = 4, 8, 16, 32; three draws each; "all" = 38 to 171 criteria by task);
within each prompt it picks the best of a generator's six candidates. Same encoding as fig5.     python3 make_fig5b_goodhart_criteria.py
"""
from _style import *
L = J("pool_plane_sizes_ladder.json"); FAM = J("pool_plane_sizes.json")["families"]; G = L["generated"]; KS = L["ks"]; X = np.arange(len(KS))
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
ST = {(False, True): ("Open weights, 8B or smaller", T_LIGHT, DASH), (False, False): ("Open weights, 12B or larger", T_LIGHT, "-"),
      (True, True): ("Closed weights, smallest tier", T, DASH), (True, False): ("Closed weights, larger tiers", T, "-")}
CUR = {g: np.mean([[e[k]["tau"] for k in KS] for e in G[g].values()], 0) for g in G}
fig, ax = plt.subplots(figsize=(W1, 80 * MM)); ref(ax)
for closed in (False, True):
    for g in G:
        if (g in CLOSED) == closed: lab, col, ls = ST[(closed, g in SMALL)]; ax.plot(X, CUR[g], color=col, lw=.85, ls=ls, zorder=3 + closed)
ax.set_xticks(X); ax.set_xticklabels([k if k != "all" else "all\n(38 to 171)" for k in KS]); ax.set_xlim(-.25, len(KS) - .75); ax.set_ylim(-.62, .06); ax.set_yticks([-.6, -.4, -.2, 0])
ax.set_xlabel("# of criteria the articulated model scores with"); ax.set_ylabel("Tacit value of the articulated\nmodel's top pick (s.d.)")
legend_below(fig, [h_line(l, c, ls) for (l, c, ls) in ST.values()], ncol=2, fontsize=5.5)
fig.subplots_adjust(left=.19, right=.98, top=.97, bottom=.30)
M = np.mean(list(CUR.values()), 0); print("mean over generators by k:", dict(zip(KS, np.round(M, 3))), "| larger loss at all than at 4:", sum(c[-1] < c[0] for c in CUR.values()), "of", len(CUR), "| min", round(min(c.min() for c in CUR.values()), 2))
save(fig, "fig5b_goodhart_criteria", "The more criteria the articulated model scores with, the more tacit value its pick gives up.",
     "Tacit value of the text the articulated model ranks first among a generator's six candidates for one prompt, when the articulated model is refitted on k of its criteria drawn at random (three draws for each k; 'all' is the complete set, 38 to 171 criteria depending on the task). "
     "Each line is one of 20 generators, the mean over nine tasks; encoding as in the selection-pressure figure. The mean over generators falls from %.2f with four criteria to %.2f with all of them, and the loss is larger with all criteria than with four for %d of 20 generators. "
     "Values are in s.d. of each task's human reference items." % (M[0], M[-1], sum(c[-1] < c[0] for c in CUR.values())), ["pool_plane_sizes_ladder.json", "pool_plane_sizes.json"])
