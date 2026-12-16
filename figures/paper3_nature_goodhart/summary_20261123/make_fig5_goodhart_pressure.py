"""Selection pressure: the more candidates the articulated model picks from, the more tacit value its pick gives up.
Carried over from ../fig_goodhart_pressure_models_v2 (2026-11-23: v2 kept, in v1's purple). Same data and geometry; colours follow _style.py:
dark purple = closed-weight generators, light purple = open-weight generators, dashed = smallest tier, dotted ink = human-written items.
  python3 make_fig5_goodhart_pressure.py
"""
from _style import *
P = J("pool_plane_sizes_pressure.json"); FAM = P["families"]
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
G = {(False, True): ("Open weights, 8B or smaller", T_LIGHT, DASH), (False, False): ("Open weights, 12B or larger", T_LIGHT, "-"),
     (True, True): ("Closed weights, smallest tier", T, DASH), (True, False): ("Closed weights, larger tiers", T, "-")}
KEEP = P["ns"].index(64) + 1; X = np.arange(KEEP); NN = [str(n) for n in P["ns"][:KEEP]]      # beyond 64 a pick rests on fewer than five of a generator's ~300 texts per task
CUR = {f: np.mean([e["tau"] for e in P["generated"][f].values()], 0)[:KEEP] for f in FAM}       # each generator: mean over its tasks
HUM = np.mean([np.array(v["tau"]) for v in P["human"].values()], 0)[:KEEP]
fig, ax = plt.subplots(figsize=(W1, 80 * MM)); ref(ax)
for closed in (False, True):                                                                    # open first, closed on top
    for f in FAM:
        if (f in CLOSED) == closed:
            lab, col, ls = G[(closed, f in SMALL)]; ax.plot(X, CUR[f], color=col, lw=.85, ls=ls, zorder=3 + closed)
ax.plot(X, HUM, color=HUMAN, lw=1.0, ls=DOT, zorder=6)
ax.set_xticks(X); ax.set_xticklabels(NN); ax.set_xlim(-.25, KEEP - .75); ax.set_ylim(-1.0, .1); ax.set_yticks([-1, -.5, 0])
ax.set_xlabel("# of candidate texts the articulated model picks from"); ax.set_ylabel("Tacit value of the articulated\nmodel's top pick (s.d.)")
legend_below(fig, [h_line(l, c, ls) for (l, c, ls) in G.values()] + [h_line("Human-written items", HUMAN, DOT, 1.0)], ncol=2, fontsize=5.5)
fig.subplots_adjust(left=.19, right=.98, top=.97, bottom=.30)
grp = {G[k][0]: np.mean([CUR[f] for f in FAM if ((f in CLOSED), (f in SMALL)) == k], 0) for k in G}
print({k: [round(float(v[0]), 2), round(float(v[-1]), 2)] for k, v in grp.items()}, "human", round(float(HUM[0]), 2), round(float(HUM[-1]), 2), "generators", len(FAM), "below zero at 64:", sum(CUR[f][-1] < 0 for f in FAM))
save(fig, "fig5_goodhart_pressure", "The harder the articulated model selects, the more tacit value its pick gives up.",
     "Tacit value of the text the articulated model ranks first among n candidates of one prompt, against n, for 20 generators (each line is one generator, the mean over nine tasks) and for human-written items of the same nine tasks (dotted). "
     "Dark purple lines are closed-weight generators, light purple lines are open-weight generators; dashed lines are the smallest tier of a model line. Values are in s.d. of each task's human reference items; zero means the pick gives up nothing. "
     "The axis ends at 64 because a pick among more candidates rests on fewer than five of a generator's roughly 300 texts per task.",
     ["pool_plane_sizes_pressure.json"])
