#!/usr/bin/env python3
"""For author review (not in the paper): on HUMAN-written held-out items, does the preference-plane measure of the gap agree with Figure 1's gap?
Data: results/goodhart_v2/human_plane_vs_fig1_gap.json (rung2/pools_ext/human_plane_vs_fig1_gap_20261122.py), domains from pool_plane_ext.json."""
from _common import *
from scipy.stats import rankdata
R = J("human_plane_vs_fig1_gap.json"); GX = J("pool_plane_ext.json")
DOM = {t: GX[t]["domain"] for t in R["master_table_tasks"] if t in GX}; DOM.update({"CW402": "Fiction", "jokes": "Humor", "mathse": "Math"})     # the first three pools
M = R["master_table_tasks"]; assert len(M) == 28 and all(t in DOM for t in M)
fg = np.array([R["fig1_gap"][t] for t in M]); pg = np.array([R["tasks"][t]["auc_d"] - R["tasks"][t]["auc_a"] for t in M])
NAME = {"chandra_cw_v2": "Comment removal,\nwriting communities", "peer_revealed": "Citation percentile", "mathse_accepted_verdict": "Math.SE accepted answer", "kindle_scout": "Kindle Scout selection", "code_v3": "Pull request merged"}
OFF = {"chandra_cw_v2": (-5, 0, "right"), "peer_revealed": (5, -1, "left"), "kindle_scout": (5, 0, "left"), "code_v3": (5, 0, "left")}
fig = plt.figure(figsize=(W2, 84 * MM)); gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.15], left=.085, right=.985, top=.86, bottom=.2, wspace=.5)
# a: one point per task
ax = fig.add_subplot(gs[0]); lim = (-.09, .34)
ax.plot(lim, lim, color=LIGHT, lw=.5, ls=(0, (4, 3)), zorder=1); ax.axhline(0, color=RULE, lw=.5, zorder=1); ax.axvline(0, color=RULE, lw=.5, zorder=1)
ax.scatter(fg, pg, s=16, facecolor=T_COL, edgecolor="white", lw=.4, zorder=3)
for t, (dx, dy, ha) in OFF.items():
    i = M.index(t); ax.annotate(NAME[t], (fg[i], pg[i]), xytext=(dx, dy), textcoords="offset points", fontsize=5.3, color=MID, ha=ha, va="center", linespacing=1.15)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([0, .1, .2, .3]); ax.set_yticks([0, .1, .2, .3]); ax.set_aspect("equal"); ax.set_anchor("W")
ax.set_xlabel("Figure 1 gap: full model AUC minus\ncriteria model AUC (master table)"); ax.set_ylabel("Preference-plane gap on human-written items:\nfull-model score AUC minus criteria score AUC")
s = R["spearman"]["plane gap, auc_d - auc_a | Figure 1 gap"]
ax.set_title(f"Spearman \u03c1 = {s[0]:+.2f} (95% interval {s[1]:+.2f} to {s[2]:+.2f}), {s[4]} tasks", fontsize=6, loc="left", pad=5)
i = M.index("mathse_accepted_verdict"); ax.annotate(NAME["mathse_accepted_verdict"], (fg[i], pg[i]), xytext=(-.078, .225), fontsize=5.3, color=MID, ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.5, shrinkA=1, shrinkB=3))
ax.text(.325, .29, "equal", fontsize=5.5, color=MID, rotation=45, ha="right", va="bottom")
# b: field means, order of Figure 1
ax = fig.add_subplot(gs[1]); y = np.arange(len(FIELDS))[::-1]; tr = ax.transAxes
fa = np.array([fg[[DOM[t] == k for t in M]].mean() for k, _ in FIELDS]); pa = np.array([pg[[DOM[t] == k for t in M]].mean() for k, _ in FIELDS])
dumbbell(ax, y, fa, pa, INK, T_COL, ms=18); ax.set_yticks(y); ax.set_yticklabels([n for _, n in FIELDS]); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, .17); ax.set_xticks([0, .05, .10, .15]); ax.set_ylim(-.7, len(FIELDS) - .3); ax.spines["left"].set_visible(False)
ax.set_xlabel("Mean gap over the field's tasks (AUC)")
ax.scatter([.02, .50], [1.045, 1.045], s=18, facecolor=[INK, T_COL], edgecolor="white", lw=.4, zorder=5, transform=tr, clip_on=False)
ax.text(.06, 1.045, "Figure 1 gap", fontsize=6, va="center", transform=tr); ax.text(.54, 1.045, "Plane gap (human items)", fontsize=6, va="center", transform=tr)
rf = float(np.corrcoef(rankdata(fa), rankdata(pa))[0, 1]); note(ax, f"Rank correlation of the seven field means: {rf:+.2f}", x=0, y=-.2)
# c: four ways of reading the plane, each against the Figure 1 gap
ax = fig.add_subplot(gs[2])
ROWS = [("plane gap, auc_d - auc_a | Figure 1 gap", "Full-model score AUC minus criteria score AUC"), ("gain from adding the full-model score to the criteria score | Figure 1 gap", "AUC gained by adding the full-model score\nto the criteria score"),
        ("tacit value's own outcome AUC minus .5 | Figure 1 gap", "AUC of the tacit value alone, minus 0.5"), ("share of the full model's score not expressed, 1 - r^2 | Figure 1 gap", "Share of the full-model score not explained\nby the criteria score")]
yy = np.arange(len(ROWS))[::-1]; S = [R["spearman"][k] for k, _ in ROWS]
ax.axvline(0, color=INK, lw=.5, zorder=1); forest(ax, yy, [v[0] for v in S], [v[1] for v in S], [v[2] for v in S], color=T_COL, ms=18)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
for yv, (_, l) in zip(yy, ROWS): ax.text(-.38, yv + .17, l, fontsize=5.6, va="bottom", ha="left", linespacing=1.15)
ax.set_xlim(-.4, 1.0); ax.set_xticks([-.4, 0, .4, .8]); ax.set_ylim(-.6, len(ROWS) - .05); ax.set_xlabel("Spearman ρ with the Figure 1 gap\nacross 28 tasks (95% interval)")
fig.canvas.draw()
for letter, a in zip("abc", fig.axes): fig.text(a.get_position().x0 - (.07 if letter == "a" else .012), .93, letter, fontsize=8, fontweight="bold", va="bottom", ha="left")
out = dict(tasks=len(M), spearman=s, field_means={n: (round(float(a), 3), round(float(b), 3)) for (_, n), a, b in zip(FIELDS, fa, pa)}, field_rank_correlation=round(rf, 2), measures={l.replace("\n", " "): v for (_, l), v in zip(ROWS, S)})
print(json.dumps(out))
save(fig, "fig_human_text_convergent_validity", "Human-written items: the preference-plane gap against Figure 1's gap",
     """a, One point per task (28 tasks of the master table): the gap of Figure 1 (full model AUC minus criteria model AUC) against the gap measured on the preference plane
     for held-out human-written items (AUC of the full-model score minus AUC of the criteria score, both for the task's recorded outcome); the dashed line marks equality.
     b, Means of the two gaps over the tasks of each field, in the field order of Figure 1. c, Spearman correlation across the 28 tasks between the Figure 1 gap and four
     readings of the plane, with 95% bootstrap intervals; the share of the full-model score not explained by the criteria score does not track the Figure 1 gap.
     The plane uses up to 400 reference rows per task for most tasks, so single-task values are noisy.""",
     [os.path.join(RES, "human_plane_vs_fig1_gap.json"), os.path.join(RES, "pool_plane_ext.json")])
