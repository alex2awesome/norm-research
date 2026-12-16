"""On human-written text, the gap between the two scores used for generated text tracks the paper's Figure 1 gap.
Data (read only): human_plane_vs_fig1_gap.json (rung2/pools_ext/human_plane_vs_fig1_gap_20261122.py) and the task domains of pool_plane_ext.json;
loader as in ../review_20261123/make_fig_human_text_convergent_validity.py.
  x  Figure 1 gap = full model (VAT) AUC minus articulated model (VA) AUC, master table, human-written items
  y  AUC of the full-model score minus AUC of the articulated score on the task's held-out human-written items (the two scores the generated-text analyses use)
  python3 make_fig6_human_text_validity.py
"""
from _style import *
from scipy.stats import rankdata, spearmanr
R = J("human_plane_vs_fig1_gap.json"); GX = J("pool_plane_ext.json")
M = R["master_table_tasks"]; DOM = {t: GX[t]["domain"] for t in M if t in GX}; DOM.update({"CW402": "Fiction", "jokes": "Humor", "mathse": "Math"})   # the first three pools
assert len(M) == 28 and all(t in DOM for t in M) and all(keep(t) for t in M)
fg = np.array([R["fig1_gap"][t] for t in M]); pg = np.array([R["tasks"][t]["auc_d"] - R["tasks"][t]["auc_a"] for t in M])
FM = {k: (fg[[DOM[t] == k for t in M]].mean(), pg[[DOM[t] == k for t in M]].mean()) for k in FIELD_ORDER}
NF = {k: sum(DOM[t] == k for t in M) for k in FIELD_ORDER}
rho = R["spearman"]["plane gap, auc_d - auc_a | Figure 1 gap"]; assert abs(spearmanr(fg, pg)[0] - rho[0]) < .005
rf = float(np.corrcoef(rankdata([FM[k][0] for k in FIELD_ORDER]), rankdata([FM[k][1] for k in FIELD_ORDER]))[0, 1])
slope, icpt = np.polyfit(fg, pg, 1)

fig, ax = plt.subplots(figsize=(W1, 65 * MM)); fig.subplots_adjust(left=.165, right=.975, top=.975, bottom=.185)
ref(ax); ref(ax, vertical=True)
xl = np.array([fg.min() - .006, fg.max() + .006]); ax.plot(xl, icpt + slope * xl, color=LIGHT, lw=.5, zorder=1)
faint(ax, fg, pg, hue=HUMAN, human=True, s=7, alpha=.6)
for k in FIELD_ORDER: pt(ax, *FM[k], hue=HUMAN, human=True, pooled=True, s=20, zorder=6)
# label positions (data coordinates), placed by hand in the empty upper-left and lower-right regions; a grey leader joins label and marker
LAB = {"Math": (-.031, .082, "left"), "Coding": (-.031, -.035, "left"), "Journalism": (.006, .165, "left"), "Law & policy": (.082, -.018, "left"),
       "Humor": (.094, .040, "left"), "Academia": (.157, .078, "left"), "Fiction": (.128, .205, "left")}
for k, (lx, ly, ha) in LAB.items():
    ax.annotate(FIELD_NAME[k], FM[k], xytext=(lx, ly), textcoords="data", fontsize=6, color=INK, ha=ha, va="center", zorder=7,
                arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.4, shrinkA=1.5, shrinkB=3.2))
ax.set_xlim(-.035, .30); ax.set_ylim(-.085, .335); ax.set_xticks([0, .1, .2, .3]); ax.set_yticks([0, .1, .2, .3])
ax.set_xticklabels(["0", "0.1", "0.2", "0.3"]); ax.set_yticklabels(["0", "0.1", "0.2", "0.3"])
ax.set_xlabel("Figure 1 gap: full model minus\narticulated model (AUC)")
ax.set_ylabel("Full-model score minus articulated\nscore on held-out items (AUC)")
print(dict(spearman=rho, field_rank_correlation=round(rf, 3), ols=(round(slope, 3), round(icpt, 3)),
           field_means={FIELD_NAME[k]: (round(float(FM[k][0]), 3), round(float(FM[k][1]), 3), NF[k]) for k in FIELD_ORDER}))
save(fig, "fig6_human_text_validity",
     "On human-written text, the gap between the full-model and articulated scores used for generated text tracks the Figure 1 gap, task by task and field by field.",
     f"Each small hollow dot is one of the {len(M)} tasks of the master table, and each hollow diamond is the mean over the tasks of one field. "
     "The horizontal axis is the gap of Figure 1: the AUC of the full model minus the AUC of the articulated model for the task's recorded outcome on human-written items. "
     "The vertical axis is the same gap measured with the two scores used for generated text in this paper: the AUC of the full-model score minus the AUC of the articulated score "
     "on the task's held-out human-written items (up to 400 items for most tasks, so single tasks are noisy). "
     f"Across tasks the Spearman correlation is {rho[0]:+.2f} (95% bootstrap interval {rho[1]:+.2f} to {rho[2]:+.2f}), and the rank correlation of the seven field means is {rf:+.2f}. "
     f"The grey line is the least-squares fit through the {len(M)} tasks (slope {slope:.2f}).",
     [os.path.join(RES, "human_plane_vs_fig1_gap.json"), os.path.join(RES, "pool_plane_ext.json")])
