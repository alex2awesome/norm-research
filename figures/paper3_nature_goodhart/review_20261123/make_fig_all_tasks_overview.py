#!/usr/bin/env python3
"""fig_all_tasks_overview: every task with generated pools at once (author review, not in the paper).

For each of the 35 tasks: the criteria model's pick and the full model's pick among the 12 generated candidates of one
prompt (open-weight generators Qwen2.5-14B and Phi-4, six candidates each), each relative to the mean of its pool, in s.d. of
the task's human-written reference items.
  a  tacit value of each pick (tau = full-model score not explained by the criteria score)
  b  criteria score of each pick (a)
Whiskers: the 95% bootstrap intervals stored with each value (over prompts; over the 8 contests for #HashtagWars).
Data: pool_plane_ext.json (32 tasks, generator set "open"; rung2/pools_ext/readout_ext.py) and pool_plane_genonly.json
(the first three pools, "gen_only"; rung2/goodhart_v2_pools_genonly.py).
"""
from _common import *
from _goodhart_rows import NAME, FIRST3, keep, layout, shade, field_labels

X, G = J("pool_plane_ext.json"), J("pool_plane_genonly.json")
E = {k: r["open"] for k, r in X.items() if keep(k) and "open" in r}
E.update({k: G[k]["gen_only"] for k in FIRST3})
FIELD = {k: X[k]["domain"] for k in X} | FIRST3
order, Y, groups = layout(list(E), FIELD.get, sort_key=lambda k: E[k]["VA_pick"]["tau"]["mean"])
g = lambda k, m, q: (E[k][m][q]["mean"], *E[k][m][q]["ci"])
OFF = .2

fig = plt.figure(figsize=(W2, 150 * MM))
axa = fig.add_axes([.255, .085, .335, .855]); axb = fig.add_axes([.615, .085, .255, .855], sharey=axa)
for ax, q, lim, ticks in ((axa, "tau", (-1.0, 1.85), [-1, -.5, 0, .5, 1, 1.5]), (axb, "a", (-.5, 1.9), [-.5, 0, .5, 1, 1.5])):
    shade(ax, groups); ax.axvline(0, color=INK, lw=.5, zorder=1)
    for m, col, dy in (("VA_pick", A_COL, -OFF), ("dense_pick", T_COL, OFF)):
        v = np.array([g(k, m, q) for k in order])
        forest(ax, Y + dy, v[:, 0], v[:, 1], v[:, 2], color=col, ms=9, lw=.6)
    ax.set_xlim(*lim); ax.set_xticks(ticks); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axa.set_ylim(Y[-1] + .8, -1.0)
axa.set_yticks(Y); axa.set_yticklabels([NAME[k] for k in order], fontsize=5.5)
axb.tick_params(labelleft=False)
axa.set_xlabel("Tacit value of the pick (s.d.)"); axb.set_xlabel("Criteria score of the pick (s.d.)")
field_labels(axb, groups, x=1.03, ha="left")
# direct key above panel a
for i, (col, lab) in enumerate(((A_COL, "Criteria model's pick"), (T_COL, "Full model's pick"))):
    x0 = .02 + .42 * i
    axa.scatter([x0], [1.022], s=9, color=col, transform=axa.transAxes, clip_on=False)
    axa.plot([x0 - .03, x0 + .03], [1.022] * 2, color=col, lw=.6, transform=axa.transAxes, clip_on=False)
    axa.text(x0 + .045, 1.022, lab, transform=axa.transAxes, fontsize=6, va="center", ha="left")
panel(axa, "a", dx=-.72, dy=1.04); panel(axb, "b", dx=-.07, dy=1.04)
axb.text(.0, 1.022, "Both panels: the pick minus the mean of its pool\nof 12 generated candidates.", transform=axb.transAxes, fontsize=5.5, color=MID, va="center", ha="left", linespacing=1.25)

# numbers quoted in the caption and the report
va = np.array([g(k, "VA_pick", "tau") for k in order]); dn = np.array([g(k, "dense_pick", "tau") for k in order])
vaa = np.array([g(k, "VA_pick", "a") for k in order]); dna = np.array([g(k, "dense_pick", "a") for k in order])
pools = [E[k]["n_pools"] for k in order]
WN, WNS = J("pool_plane_ext_no_hightemp.json")["cw_wigleaf_curation"]["tau"], J("pool_plane_ext_no_hightemp.json")["cw_wigleaf_curation"]["size"]
print(f"{len(order)} tasks; pools per task {min(pools)}-{max(pools)}; pool size {sorted(set(E[k]['size'] for k in order))}")
print(f"criteria pick tau: negative {np.sum(va[:, 0] < 0)}, interval below zero {np.sum(va[:, 2] < 0)}, above zero {np.sum(va[:, 1] > 0)}; median {np.median(va[:, 0]):+.2f}, mean {va[:, 0].mean():+.2f}")
print(f"full-model pick tau: positive {np.sum(dn[:, 0] > 0)}, interval above zero {np.sum(dn[:, 1] > 0)}; median {np.median(dn[:, 0]):+.2f}")
print(f"criteria score: criteria pick median {np.median(vaa[:, 0]):+.2f}; full-model pick median {np.median(dna[:, 0]):+.2f}, interval above zero {np.sum(dna[:, 1] > 0)}, below zero {np.sum(dna[:, 2] < 0)}")
for k, a, b in zip(order, va, dn):
    print(f"  {NAME[k]:46s} criteria pick tau {a[0]:+.2f} [{a[1]:+.2f},{a[2]:+.2f}]  full pick tau {b[0]:+.2f}")

save(fig, "fig_all_tasks_overview", "All 35 tasks: tacit value and criteria score of each model's pick among generated candidates",
     f"""a, Tacit value (full-model score not explained by the criteria score) of the criteria model's pick (blue) and of the full model's pick (purple)
     among the 12 generated candidates of one prompt (Qwen2.5-14B and Phi-4, six each), as the pick minus the pool mean, in s.d. of the task's
     human-written reference items. b, Criteria score of the same picks on the same scale. Whiskers are 95% bootstrap intervals over prompts
     ({min(pools)} to {max(pools)} prompts per task; over the 8 contests for #HashtagWars). {len(order)} tasks in seven fields, ordered within a field
     by the tacit value of the criteria pick; the criteria pick's value is below zero in {np.sum(va[:, 0] < 0)} tasks, with the interval below zero in
     {np.sum(va[:, 2] < 0)}. Without its temperature-1.3 candidates, Wigleaf Top 50 gives {WN[0]:+.2f} [{WN[1]:+.2f}, {WN[2]:+.2f}] (pools of
     {WNS:g}); no human-text baseline is subtracted here (see fig_human_baseline).""",
     [os.path.join(RES, "pool_plane_ext.json"), os.path.join(RES, "pool_plane_genonly.json"), os.path.join(RES, "pool_plane_ext_no_hightemp.json")])
