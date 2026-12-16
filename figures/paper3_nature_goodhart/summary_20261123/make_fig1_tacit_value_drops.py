"""The articulated model's pick loses tacit value on generated text in every field, far less on human-written text.
Data: pool_plane_ext_human_baseline.json (32 tasks: articulated_pick.generated.tau, .human_random.tau, .excess_tau) and
pool_plane_first3_human_baseline.json (3 tasks: generated.tau, human_random_12.tau, excess_tau); fields from pool_plane_ext.json (domain)
and, for the first three tasks, the FIRST3 map of ../review_20261123/_goodhart_rows.py. Pools of 12 texts in every task.
Field and pooled intervals: 95% bootstrap over the tasks (fields with at least three tasks).
  python3 make_fig1_tacit_value_drops.py
"""
from _style import *

H, F3, X = J("pool_plane_ext_human_baseline.json"), J("pool_plane_first3_human_baseline.json"), J("pool_plane_ext.json")
FIRST3 = {"CW402": "Fiction", "jokes": "Humor", "mathse": "Math"}            # ../review_20261123/_goodhart_rows.py
FIELD = {k: X[k]["domain"] for k in X} | FIRST3
R = {}                                                                         # task -> (human pick tau, generated pick tau, excess [est, lo, hi])
for k, r in H.items():
    if keep(k):
        p = r["articulated_pick"]; R[k] = (p["human_random"]["tau"][0], p["generated"]["tau"][0], p["excess_tau"])
for k in FIRST3:
    r = F3[k]; R[k] = (r["human_random_12"]["tau"][0], r["generated"]["tau"][0], r["excess_tau"])
assert all(H[k]["K"] == 12 for k in H) and all(F3[k]["generated"]["size"] == 12 for k in FIRST3)
assert len(R) == 35 and all(FIELD[k] in FIELD_ORDER for k in R)

rng = np.random.default_rng(20261123); NB = 10000


def boot(v):
    """mean and 95% bootstrap interval over tasks"""
    v = np.asarray(v, float); m = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


hum = lambda ks: [R[k][0] for k in ks]; gen = lambda ks: [R[k][1] for k in ks]
groups = [(FIELD_NAME[f], [k for k in R if FIELD[k] == f]) for f in FIELD_ORDER] + [("All tasks", list(R))]
xs = list(range(len(FIELD_ORDER))) + [len(FIELD_ORDER) + .6]
OFF, JIT = .17, .07

fig, ax = plt.subplots(figsize=(W1, 62 * MM)); ref(ax)
jit = np.random.default_rng(7)
rows = []
for x, (lab, ks) in zip(xs, groups):
    pooled = lab == "All tasks"
    h, g = boot(hum(ks)), boot(gen(ks))
    if not pooled and len(ks) < 3: h, g = (h[0], None, None), (g[0], None, None)
    faint(ax, x - OFF + jit.uniform(-JIT, JIT, len(ks)), hum(ks), hue=HUMAN, human=True, s=4, alpha=.35)
    faint(ax, x + OFF + jit.uniform(-JIT, JIT, len(ks)), gen(ks), hue=T, s=4, alpha=.3)
    ax.plot([x - OFF, x + OFF], [h[0], g[0]], color=LIGHT, lw=.6, zorder=3)
    pt(ax, x - OFF, *h, hue=HUMAN, human=True, pooled=pooled, s=16, zorder=6)
    pt(ax, x + OFF, *g, hue=T, pooled=pooled, s=16, zorder=6)
    rows.append((lab, len(ks), h, g, sum(R[k][1] < R[k][0] for k in ks)))
ax.set_xticks(xs); ax.set_xticklabels([l for l, _ in groups], rotation=35, ha="right", rotation_mode="anchor")
ax.tick_params(axis="x", length=0, pad=2)
ax.set_xlim(-.5, xs[-1] + .45)
allv = np.r_[[v for k in R for v in R[k][:2]]]
YL = (-.9, .5); ax.set_ylim(*YL); ax.set_yticks([-.8, -.4, 0, .4]); ax.set_yticklabels(["\N{MINUS SIGN}0.8", "\N{MINUS SIGN}0.4", "0", "0.4"])
assert allv.min() > YL[0] + .03 and allv.max() < YL[1] - .03, (allv.min(), allv.max())
ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")
legend_below(fig, [h_marker("picked among 12 human-written texts", HUMAN, human=True), h_marker("picked among 12 generated texts", T)], ncol=2, y=.015)
fig.subplots_adjust(left=.165, right=.985, top=.97, bottom=.29)

for lab, n, h, g, below in rows:
    print(f"{lab:17s} tasks {n:2d}  human {h[0]:+.3f}" + (f" [{h[1]:+.3f},{h[2]:+.3f}]" if h[1] is not None else "") +
          f"  generated {g[0]:+.3f}" + (f" [{g[1]:+.3f},{g[2]:+.3f}]" if g[1] is not None else "") + f"  generated below human in {below}")
ex = np.array([R[k][2] for k in R])
nbelow = int(sum(R[k][1] < R[k][0] for k in R)); nexcl = int(np.sum(ex[:, 2] < 0)); nabove = int(np.sum(ex[:, 1] > 0))
print(f"generated pick below human pick in {nbelow} of {len(R)} tasks; excess interval below zero in {nexcl}, above zero in {nabove}")
print(f"tasks with generated pick below zero: {sum(R[k][1] < 0 for k in R)}; human pick below zero: {sum(R[k][0] < 0 for k in R)}")
hA, gA = rows[-1][2], rows[-1][3]
nf = len(FIELD_ORDER)
save(fig, "fig1_tacit_value_drops",
     "The articulated model's pick among generated texts loses tacit value in every field; its pick among human-written texts loses far less.",
     f"Tacit value of the text the articulated model ranks first among 12 texts, in s.d. of each task's human reference items, for {len(R)} tasks in {nf} fields. "
     f"Filled purple markers show the pick among the 12 generated texts of one prompt. Hollow grey markers show the pick among 12 human-written reference items drawn at random. "
     f"Circles are the mean over the tasks of a field, diamonds the mean over all tasks, and small faint dots are single tasks. "
     f"Over all tasks the pick among generated texts has a tacit value of {gA[0]:.2f} (95% interval {gA[1]:.2f} to {gA[2]:.2f}) and the pick among human-written texts {hA[0]:.2f} ({hA[1]:.2f} to {hA[2]:.2f}). "
     f"The generated pick lies below the human-written pick in {nbelow} of {len(R)} tasks, and the interval of the difference lies below zero in {nexcl}. "
     f"Intervals are 95% bootstrap intervals over the tasks. Zero means the pick gives up no tacit value.",
     ["pool_plane_ext_human_baseline.json", "pool_plane_first3_human_baseline.json", "pool_plane_ext.json"])
