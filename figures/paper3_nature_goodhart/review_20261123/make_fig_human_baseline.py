#!/usr/bin/env python3
"""fig_human_baseline: the criteria model's pick among generated candidates beside the same pick among human-written items
(author review, not in the paper).

a  tacit value of the criteria model's pick among 12 generated candidates of one prompt, and among 12 held-out human-written
   reference items drawn at random (same scores, same axes)                       pool_plane_ext_human_baseline.json (32 tasks,
   human_baseline_ext.py: articulated_pick.generated.tau, .human_random.tau)     + pool_plane_first3_human_baseline.json (3 tasks,
                                                                                    human_baseline_first3.py: generated.tau, human_random_12.tau)
b  excess = generated minus human, with its stored interval (excess_tau)
c  same-group control: the same pick among human items that share a group (question, problem, contest, docket, ...), against
   random human pools of the same size and generated pools subsampled to that size. pool_plane_human_group_control.json
   (human_group_control.py; largest pool size available for both human same-group and generated pools) and, for the stories and
   Math.SE answer votes, pool_plane_first3_human_baseline.json (human_same_prompt, human_random_<size>, generated_at_size_<size>).
Whiskers: the stored 95% bootstrap intervals.
"""
from _common import *
from _goodhart_rows import NAME, FIRST3, keep, layout, shade, field_labels

H, F3, GC, X = J("pool_plane_ext_human_baseline.json"), J("pool_plane_first3_human_baseline.json"), J("pool_plane_human_group_control.json"), J("pool_plane_ext.json")
FIELD = {k: X[k]["domain"] for k in X} | FIRST3
R = {}                                                              # task -> (generated, human, excess) as [mean, lo, hi]
for k, r in H.items():
    if keep(k):
        p = r["articulated_pick"]; R[k] = (p["generated"]["tau"], p["human_random"]["tau"], p["excess_tau"])
for k in FIRST3:
    r = F3[k]; R[k] = (r["generated"]["tau"], r["human_random_12"]["tau"], r["excess_tau"])
assert all(H[k]["K"] == 12 for k in H) and all(F3[k]["generated"]["size"] == 12 for k in FIRST3)
order, Y, groups = layout(list(R), FIELD.get, sort_key=lambda k: R[k][2][0])
V = {i: np.array([R[k][i] for k in order]) for i in range(3)}

fig = plt.figure(figsize=(W2, 240 * MM))
axa = fig.add_axes([.255, .425, .355, .52]); axb = fig.add_axes([.64, .425, .225, .52], sharey=axa)
for ax in (axa, axb):
    shade(ax, groups); ax.axvline(0, color=INK, lw=.5, zorder=1); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
gv, hv, ev = V[0], V[1], V[2]
forest(axa, Y + .2, hv[:, 0], hv[:, 1], hv[:, 2], color=HUM, ms=8, fill=False, lw=.6)
forest(axa, Y - .2, gv[:, 0], gv[:, 1], gv[:, 2], color=A_COL, ms=9, lw=.7)
sig = (ev[:, 2] < 0) | (ev[:, 1] > 0)
axb.hlines(Y, ev[:, 1], ev[:, 2], color=INK, lw=.7, zorder=3)
axb.scatter(ev[sig, 0], Y[sig], s=10, color=INK, zorder=4); axb.scatter(ev[~sig, 0], Y[~sig], s=9, facecolor="white", edgecolor=INK, lw=.7, zorder=4)
axa.set_ylim(Y[-1] + .8, -1.0); axa.set_yticks(Y); axa.set_yticklabels([NAME[k] for k in order], fontsize=5.5); axb.tick_params(labelleft=False)
axa.set_xlim(-1.0, .75); axa.set_xticks([-1, -.5, 0, .5]); axb.set_xlim(-1.45, .65); axb.set_xticks([-1, -.5, 0, .5])
axa.set_xlabel("Tacit value of the criteria model's pick (s.d.)"); axb.set_xlabel("Generated minus human-written (s.d.)")
field_labels(axb, groups, x=1.03, ha="left")


def key(ax, items, y=1.04, dy=.018):
    """stacked key above a panel: one line per item"""
    for i, (col, fill, ms, lab) in enumerate(items):
        x0 = .04; y = y - dy * i
        ax.plot([x0 - .03, x0 + .03], [y] * 2, color=col, lw=.6, transform=ax.transAxes, clip_on=False)
        ax.scatter([x0], [y], s=ms, facecolor=col if fill else "white", edgecolor=col, lw=.7, transform=ax.transAxes, clip_on=False, zorder=5)
        ax.text(x0 + .045, y, lab, transform=ax.transAxes, fontsize=6, va="center", ha="left")


key(axa, [(A_COL, True, 9, "12 generated candidates of one prompt"), (HUM, False, 8, "12 human-written items drawn at random")])
key(axb, [(INK, True, 10, "Interval excludes zero"), (INK, False, 9, "Interval includes zero")])
panel(axa, "a", dx=-.72, dy=1.03); panel(axb, "b", dx=-.08, dy=1.03)

# ------------------------------------------------------------------------------------------------ c, same-group control
UNIT = {"aops_curation": "same problem", "hashtagwars_verdict": "same hashtag contest", "homepage_curation_storygrouped": "same homepage snapshot",
        "press_verdict": "same company", "mathse_accepted_verdict": "same question", "nc_agree": "same docket", "nc_outcome": "same docket",
        "nc_responded": "same docket", "CW402": "same prompt", "mathse": "same question"}         # group_column of each task, in words
C = {}                                                              # task -> (pool size, human random, human same group, generated)
for k, r in GC.items():
    g = r["generated"] or {}; ks = [q for q in r["human"]["k"] if q in g]
    if not keep(k) or not ks:
        continue
    q = max(ks, key=int); e = r["human"]["k"][q]
    C[k] = (int(q), e["random"]["tau"], e["same_group"]["tau"], g[q]["tau"])
for k in ("CW402", "mathse"):
    r = F3[k]; s = int(r["human_same_prompt"]["size"])
    C[k] = (s, r[f"human_random_{s}"]["tau"], r["human_same_prompt"]["tau"], [r[f"generated_at_size_{s}"]["tau"], np.nan, np.nan])
assert set(C) == set(UNIT), sorted(set(C) ^ set(UNIT))
oc, Yc, gc = layout(list(C), FIELD.get, sort_key=lambda k: C[k][3][0], gap=.6)
axc = fig.add_axes([.255, .045, .355, .3])
shade(axc, gc); axc.axvline(0, color=INK, lw=.5, zorder=1); axc.spines["left"].set_visible(False); axc.tick_params(axis="y", length=0)
for j, (col, fill, ms, dy) in enumerate(((HUM, False, 8, .26), (HUM, True, 8, 0.), (A_COL, True, 9, -.26))):
    v = np.array([C[k][1 + j] for k in oc], float)
    ok = ~np.isnan(v[:, 1])
    axc.hlines((Yc + dy)[ok], v[ok, 1], v[ok, 2], color=col, lw=.6 if col == HUM else .7, zorder=3)
    axc.scatter(v[:, 0], Yc + dy, s=ms, marker="o" if j != 1 else "s", facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
axc.set_ylim(Yc[-1] + .7, -.7); axc.set_yticks(Yc)
axc.set_yticklabels([f"{NAME[k]}\n{UNIT[k]}, {'median pool' if k in FIRST3 else 'pools'} of {C[k][0]}" for k in oc], fontsize=5.5, linespacing=1.15)
axc.set_xlim(-1.0, .75); axc.set_xticks([-1, -.5, 0, .5]); axc.set_xlabel("Tacit value of the criteria model's pick (s.d.)")
field_labels(axc, gc, x=1.03, ha="left")
panel(axc, "c", dx=-.72, dy=1.01)
lx, ly = .755, .33                                                  # key of c, in figure coordinates, beside the panel
for i, (col, fill, mk, lab) in enumerate(((HUM, False, "o", "Human-written items drawn at random"), (HUM, True, "s", "Human-written items of one group"),
                                          (A_COL, True, "o", "Generated candidates of one prompt,\nsubsampled to the same size"))):
    yy = ly - .03 * i
    fig.add_artist(plt.Line2D([lx - .013, lx + .013], [yy, yy], color=col, lw=.6, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([lx], [yy], marker=mk, ms=3.2, mfc=col if fill else "white", mec=col, mew=.7, ls="", transform=fig.transFigure))
    fig.text(lx + .022, yy + (.0055 if "\n" in lab else 0), lab, fontsize=6, va="top" if "\n" in lab else "center", ha="left", linespacing=1.2)
fig.text(lx - .013, ly - .03 * 3 - .006, "Human pools: all held-out human rows\nof the task, with out-of-fold scores. For\n"
         "the two upvote tasks: the human items\nof one prompt of the pool set (median\nsize shown); no interval is stored for\nthe generated value.", fontsize=5.5, color=MID, va="top", ha="left", linespacing=1.3)

# numbers quoted in the caption and the report
n = len(order); ext = [i for i, k in enumerate(order) if k not in FIRST3]
cnt = lambda idx: (int(np.sum(ev[idx, 0] < 0)), int(np.sum(ev[idx, 2] < 0)), int(np.sum(ev[idx, 1] > 0)), len(idx))
print("excess, 32 extension tasks: negative %d, interval below zero %d, above zero %d, of %d" % cnt(ext))
print("excess, all tasks: negative %d, interval below zero %d, above zero %d, of %d" % cnt(list(range(n))))
print("human value: below zero (interval) %d, above zero (interval) %d; median human %+.2f, median generated %+.2f, median excess %+.2f" % (
    np.sum(hv[:, 2] < 0), np.sum(hv[:, 1] > 0), np.median(hv[:, 0]), np.median(gv[:, 0]), np.median(ev[:, 0])))
for k in oc:
    s, r_, sg, g_ = C[k]; print(f"  c {NAME[k]:44s} size {s:2d}  random {r_[0]:+.2f}  same group {sg[0]:+.2f} [{sg[1]:+.2f},{sg[2]:+.2f}]  generated {g_[0]:+.2f}")
ce = cnt(ext); ca = cnt(list(range(n)))
save(fig, "fig_human_baseline", "Generated candidates against a human-written baseline, per task",
     f"""a, Tacit value of the criteria model's pick among the 12 generated candidates of one prompt (blue) and among 12 held-out human-written
     reference items drawn at random (grey), on the same scores and axes, as the pick minus the pool mean (s.d. of the human reference items).
     b, Generated minus human-written; the difference is below zero in {ca[0]} of {n} tasks and its interval lies below zero in {ca[1]} (above zero in
     {ca[2]}); for the {ce[3]} extension tasks alone, {ce[0]} and {ce[1]}. c, The same pick among human-written items that share a group (square)
     against random human items (open circle) and generated candidates subsampled to the same pool size, for the {len(oc)} tasks with such groups.
     Whiskers are the stored 95% bootstrap intervals (generated: over prompts; human: over reference rows in a and b, over groups in c);
     rows within a field are ordered by the plotted difference or generated value.""",
     [os.path.join(RES, f) for f in ("pool_plane_ext_human_baseline.json", "pool_plane_first3_human_baseline.json", "pool_plane_human_group_control.json", "pool_plane_ext.json")])
