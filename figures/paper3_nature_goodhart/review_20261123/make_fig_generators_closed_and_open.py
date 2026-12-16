#!/usr/bin/env python3
"""fig_generators_closed_and_open: how the criteria-matched pair result of the generator ladder depends on the matching choices
(author review, not in the paper; ../fig_goodhart_matched shows the default readout by generator and by task).

Data: pool_plane_sizes_matched*.json (rung2/pools_ext/sizes_matched.py). Same prompt (first 50 per task, nine tasks), two generators,
every cross pair of candidates whose raw criteria scores differ by at most a caliper (in s.d. of the task's generated candidates); the
first generator wins if the full model scores its text higher. Win share 0.5 = no preference. Five readouts:
  pool_plane_sizes_matched.json            caliper 0.1 s.d. (default; candidates that copy the human original are dropped by the loader)
  pool_plane_sizes_matched_cal0.05.json    caliper 0.05 s.d.
  pool_plane_sizes_matched_cal0.2.json     caliper 0.2 s.d.
  pool_plane_sizes_matched_five.json       caliper 0.1, only the five instruction conditions all generators share
  pool_plane_sizes_matched_nocopies.json   caliper 0.1, copies dropped by the script's own flag as well
  a  group against group (groups[...], lines["Claude>OpenAI"]): matched win share [mean, 2.5%, 97.5%]; tick = all pairs (default file)
  b  closed-weight over open-weight generators, by task (closed_over_open_by_task[task].matched)
Whiskers: the stored 95% bootstrap intervals over prompts within tasks.
File times (18 November): caliper files 12:20, five-condition file 14:30, no-copies file 14:49, default 14:51. The loader began to drop
copies of the human original between 14:30 and 14:51, so the caliper and five-condition files probably still contain those copies.
"""
from _common import *
from _goodhart_rows import NAME, keep, layout, shade, field_labels

VAR = [("pool_plane_sizes_matched.json", "Caliper 0.1 s.d. (default)", "o", True), ("pool_plane_sizes_matched_cal0.05.json", "Caliper 0.05 s.d.", "o", False),
       ("pool_plane_sizes_matched_cal0.2.json", "Caliper 0.2 s.d.", "s", False), ("pool_plane_sizes_matched_five.json", "Five shared instructions only", "^", False),
       ("pool_plane_sizes_matched_nocopies.json", "Copies dropped by flag as well", "D", False)]
D = [J(f) for f, *_ in VAR]
assert [d["caliper_sd"] for d in D] == [.1, .05, .2, .1, .1] and all(d["n_tasks"] == 9 for d in D)
assert all(set(d["generators"]) == set(D[0]["generators"]) for d in D)
X = J("pool_plane_ext.json")
GL = {"open_small": "open, 8B or smaller", "open_large": "open, 12B or larger", "closed_small": "closed, smallest tier", "closed_large": "closed, larger tiers"}
ROWS = [("groups", "closed_large>open_large"), ("groups", "closed_large>open_small"), ("groups", "closed_small>open_large"), ("groups", "closed_small>open_small"),
        ("groups", "closed_large>closed_small"), ("groups", "open_large>open_small"), ("lines", "Claude>OpenAI")]
lab = lambda kind, k: (lambda a, b: f"{a[0].upper() + a[1:]} over {b}")(*(GL[x] if kind == "groups" else x for x in k.split(">")))
TASKS = list(D[0]["closed_over_open_by_task"]); assert all(keep(t) for t in TASKS)
order, Yb, groups = layout(TASKS, lambda t: X[t]["domain"], gap=.5)
DY = np.linspace(-.3, .3, len(VAR))

fig = plt.figure(figsize=(W2, 150 * MM))
axa = fig.add_axes([.32, .64, .44, .27]); axb = fig.add_axes([.32, .075, .44, .45])


def row(ax, y, getter):
    for (f, l, mk, fill), dy, d in zip(VAR, DY, D):
        m, lo, hi = getter(d)[:3]
        ax.plot([lo, hi], [y + dy] * 2, color=INK, lw=.6, zorder=3)
        ax.scatter([m], [y + dy], s=8 if mk != "D" else 6.5, marker=mk, facecolor=INK if fill else "white", edgecolor=INK, lw=.6, zorder=4)


Ya = np.arange(len(ROWS))
for y, (kind, k) in zip(Ya, ROWS):
    row(axa, y, lambda d: d[kind][k])
    axa.plot([D[0][kind][k][3]] * 2, [y - .42, y + .42], color=LIGHT, lw=1.2, zorder=2)
for y, t in zip(Yb, order):
    row(axb, y, lambda d: d["closed_over_open_by_task"][t]["matched"])
    axb.plot([D[0]["closed_over_open_by_task"][t]["unmatched"]] * 2, [y - .42, y + .42], color=LIGHT, lw=1.2, zorder=2)
shade(axb, groups)
for ax in (axa, axb):
    ax.axvline(.5, color=INK, lw=.5, zorder=1); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_xlim(.35, 1.025); ax.set_xticks([.4, .5, .6, .7, .8, .9, 1.0]); ax.spines["bottom"].set_bounds(.35, 1.0)
axa.set_yticks(Ya); axa.set_yticklabels([lab(*r) for r in ROWS], fontsize=5.5); axa.set_ylim(len(ROWS) - .5, -.6)
axb.set_yticks(Yb); axb.set_yticklabels([NAME[t] for t in order], fontsize=5.5); axb.set_ylim(Yb[-1] + .6, -.6)
axa.set_xlabel("Share of pairs with equal criteria score in which the full model prefers the first group's text")
axb.set_xlabel("Share of pairs with equal criteria score in which the full model prefers the closed-weight text")
field_labels(axb, groups, x=1.02, ha="left")
for i, (f, l, mk, fill) in enumerate(VAR):
    yk = .965 - .022 * i
    fig.add_artist(plt.Line2D([.79], [yk], marker=mk, ms=3.2 if mk != "D" else 2.8, mfc=INK if fill else "white", mec=INK, mew=.6, ls="", transform=fig.transFigure))
    fig.text(.802, yk, l, fontsize=6, va="center", ha="left")
fig.add_artist(plt.Line2D([.79, .79], [.965 - .022 * 5 - .007, .965 - .022 * 5 + .007], color=LIGHT, lw=1.2, transform=fig.transFigure))
fig.text(.802, .965 - .022 * 5, "All pairs of the same prompts\n(default file)", fontsize=6, va="top", ha="left", linespacing=1.2)
panel(axa, "a", dx=-.65, dy=1.05); panel(axb, "b", dx=-.65, dy=1.03)

for (f, l, *_), d in zip(VAR, D):
    print("%-40s matched %.1f%% of cross pairs, gap %.3f s.d. | closed large>open large %.3f [%.3f,%.3f] | Claude>OpenAI %.3f | by task %s" % (
        l, 100 * d["share_of_cross_pairs_matched"], d["mean_gap_in_matched_pairs_sd"], *d["groups"]["closed_large>open_large"][:3], d["lines"]["Claude>OpenAI"][0],
        " ".join("%.2f" % d["closed_over_open_by_task"][t]["matched"][0] for t in order)))
rng_ = lambda kind, k: (min(d[kind][k][0] for d in D), max(d[kind][k][0] for d in D))
save(fig, "fig_generators_closed_and_open", "Criteria-matched generator pairs under five matching choices",
     f"""Texts written for the same prompt by two generators and given nearly the same raw criteria score: share of such pairs in which the full model
     scores the first text higher (0.5 = no preference), for five readouts: caliper 0.1 s.d. (default, filled), 0.05 s.d., 0.2 s.d., only the five
     instruction conditions all generators share, and with copies of the human original dropped by flag. a, Groups of the 20 generators against each
     other; b, closed-weight over open-weight generators per task (50 prompts each). Whiskers are the stored 95% bootstrap intervals over prompts; grey
     ticks are all pairs of the same prompts. Closed larger tiers over open 12B or larger range from {rng_('groups', 'closed_large>open_large')[0]:.2f}
     to {rng_('groups', 'closed_large>open_large')[1]:.2f} over the five readouts; by file time, the caliper and five-condition readouts were written
     before the default began dropping copies of the human original, so they probably still contain them.""",
     [os.path.join(RES, f) for f, *_ in VAR] + [os.path.join(RES, "pool_plane_ext.json")])
