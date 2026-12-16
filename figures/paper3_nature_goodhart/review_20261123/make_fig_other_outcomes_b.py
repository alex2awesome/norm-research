#!/usr/bin/env python3
"""fig_other_outcomes_b: external decision benchmarks scored by our task models ("route 3", a side study that the project notes keep out of
the paper for now). Author review, not in the paper.

Data: xbench.json (rung2/pools_ext/xbench_readout.py; benchmark sets in xbench.py). Each option of a benchmark item is rendered in the
item format of one of our tasks and scored by that task's criteria model and full model; a and z_d are normal scores against the task's
human reference rows, tacit part = z_d not explained by a, both = a + z_d, length = log characters (a trivial comparator).
  a  within a benchmark item: pairwise accuracy (pair truth: the favoured option scores higher) or pairwise concordance with the expert
     grade or click rate (grade, rate truth); chance .5 (scores.<score>.pairwise)
  b  paired differences over benchmark items in the same quantity: full model minus criteria model, both minus criteria model
     (paired.dense_minus_articulated.conc, paired.both_minus_articulated.conc)
Whiskers: the stored 95% bootstrap intervals over benchmark items.
"""
from _common import *
from _goodhart_rows import NAME, keep, layout, shade, field_labels

B, X = J("xbench.json"), J("pool_plane_ext.json")
B = {k: v for k, v in B.items() if keep(k) and keep(v["X"])}
BENCH = {"bench_brainbench": "BrainBench: published vs altered abstract", "bench_proofbench": "ProofBench: expert grade 0 to 7",
         "bench_proofbench_mse": "ProofBench: expert grade 0 to 7", "bench_opc": "Open Proof Corpus: human correct verdict",
         "bench_opc_mse": "Open Proof Corpus: human correct verdict", "bench_upworthy": "Upworthy headline tests: click rate",
         "bench_codejudge": "CodeJudgeBench: passes hidden tests"}
assert set(BENCH) == set(B), set(BENCH) ^ set(B)
TRUTH = {"pair": "pairwise accuracy", "grade": "concordance with grade", "rate": "concordance with click rate"}
FIELD = lambda k: X[B[k]["X"]]["domain"]
order, Y, groups = layout(list(B), FIELD, sort_key=lambda k: (B[k]["X"], k), gap=.5)
SC = [("articulated", A_COL, True, "o", "Criteria score"), ("dense", T_COL, False, "o", "Full-model score"), ("tacit_part", T_COL, True, "o", "Tacit part"),
      ("both", INK, True, "D", "Criteria + full-model score"), ("length", LIGHT, True, "s", "Text length")]
DY = np.linspace(-.32, .32, len(SC))

fig = plt.figure(figsize=(W2, 118 * MM))
axa = fig.add_axes([.31, .13, .33, .74]); axb = fig.add_axes([.685, .13, .19, .74], sharey=axa)
for ax in (axa, axb):
    shade(ax, groups); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axa.axvline(.5, color=INK, lw=.5, zorder=1); axb.axvline(0, color=INK, lw=.5, zorder=1)
for k, y in zip(order, Y):
    for (key, col, fill, mk, _), dy in zip(SC, DY):
        m, lo, hi = B[k]["scores"][key]["pairwise"][:3]
        axa.plot([lo, hi], [y + dy] * 2, color=col, lw=.6, zorder=3)
        axa.scatter([m], [y + dy], s=8 if mk != "D" else 7, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
    for (key, col, dy) in (("dense_minus_articulated", T_COL, -.14), ("both_minus_articulated", INK, .14)):
        m, lo, hi = B[k]["paired"][key]["conc"][:3]
        axb.plot([lo, hi], [y + dy] * 2, color=col, lw=.7, zorder=3); axb.scatter([m], [y + dy], s=9, marker="o" if col == T_COL else "D", color=col, zorder=4)
axa.set_ylim(Y[-1] + .65, -.65); axa.set_yticks(Y)
axa.set_yticklabels([f"{BENCH[k]}\nscored by the models of {NAME[B[k]['X']]}" for k in order], fontsize=5.5, linespacing=1.2)
axb.tick_params(labelleft=False)
axa.set_xlim(.35, .8); axa.set_xticks([.4, .5, .6, .7, .8]); axa.set_xlabel("Pairwise accuracy or concordance within\na benchmark item (chance .5)")
axb.set_xlim(-.2, .15); axb.set_xticks([-.2, -.1, 0, .1]); axb.set_xlabel("Paired difference\n(same quantity)")
field_labels(axb, groups, x=1.04, ha="left")
for i, (key, col, fill, mk, lab) in enumerate(SC):
    xk, yk = .02 + .5 * (i // 3), 1.1 - .035 * (i % 3)
    axa.scatter([xk], [yk], s=8, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=.7, transform=axa.transAxes, clip_on=False)
    axa.text(xk + .035, yk, lab, transform=axa.transAxes, fontsize=6, va="center", ha="left")
for i, (col, mk, lab) in enumerate(((T_COL, "o", "Full model minus criteria model"), (INK, "D", "Both scores minus criteria model"))):
    yk = 1.1 - .035 * i
    axb.scatter([.03], [yk], s=8, marker=mk, color=col, transform=axb.transAxes, clip_on=False)
    axb.text(.07, yk, lab, transform=axb.transAxes, fontsize=6, va="center", ha="left")
panel(axa, "a", dx=-.85, dy=1.1); panel(axb, "b", dx=-.08, dy=1.1)

for k in order:
    s = B[k]["scores"]; p = B[k]["paired"]
    print("%-22s %-14s %-6s groups %4d | crit %.3f full %.3f tacit %.3f both %.3f length %.3f | full-crit %+.3f [%+.3f,%+.3f] both-crit %+.3f [%+.3f,%+.3f]" % (
        k, B[k]["X"], B[k]["truth"], B[k]["n_groups"], *(s[q]["pairwise"][0] for q in ("articulated", "dense", "tacit_part", "both", "length")),
        *p["dense_minus_articulated"]["conc"][:3], *p["both_minus_articulated"]["conc"][:3]))
ng = [B[k]["scores"]["articulated"]["pairwise"][3] for k in order]            # benchmark items that enter the readout
save(fig, "fig_other_outcomes_b", "External decision benchmarks scored by the task models",
     f"""a, Within each benchmark item, the share of option pairs ordered as the benchmark's ground truth orders them (chance .5) by the criteria score
     (blue), the full-model score (purple, open), its tacit part (purple, filled), the sum of the two scores (black) and text length (grey), for {len(order)}
     pairings of an external benchmark with one task's models ({min(ng)} to {max(ng)} benchmark items each; for graded sets, the items whose options differ in grade). b, Paired differences over benchmark items:
     full model minus criteria model (purple) and both scores minus criteria model (black). Whiskers are the stored 95% bootstrap intervals over benchmark
     items. This is a side study that the project notes keep out of the paper for now; options are rendered in the scoring task's item format.""",
     [os.path.join(RES, "xbench.json"), os.path.join(RES, "pool_plane_ext.json")])
