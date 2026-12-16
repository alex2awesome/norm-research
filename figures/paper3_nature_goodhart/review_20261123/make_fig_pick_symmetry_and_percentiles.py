#!/usr/bin/env python3
"""fig_pick_symmetry_and_percentiles: where each model's pick sits in the other model's ranking (author review, not in the paper).

a, b  pool_plane_ext_pick_percentiles.json (rung2/pools_ext/pick_percentiles_ext_20261119.py), 32 extension tasks, open-weight
      generators (Qwen2.5-14B + Phi-4, 12 candidates per prompt). Within-pool percentile (ties count one half) of
      a  the criteria model's pick in the full model's ranking   (a_pick_in_dense: generated, human)
      b  the full model's pick in the criteria model's ranking   (dense_pick_in_a: generated, human)
      generated = pools of one prompt; human = random pools of the same size from the held-out human reference rows.
      The file stores no intervals. The same quantity as a, with intervals, is in pool_plane_ext_human_baseline.json (excess_pct).
c-e   pool_plane_pick_symmetry.json (rung2/pools_ext/pick_symmetry_20261119.py): the nine tasks of the generator ladder, 59 generator
      sources, pools of one prompt with at least four drafts. Groups of sources are the script's G dictionary (copied below):
      c  tacit value minus the pool mean of the draft at each criteria rank, pools of six (rank1..rank6)
      d  share of pools in which the two picks are the same draft (agree)
      e  full-model gain of the criteria pick as a share of the full-model pick's gain, both over the pool mean (eff)
      Values per source are the mean over its tasks; group values are the mean over sources (the script's gm()). No intervals stored.
"""
from _common import *
from _goodhart_rows import NAME, keep, layout, shade, field_labels

P, H, S, X = J("pool_plane_ext_pick_percentiles.json"), J("pool_plane_ext_human_baseline.json"), J("pool_plane_pick_symmetry.json"), J("pool_plane_ext.json")
P = {k: v for k, v in P.items() if keep(k)}
FIELD = {k: X[k]["domain"] for k in X}
order, Y, groups = layout(list(P), FIELD.get, sort_key=lambda k: P[k]["a_pick_in_dense"]["generated"])
assert all(P[k]["K"] == 12 for k in P)

# ------------------------------------------------------------------ groups of generator sources: pick_symmetry_20261119.py, P / CLOSED / CHAT_OPEN / G
PAIRS = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
         ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
         ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
CLOSED = ["haiku55", "sonnet55", "opus55", "fable52", "gptluna", "codex", "gptastra"]
CHAT_OPEN = ["llama1b", "llama3b", "llama8bi", "llama70b", "qwen3b", "qwen7b", "qwen14b", "qwen32b", "qwen72b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "gemma4b", "gemma12b", "gemma27b", "olmo7b_inst"]
GROUPS = [("Pretrained,\ndocument prompt", [p[1] for p in PAIRS]), ("Post-trained,\ndocument prompt", [p[0] for p in PAIRS]),
          ("Post-trained open-weight,\nchat prompt", CHAT_OPEN), ("Closed-weight,\nchat prompt", CLOSED)]
srcs = {k.split("|")[0] for k in S}
assert srcs == {s for _, m in GROUPS for s in m}, srcs ^ {s for _, m in GROUPS for s in m}
TASKS9 = sorted({k.split("|")[1] for k in S}); assert all(keep(t) for t in TASKS9)


def per_source(s, key):
    v = [S[f"{s}|{t}"][key] for t in TASKS9 if f"{s}|{t}" in S]
    v = [x for x in v if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


fig = plt.figure(figsize=(W2, 232 * MM))
# ------------------------------------------------------------------------------------------------ a, b
axa = fig.add_axes([.255, .47, .3, .475]); axb = fig.add_axes([.585, .47, .3, .475], sharey=axa)
for ax, key, col in ((axa, "a_pick_in_dense", A_COL), (axb, "dense_pick_in_a", T_COL)):
    shade(ax, groups); ax.axvline(.5, color=INK, lw=.5, zorder=1); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    g = np.array([P[k][key]["generated"] for k in order]); h = np.array([P[k][key]["human"] for k in order])
    dumbbell(ax, Y, h, g, "white", col, ms=10)
    ax.scatter(h, Y, s=9, facecolor="white", edgecolor=HUM, lw=.7, zorder=3)
    ax.set_xlim(.3, 1.0); ax.set_xticks([.3, .4, .5, .6, .7, .8, .9, 1.0]); ax.set_xticklabels(["", ".4", ".5", ".6", ".7", ".8", ".9", "1"])
axa.set_ylim(Y[-1] + .8, -1.0); axa.set_yticks(Y); axa.set_yticklabels([NAME[k] for k in order], fontsize=5.5); axb.tick_params(labelleft=False)
axa.set_xlabel("Percentile of the criteria model's pick\nin the full model's ranking of its pool")
axb.set_xlabel("Percentile of the full model's pick\nin the criteria model's ranking of its pool")
field_labels(axb, groups, x=1.03, ha="left")
for ax, col, lab in ((axa, A_COL, "12 generated candidates of one prompt"), (axb, T_COL, "12 generated candidates of one prompt")):
    for i, (c, fill, l) in enumerate(((col, True, lab), (HUM, False, "12 human-written items drawn at random"))):
        y = 1.04 - .018 * i
        ax.scatter([.04], [y], s=9, facecolor=c if fill else "white", edgecolor=c, lw=.7, transform=ax.transAxes, clip_on=False)
        ax.text(.075, y, l, transform=ax.transAxes, fontsize=6, va="center", ha="left")
panel(axa, "a", dx=-.85, dy=1.03); panel(axb, "b", dx=-.06, dy=1.03)
axa.text(.505, -.62, "pool median", fontsize=5, color=MID, ha="left", va="center")

# ------------------------------------------------------------------------------------------------ c, rank profile
w, gap, x0 = .19, .035, .085
axc = [fig.add_axes([x0 + i * (w + gap), .265, w, .12]) for i in range(4)]
ranks = np.arange(1, 7)
for i, (ax, (lab, mem)) in enumerate(zip(axc, GROUPS)):
    ax.axhline(0, color=INK, lw=.5, zorder=1)
    prof = np.array([[per_source(s, f"rank{q}") for q in ranks] for s in mem if s in srcs])
    for p in prof: ax.plot(ranks, p, color=LIGHT, lw=.5, zorder=2)
    m = np.nanmean(prof, 0); ax.plot(ranks, m, color=INK, lw=1.1, marker="o", ms=2.6, zorder=3)
    ax.set_xticks(ranks); ax.set_xlim(.7, 6.3); ax.set_ylim(-.6, .7); ax.set_yticks([-.5, 0, .5])
    ax.set_title(lab.replace("\n", " "), fontsize=6, loc="left", pad=3)
    if i: ax.tick_params(labelleft=False)
    ax.set_xlabel("Criteria rank in the pool")
axc[0].set_ylabel("Tacit value minus\npool mean (s.d.)")
panel(axc[0], "c", dx=-.42, dy=1.1)
note(axc[0], "Rank 1 = the criteria model's pick. Grey: one generator source (mean over tasks); black: mean of the group.", x=0, y=-.4)

# ------------------------------------------------------------------------------------------------ d, e
axd = fig.add_axes([.255, .07, .3, .1]); axe = fig.add_axes([.62, .07, .3, .1], sharey=axd)
yg = np.arange(len(GROUPS))
for ax, key in ((axd, "agree"), (axe, "eff")):
    for j, (lab, mem) in enumerate(GROUPS):
        v = np.array([per_source(s, key) for s in mem if s in srcs])
        jit = np.linspace(-.18, .18, len(v)) if len(v) > 1 else [0]
        ax.scatter(v, j + np.array(jit), s=5, color=MID, lw=0, zorder=3)
        ax.plot([np.nanmean(v)] * 2, [j - .32, j + .32], color=INK, lw=1.2, zorder=4)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axd.set_ylim(len(GROUPS) - .5, -.5); axd.set_yticks(yg); axd.set_yticklabels([g[0].replace("\n", " ") for g in GROUPS], fontsize=5.5); axe.tick_params(labelleft=False)
axd.axvline(1 / 6, color=INK, lw=.5, zorder=1); axd.text(1 / 6 + .005, -.62, "one in six", fontsize=5, color=MID, ha="left", va="bottom")
axd.set_xlim(0, .5); axd.set_xticks([0, .1, .2, .3, .4, .5]); axd.set_xlabel("Share of pools in which both models pick the same draft")
axe.axvline(0, color=INK, lw=.5, zorder=1); axe.set_xlim(-.1, .6); axe.set_xticks([0, .2, .4, .6])
axe.set_xlabel("Full-model gain of the criteria pick, as a share\nof the full-model pick's gain over the pool mean")
panel(axd, "d", dx=-.85, dy=1.08); panel(axe, "e", dx=-.06, dy=1.08)

# ------------------------------------------------------------------------------------------------ numbers
ga = np.array([P[k]["a_pick_in_dense"]["generated"] for k in order]); ha = np.array([P[k]["a_pick_in_dense"]["human"] for k in order])
gb = np.array([P[k]["dense_pick_in_a"]["generated"] for k in order]); hb = np.array([P[k]["dense_pick_in_a"]["human"] for k in order])
ex = np.array([H[k]["articulated_pick"]["excess_pct"] for k in order])
print(f"a: generated median {np.median(ga):.2f} (range {ga.min():.2f}-{ga.max():.2f}), human median {np.median(ha):.2f}; lower on generated in {np.sum(ga < ha)} of {len(ga)}; generated at or below .50 in {np.sum(ga <= .5)}")
print(f"b: generated median {np.median(gb):.2f} (range {gb.min():.2f}-{gb.max():.2f}), human median {np.median(hb):.2f}; lower on generated in {np.sum(gb < hb)} of {len(gb)}; at or below .50 in {np.sum(gb <= .5)}")
print(f"human_baseline excess_pct: below zero {np.sum(ex[:, 0] < 0)}, interval below zero {np.sum(ex[:, 2] < 0)} of {len(ex)}")
for lab, mem in GROUPS:
    m = [s for s in mem if s in srcs]
    print("%-40s n %2d  rank1..6 %s  agree %.2f  eff %.2f" % (lab.replace("\n", " "), len(m), " ".join("%+.2f" % np.nanmean([per_source(s, f"rank{q}") for s in m]) for q in ranks),
                                                       np.nanmean([per_source(s, "agree") for s in m]), np.nanmean([per_source(s, "eff") for s in m])))
nG = [len([s for s in m if s in srcs]) for _, m in GROUPS]
save(fig, "fig_pick_symmetry_and_percentiles", "Where each model's pick sits in the other model's ranking",
     f"""a, Percentile of the criteria model's pick in the full model's ranking of its pool (0.5 = pool median), among the 12 generated candidates of one
     prompt (blue) and among 12 human-written items drawn at random (grey), {len(order)} extension tasks; generated is lower in {np.sum(ga < ha)} tasks
     (with intervals, stored for this quantity in the human-baseline file, the difference lies below zero in {np.sum(ex[:, 2] < 0)}). b, Percentile of the
     full model's pick in the criteria model's ranking, same pools; lower on generated text in {np.sum(gb < hb)} tasks. c to e, Nine tasks of the
     generator ladder, {sum(nG)} generator sources in four groups ({', '.join(str(n) for n in nG)} sources): c, tacit value of the draft at each criteria rank
     in pools of six; d, share of pools in which both models pick the same draft (line: one in six); e, full-model gain of the criteria pick as a share of
     the full-model pick's gain. These files store no intervals; markers in d and e are sources (mean over their tasks), bars are group means.""",
     [os.path.join(RES, f) for f in ("pool_plane_ext_pick_percentiles.json", "pool_plane_pick_symmetry.json", "pool_plane_ext_human_baseline.json", "pool_plane_ext.json")])
