"""No kind of generator avoids the loss: the tacit value of the articulated model's pick among six candidates of one prompt,
pooled over the nine tasks, (a) against model size for the open-weight families, (b) for open-weight and closed-weight groups,
(c) for 18 pretrained and post-trained pairs under one shared document prompt.

Data (read only, in RES):
  pool_plane_sizes.json                 a, b  tasks[task][generator]["tau_pick"] = [mean, 2.5%, 97.5%]; families[generator] = {line, position, label}
                                              (grouping as ../make_fig_goodhart_models.py: CLOSED, SMALL, group)
  pool_plane_ptx.json                   c     sources["<model>__doc"]["tasks"][task]["tau_pick"]; pairs from
                                              rung2/pools_ext/competence_pairs_20261119.py (T, P, NAME), read without running it
  pool_plane_poolsize_within_prompt.json      human-written line: [task]["k"]["6"]["human, random contexts (reference rows)"]["shortfall"],
                                              six human reference items of the task drawn at random, same plane and same pick
  python3 make_fig3_not_recovered.py
"""
import ast
from _style import *

S = J("pool_plane_sizes.json"); FAM = S["families"]; TID = list(S["tasks"])
X = J("pool_plane_ptx.json")["sources"]; PS = J("pool_plane_poolsize_within_prompt.json")
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
group = lambda f: ("closed" if f in CLOSED else "open") + "_" + ("small" if f in SMALL else "large")
GORDER = ["open_small", "open_large", "closed_small", "closed_large"]
GTICK = {"open_small": "Open,\n8B or less", "open_large": "Open,\n12B or more", "closed_small": "Closed,\nsmallest tier", "closed_large": "Closed,\nlarger tiers"}
rng = np.random.default_rng(20261123)
boot = lambda v, n=5000: np.percentile([rng.choice(v, len(v)).mean() for _ in range(n)], [2.5, 97.5])

# each generator: mean over the tasks it has (Llama 3 1B has no best-paper candidates: eight tasks)
GM = {f: float(np.mean([S["tasks"][t][f]["tau_pick"][0] for t in TID if f in S["tasks"][t]])) for f in FAM}
NT = {f: sum(f in S["tasks"][t] for t in TID) for f in FAM}

# pairs (c): mean over the tasks both members have
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext", "competence_pairs_20261119.py")
_d = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(open(PE).read()).body
      if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("T", "P", "NAME")}
assert sorted(_d["T"]) == sorted(TID) and len(_d["P"]) == 18
PRE, POST, NCOM = [], [], []
for post, pre in _d["P"]:
    tp, tq = X[pre]["tasks"], X[post]["tasks"]; com = [t for t in _d["T"] if t in tp and t in tq]
    PRE.append(np.mean([tp[t]["tau_pick"][0] for t in com])); POST.append(np.mean([tq[t]["tau_pick"][0] for t in com])); NCOM.append(len(com))
PRE, POST = np.array(PRE), np.array(POST); DOWN = int((POST < PRE).sum())

# human-written line: six reference items of the task drawn at random, mean over the nine tasks
HUM6 = float(np.mean([PS[t]["k"]["6"]["human, random contexts (reference rows)"]["shortfall"] for t in TID]))

fig, axes = plt.subplots(1, 3, figsize=(W2, 60 * MM), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1.05, .8]))
for ax in axes: ref(ax)

# ---- a, model size (open weights)
ax = axes[0]; lx = np.log10
ENDS = []
for ln in ("Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4"):
    fs = sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"])
    xs = lx([FAM[f]["position"] for f in fs]); ys = [GM[f] for f in fs]
    if len(fs) > 1: ax.plot(xs, ys, color=T_LIGHT, lw=.8, zorder=3)
    ax.scatter(xs, ys, s=9, marker="o", facecolor=T_LIGHT, edgecolor="white", linewidth=.3, zorder=4)
    ENDS.append((ln, xs[-1], ys[-1]))
for ln, x, y in ENDS:
    if ln == "Phi-4": ax.text(x, y - .035, ln, fontsize=5.5, ha="center", va="top")
    else: ax.text(x + .06, y, ln, fontsize=5.5, ha="left", va="center")
TK = [1, 3, 8, 32, 72]
ax.set_xticks(lx(TK)); ax.set_xticklabels([str(t) for t in TK]); ax.set_xlim(lx(.75), lx(260)); ax.spines["bottom"].set_bounds(lx(.75), lx(100))
ax.set_xlabel("Parameters (billions), open-weight models", x=.4)
ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")

# ---- b, open against closed weights
ax = axes[1]; GV = {}
for i, g in enumerate(GORDER):
    fs = [f for f in FAM if group(f) == g]; v = np.array([GM[f] for f in fs]); col = T if g.startswith("closed") else T_LIGHT
    if len(fs) >= 4: lo, hi = boot(v); unit = "generators"
    else:
        tv = np.array([np.mean([S["tasks"][t][f]["tau_pick"][0] for f in fs if f in S["tasks"][t]]) for t in TID]); lo, hi = boot(tv); unit = "tasks"
    faint(ax, i - .22 + np.linspace(-.05, .05, len(v)), v, hue=col, s=6)
    pt(ax, i + .06, v.mean(), lo, hi, hue=col, pooled=True)
    GV[g] = (float(v.mean()), float(lo), float(hi), len(fs), unit)
ax.set_xticks(range(4)); ax.set_xticklabels([GTICK[g] for g in GORDER], fontsize=5.5, linespacing=1.15); ax.set_xlim(-.6, 3.45)
ax.tick_params(axis="x", length=0, pad=3)

# ---- c, training stage (18 pairs, document prompt)
ax = axes[2]
for a, b in zip(PRE, POST): ax.plot([0, 1], [a, b], color=T_LIGHT, lw=.5, alpha=.45, zorder=2, solid_capstyle="round")
PC = {}
for x, v, nm in ((0, PRE, "pretrained"), (1, POST, "post-trained")):
    lo, hi = boot(v); pt(ax, x + (-.14 if x == 0 else .14), v.mean(), lo, hi, hue=T_LIGHT, pooled=True); PC[nm] = (float(v.mean()), float(lo), float(hi))
ax.set_xticks([0, 1]); ax.set_xticklabels(["Pretrained", "Post-trained"]); ax.set_xlim(-.4, 1.4); ax.tick_params(axis="x", length=0, pad=3)

# ---- shared
# human line (six reference items drawn at random, +0.02) not drawn: it is about zero by construction and sat on the zero line (2026-11-23)
# for ax in axes: ax.axhline(HUM6, color=HUMAN, lw=.8, ls=DOT, zorder=1.5)
axes[0].set_ylim(-.6, .08); axes[0].set_yticks([-.6, -.4, -.2, 0]); axes[0].set_yticklabels(["\u22120.6", "\u22120.4", "\u22120.2", "0"])
for ax in axes[1:]: ax.tick_params(axis="y", length=0)
for ax in axes[1:]: ax.spines["left"].set_visible(False)
legend_below(fig, [h_marker("Open-weight models", T_LIGHT), h_marker("Closed-weight models", T), h_marker("Mean, with 95% interval", T_LIGHT, pooled=True),
                   ], ncol=3, y=.02)
fig.subplots_adjust(left=.085, right=.99, top=.91, bottom=.28, wspace=.12)
pa = axes[0].get_position(); panel(axes[0], "a", dx=(.004 - pa.x0) / pa.width, dy=1.03); panel(axes[1], "b", dx=-.06, dy=1.03); panel(axes[2], "c", dx=-.06, dy=1.03)

# ---- numbers
print("a  generator means:", {FAM[f]["line"] + " " + FAM[f]["label"]: (round(GM[f], 3), NT[f]) for f in FAM if f not in CLOSED})
for ln in ("Qwen 2.5", "Llama 3", "Gemma 3"):
    fs = sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"])
    print("   %-9s slope per tenfold size %+.3f; smallest %+.3f, largest %+.3f" % (ln, np.polyfit(lx([FAM[f]["position"] for f in fs]), [GM[f] for f in fs], 1)[0], GM[fs[0]], GM[fs[-1]]))
op = [f for f in FAM if f not in CLOSED]
print("   all 13 open-weight: slope per tenfold %+.3f" % np.polyfit(lx([FAM[f]["position"] for f in op]), [GM[f] for f in op], 1)[0])
print("b ", {g: tuple(round(x, 3) if isinstance(x, float) else x for x in v) for g, v in GV.items()})
print("c ", {k: tuple(round(x, 3) for x in v) for k, v in PC.items()}, "pairs lower post-trained: %d of %d" % (DOWN, len(PRE)), "tasks in common:", NCOM)
print("human six, mean over nine tasks: %+.3f" % HUM6)

og = lambda g: "%.2f [%.2f, %.2f]" % GV[g][:3]
save(fig, "fig3_not_recovered", "No kind of generator avoids the loss: it does not shrink with model size, it is about half as large but still present in closed-weight models, and it is larger after post-training in 18 of 18 model pairs.",
     "Tacit value of the text the articulated model ranks first among the six candidates one generator wrote for one prompt, minus the mean of the six, in s.d. of each task's human reference items, "
     "averaged over nine tasks; zero means choosing by the articulated score gives up no tacit value. "
     "a, Each point is one open-weight model (13 models; Llama 3 1B has no candidates for the best-paper task and is the mean over eight tasks), against its parameter count on a log scale; lines join the models of one family. "
     f"b, Diamonds are the mean over the models of a group: open weights 8B or smaller ({og('open_small')}, six models), open weights 12B or larger ({og('open_large')}, seven), "
     f"closed weights, smallest tier ({og('closed_small')}, two), closed weights, larger tiers ({og('closed_large')}, five); small dots are single models. "
     "Intervals are 95% bootstrap intervals over models, except for the smallest closed tier, which has two models and is bootstrapped over the nine tasks. "
     f"c, 18 pairs of a pretrained model and its post-trained partner writing under one shared document prompt with the same human examples; each thin line is one pair (mean over the tasks both members have), "
     f"diamonds are the mean over pairs with a 95% bootstrap interval over pairs (pretrained {PC['pretrained'][0]:.2f}, post-trained {PC['post-trained'][0]:.2f}); the post-trained member is lower in {DOWN} of 18 pairs. "
     f"The same pick among six human reference items of the same task drawn at random gives {HUM6:+.2f} (mean over the nine tasks; not drawn).",
     [os.path.join(RES, f) for f in ("pool_plane_sizes.json", "pool_plane_ptx.json", "pool_plane_poolsize_within_prompt.json")] + [PE])
