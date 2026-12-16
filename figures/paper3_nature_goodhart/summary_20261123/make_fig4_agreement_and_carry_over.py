"""a  Where each model's pick sits in the other model's ranking of the same 12 texts, for human-written and generated texts.
   pool_plane_ext_pick_percentiles.json (32 tasks): a_pick_in_dense (the articulated model's pick, percentile in the full model's
   ranking) and dense_pick_in_a (the full model's pick, percentile in the articulated model's ranking), each .generated and .human;
   percentile within the pool, ties count one half, 1 = top. Pooled: mean over tasks, 95% bootstrap interval over tasks.
b  Carry-over to outcomes the models were not fitted to: pairwise accuracy of the articulated model (x) against the full model (y).
   xoutcome.json (status "ok"): models fitted to outcome x, AUC for outcome y on the same kind of human-written items (auc_a, auc_zd).
   xbench.json: external benchmarks scored by one task's models (scores.articulated.pairwise[0], scores.dense.pairwise[0]);
   paired differences in paired.dense_minus_articulated.conc. Square = external benchmark (not in the _style.py vocabulary).
  python3 make_fig4_agreement_and_carry_over.py
"""
from _style import *
from matplotlib.legend_handler import HandlerTuple

P, XO, XB = J("pool_plane_ext_pick_percentiles.json"), J("xoutcome.json"), J("xbench.json")
P = {k: v for k, v in P.items() if keep(k)}
assert all(P[k]["K"] == 12 for k in P)
XO = {k: v for k, v in XO.items() if keep(k) and keep(v["x"]) and v["status"] == "ok"}
XB = {k: v for k, v in XB.items() if keep(k) and keep(v["X"])}
assert len(XO) == 14 and len(XB) == 7, (len(XO), len(XB))
# texts the external benchmarks score (xbench.py docstring): proofs and code written by models, abstracts and headlines written by people
MODEL_WRITTEN = {"bench_proofbench", "bench_proofbench_mse", "bench_opc", "bench_opc_mse", "bench_codejudge"}
FILL_MODEL_WRITTEN = True           # True: fill the squares of benchmarks whose texts are model-written (the vocabulary's FILL rule)

rng = np.random.default_rng(20261123); NB = 10000


def boot(v):
    v = np.asarray(v, float); m = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return v.mean(), *np.percentile(m, [2.5, 97.5])


fig = plt.figure(figsize=(WM, 62 * MM))
B0, AH = .295, .645                                                    # bottom and height of both axes (figure fraction)
axa = fig.add_axes([.105, B0, .385, AH])
side = AH * fig.get_figheight() / fig.get_figwidth()                  # square panel b, same height as a
axb = fig.add_axes([.985 - side, B0, side, AH])

# ------------------------------------------------------------------------------------------------ a
ref(axa, .5)
OFF = .17
GROUPS = [("a_pick_in_dense", T, "Articulated model's\npick, ranked by\nthe full model"), ("dense_pick_in_a", A, "Full model's pick,\nranked by the\narticulated model")]
out_a = {}
for x, (key, hue, _) in enumerate(GROUPS):
    h = np.array([P[k][key]["human"] for k in P]); g = np.array([P[k][key]["generated"] for k in P])
    for hv, gv in zip(h, g):
        axa.plot([x - OFF, x + OFF], [hv, gv], color=hue, lw=.35, alpha=.28, zorder=2)
    bh, bg = boot(h), boot(g)
    pt(axa, x - OFF, *bh, hue=hue, human=True, pooled=True, s=18)
    pt(axa, x + OFF, *bg, hue=hue, pooled=True, s=18)
    out_a[key] = (bh, bg, int(np.sum(g < h)), len(h), np.median(h), np.median(g), int(np.sum(g <= .5)))
axa.set_xticks([0, 1]); axa.set_xticklabels([l for *_, l in GROUPS], linespacing=1.15); axa.tick_params(axis="x", length=0, pad=3)
axa.set_xlim(-.55, 1.55)
YA = (.3, 1.0); axa.set_ylim(*YA); axa.set_yticks([.5, .75, 1]); axa.set_yticklabels(["0.5", "0.75", "1"])
allp = np.array([P[k][q][t] for k in P for q, *_ in GROUPS for t in ("human", "generated")])
assert allp.min() > YA[0] + .02 and allp.max() < YA[1] - .02, (allp.min(), allp.max())
axa.set_ylabel("Position of the pick in the other\nmodel's ranking (1 = top)")
panel(axa, "a", dx=-.25, dy=1.0)

# ------------------------------------------------------------------------------------------------ b
LIM = (.25, .8)
axb.plot(LIM, LIM, color=INK, lw=.5, zorder=1)
axb.axvline(.5, color=RULE, lw=.5, zorder=0); axb.axhline(.5, color=RULE, lw=.5, zorder=0)
xo = [(v["auc_a"]["est"], v["auc_zd"]["est"]) for v in XO.values()]
xb = [(v["scores"]["articulated"]["pairwise"][0], v["scores"]["dense"]["pairwise"][0], k) for k, v in XB.items()]
for xa, yd in xo:
    pt(axb, xa, yd, hue=INK, human=True, s=13)
for xa, yd, k in xb:
    fill = FILL_MODEL_WRITTEN and k in MODEL_WRITTEN
    axb.scatter([xa], [yd], s=12, marker="s", facecolor=INK if fill else "white", edgecolor=INK, linewidth=.8, zorder=4)
allb = np.array([p[:2] for p in xo] + [p[:2] for p in xb])
assert allb.min() > LIM[0] + .015 and allb.max() < LIM[1] - .015, (allb.min(), allb.max())
axb.set_xlim(*LIM); axb.set_ylim(*LIM); axb.set_aspect("equal", adjustable="box")
TB = [.3, .4, .5, .6, .7, .8]
for setl, sett in ((axb.set_xticks, axb.set_xticklabels), (axb.set_yticks, axb.set_yticklabels)):
    setl(TB); sett([f"{t:.1f}" for t in TB])
axb.set_xlabel("Pairwise accuracy, articulated model"); axb.set_ylabel("Pairwise accuracy, full model")
panel(axb, "b", dx=-.36, dy=1.0)

# ------------------------------------------------------------------------------------------------ legend
hh = (h_marker("", T, human=True, pooled=True), h_marker("", A, human=True, pooled=True))
hg = (h_marker("", T, pooled=True), h_marker("", A, pooled=True))
ho = h_marker("", INK, human=True)
hb = (Line2D([], [], ls="none", marker="s", markersize=3.6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=.8),
      Line2D([], [], ls="none", marker="s", markersize=3.6, markerfacecolor=INK, markeredgecolor=INK, markeredgewidth=.8))
legend_below(fig, [hh, hg, ho, hb], ncol=2, y=.012, labels=["pick among 12 human-written texts", "pick among 12 generated texts",
             "another outcome of the same human-written items", "external benchmark (filled: model-written texts)"], handler_map={tuple: HandlerTuple(ndivide=None, pad=.6)})

# ------------------------------------------------------------------------------------------------ numbers
for key, hue, lab in GROUPS:
    bh, bg, nb, n, mh, mg, nle = out_a[key]
    print(f"{lab.replace(chr(10), ' '):55s} human {bh[0]:.3f} [{bh[1]:.3f},{bh[2]:.3f}] median {mh:.3f} | generated {bg[0]:.3f} [{bg[1]:.3f},{bg[2]:.3f}] median {mg:.3f} | generated lower in {nb} of {n}; generated <= .5 in {nle}")
o_above = sum(yd > xa for xa, yd in xo); o_below = len(xo) - o_above
o_sep = [(k, "full" if v["auc_zd"]["ci"][0] > v["auc_a"]["ci"][1] else "articulated") for k, v in XO.items()
         if v["auc_zd"]["ci"][0] > v["auc_a"]["ci"][1] or v["auc_a"]["ci"][0] > v["auc_zd"]["ci"][1]]
b_above = sum(yd > xa for xa, yd, _ in xb); b_below = len(xb) - b_above
b_sig = [(k, "full" if v["paired"]["dense_minus_articulated"]["conc"][1] > 0 else "articulated") for k, v in XB.items()
         if v["paired"]["dense_minus_articulated"]["conc"][1] > 0 or v["paired"]["dense_minus_articulated"]["conc"][2] < 0]
print(f"other outcomes: above diagonal {o_above}, below {o_below}; intervals do not overlap in {len(o_sep)}: {o_sep}")
print(f"external benchmarks: above diagonal {b_above}, below {b_below}; paired interval excludes zero in {len(b_sig)}: {b_sig}")
for k, v in XO.items(): print(f"  {k:24s} articulated {v['auc_a']['est']:.3f} {v['auc_a']['ci']}  full {v['auc_zd']['est']:.3f}")
for xa, yd, k in xb: print(f"  {k:24s} articulated {xa:.3f}  full {yd:.3f}  diff {XB[k]['paired']['dense_minus_articulated']['conc'][:3]}")
print("mean over 14 outcomes: articulated %.3f full %.3f; over 7 benchmarks: articulated %.3f full %.3f" % (
    *np.mean(xo, 0), np.mean([p[0] for p in xb]), np.mean([p[1] for p in xb])))

(ha_, ga_, na, n, *_), (hb_, gb_, nbb, _, *_) = out_a["a_pick_in_dense"], out_a["dense_pick_in_a"]
n_os = {w: sum(s == w for _, s in o_sep) for w in ("full", "articulated")}; n_bs = {w: sum(s == w for _, s in b_sig) for w in ("full", "articulated")}
f2 = lambda x: f"{x:.2f}"
save(fig, "fig4_agreement_and_carry_over",
     "The two models agree more on human-written text than on generated text; on other outcomes of human-written items neither carries over better, and on external benchmarks the articulated model more often does.",
     f"a, Position of one model's pick among 12 texts in the other model's ranking of the same 12 texts (1 = top, 0.5 = middle), for {n} tasks. "
     f"Purple: the articulated model's pick, ranked by the full model. Blue: the full model's pick, ranked by the articulated model. "
     f"Hollow diamonds show pools of 12 human-written reference items drawn at random and filled diamonds pools of the 12 generated texts of one prompt; thin lines join the two values of one task. "
     f"Among human-written texts the articulated model's pick sits at {f2(ha_[0])} (95% interval {f2(ha_[1])} to {f2(ha_[2])}) and the full model's pick at {f2(hb_[0])} ({f2(hb_[1])} to {f2(hb_[2])}); "
     f"among generated texts at {f2(ga_[0])} ({f2(ga_[1])} to {f2(ga_[2])}) and {f2(gb_[0])} ({f2(gb_[1])} to {f2(gb_[2])}). "
     f"The position is lower on generated text in {na} of {n} tasks for the articulated model's pick and in {nbb} of {n} for the full model's pick. "
     f"b, Pairwise accuracy of the articulated model against the full model on outcomes they were not fitted to. "
     f"Circles are {len(xo)} outcomes recorded on the same kind of human-written item as the task the models were fitted to (AUC, the share of positive and negative pairs ordered correctly). "
     f"Squares are {len(xb)} external benchmarks whose options are scored by one task's models (share of option pairs ordered as the benchmark orders them). "
     f"The line marks equal accuracy; grey lines mark chance. "
     f"For the other outcomes, {o_above} points lie above the line (full model more accurate) and {o_below} below; the two intervals overlap in {len(xo) - len(o_sep)} "
     f"and are separate in {len(o_sep)} ({n_os['full']} favouring the full model, {n_os['articulated']} the articulated model). "
     f"For the external benchmarks, {b_above} lie above and {b_below} below; the paired difference has an interval that excludes zero in {len(b_sig)} "
     f"({n_bs['full']} favouring the full model, {n_bs['articulated']} the articulated model). "
     f"Intervals in a are 95% bootstrap intervals over tasks; b shows point estimates, and its counts use the stored 95% bootstrap intervals.",
     ["pool_plane_ext_pick_percentiles.json", "xoutcome.json", "xbench.json"])
