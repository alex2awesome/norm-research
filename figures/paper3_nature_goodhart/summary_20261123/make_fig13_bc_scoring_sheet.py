"""Comparison sheet for the scoring of fig13 panels b and c (2026-11-29); not a paper figure.
Alternatives to scoring only the articulated model's pick: every generation scored, the dense model's pick scored, a random subsample of
generations scored.
Top: panel b (criteria ladder) with one more column, the pick of the full model. Bottom: panel c (post-training steps) under four scorings of the drafts
one checkpoint wrote for one prompt: the articulated model's pick minus the mean of its drafts (every version so far), and the LEVELS of every draft, of
the full model's pick, and of one draft drawn at random (_fig13_bases_data.json). The full figures: FIG13_VARIANT=capability_allgen | capability_fullpick
| capability_sample python3 make_fig13_consequences.py.
    python3 make_fig13_bc_scoring_sheet.py -> fig13_bc_scorings.{pdf,png,json}
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from _style import *
import make_fig12c_scaling_every_task as F12C
import _fig13_oneaxis as VO
HERE_ = os.path.dirname(os.path.abspath(__file__)); NAME = "fig13_bc_scorings"
WMM, HMM = 183, 124
fig = plt.figure(figsize=(WMM * MM, HMM * MM)); fx = lambda mm: mm / WMM; fy = lambda mm: 1 - mm / HMM
box = lambda l, t, w, h: fig.add_axes([fx(l), fy(t + h), w / WMM, h / HMM])
head = lambda l, t, txt: fig.text(fx(l), fy(t), txt, fontsize=6.5, ha="left", va="bottom", color=INK)
# ---- b with the full model's pick
ax_b = box(14.5, 10, 92, 43); NB_, vals, items = VO.draw_b(ax_b, b_full=True)
lo = np.floor((min(vals) - .03) * 10) / 10; hi = np.ceil((max(vals) + .03) * 10) / 10; VO.yticks(ax_b, lo, hi, .2); F12C.place_labels(ax_b, items, HMM, lead_dx=.08)
ax_b.set_ylabel(VO.YLAB + "\nof the pick, minus the mean (s.d.)", fontsize=6); ax_b.tick_params(labelsize=6); ax_b.xaxis.label.set_size(6.5)
head(1.2, 5.0, "Panel b: the pick of the articulated model with 4 to all criteria, and (last column) the pick of the full model")
VO.legends(fig, fx(149), fy(30), fy(26))
for lg in fig.legends[-1:]: lg.remove()                                 # the tier row does not fit beside b: tiers are named under c
h2 = [Line2D([], [], color=F12C.mix(INK, "#d9d9d9", .35), lw=.9, ls=DASH, label="smallest tier"), Line2D([], [], color=F12C.mix(INK, "#d9d9d9", .35), lw=.9, label="larger tiers"),
      Line2D([], [], color=MID, lw=VO.THICK, marker="D", markersize=3.2, label="mean over a group of models")]
fig.legend(handles=h2, loc="lower center", bbox_to_anchor=(fx(149), fy(40)), ncol=1, handlelength=2.2, borderaxespad=0, fontsize=5.5)
# ---- c under four scorings
TITLES = {"pick": "Articulated model's pick,\nminus the mean of its drafts", "all": "Every draft\n(level)", "full": "Full model's pick\n(level)", "rand": "One draft drawn at random\n(level)"}
head(1.2, 66.5, "Panel c under four scorings of the drafts one checkpoint wrote for one prompt (level: zero is the mean of the human reference items)")
NUM = {}
for k, basis in enumerate(("pick", "all", "full", "rand")):
    l = 14.5 + 43.6 * k; ax = box(l, 77, 31, 36); NC, _, _ = VO.draw_c(ax, HMM, basis, brk=True); axs = VO.draw_c.axes
    for a_ in axs: a_.tick_params(labelsize=5.5, length=2)
    axs[0].set_ylabel(""); axs[0].set_xlabel(""); axs[0].set_xticklabels(["Pre-\ntrained", "Superv.\ntuning", "Pref.\ntuning", "Final"], fontsize=5, linespacing=1.1)
    fig.text(fx(l), fy(75.2), TITLES[basis], fontsize=5.8, ha="left", va="bottom", color=INK, linespacing=1.15)
    last = lambda e: [float(e[0][-1]), float(e[1][-1]), float(e[2][-1])]; g = NC.get("group")
    ch = (lambda gk, q: [g[gk][q]["change"][x][-1] for x in ("est", "lo", "hi")]) if g else (lambda gk, q: last(NC[{("small", "tau"): "S7", ("large", "tau"): "L7", ("small", "a"): "SA", ("large", "a"): "LA"}[(gk, q)]]))
    NUM[basis] = {"%s, %s" % (q, gk): [round(v, 3) for v in ch(gk, q)] for q in ("a", "tau") for gk in ("small", "large")}
fig.text(fx(4.2), fy(95), VO.YLAB + " (s.d.)", fontsize=6.5, rotation=90, ha="center", va="center", color=INK)
fig.text(fx((14.5 + 14.5 + 43.6 * 3 + 31) / 2), fy(122.5), "Post-training step", fontsize=6.5, ha="center", va="bottom", color=INK)
fig.savefig(os.path.join(HERE_, NAME + ".pdf")); fig.savefig(os.path.join(HERE_, NAME + ".png"), dpi=300); plt.close(fig)
json.dump(dict(name=NAME, note="comparison sheet, not a paper figure", width_mm=WMM, height_mm=HMM, sources=[VO.BASES_JSON],
               b_full_model_pick_minus_mean=NB_.get("full"), b_change_4_to_all=NB_["change_4_to_all"],
               c_change_pretrained_to_final={"small = 7B and 8B ladders, large = 32B and 70B ladders; [estimate, lower, upper], 95% bootstrap over tasks": NUM}),
          open(os.path.join(HERE_, NAME + ".json"), "w"), indent=1)
print("saved", NAME); print(json.dumps(NUM, indent=1))
