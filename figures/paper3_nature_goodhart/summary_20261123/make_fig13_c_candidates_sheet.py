"""Comparison sheet for the calculation behind fig13 panel c (2026-11-30); not a paper figure.
In fig13_consequences_capability_allgen the direction of c appeared reversed relative to earlier versions, so alternative calculations of c are
compared here, including a return to the articulated model's pick.
Five readings of the drafts the post-training checkpoints wrote (six ladders, nine tasks; _fig13_bases_data.json, _fig13_c_tradeoff_data.json):
  1 every draft, level (the allgen version)            2 every draft, change from the pretrained checkpoint (capability_allgen_change)
  3 upper half of a prompt's drafts by articulated score minus the lower half (capability_allgen_halves)
  4 the articulated model's pick minus the mean of its drafts (capability_pick; every version before 29 November)
  5 slope of tacit value on articulated score among the drafts of one prompt (one line per ladder; not a version of the figure)
    python3 make_fig13_c_candidates_sheet.py -> fig13_c_candidates.{pdf,png,json}
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
from _style import *
import make_fig12c_scaling_every_task as F12C
import _fig13_oneaxis as VO
HERE_ = os.path.dirname(os.path.abspath(__file__)); NAME = "fig13_c_candidates"
WMM, HMM = 183, 78
fig = plt.figure(figsize=(WMM * MM, HMM * MM)); fx = lambda mm: mm / WMM; fy = lambda mm: 1 - mm / HMM
box = lambda l, t, w, h: fig.add_axes([fx(l), fy(t + h), w / WMM, h / HMM])
TITLES = [("all", False, "1  Every draft, level\n(zero: mean human reference item)"), ("change", False, "2  Every draft, change\nfrom the pretrained checkpoint"),
          ("half", True, "3  Upper half of the drafts by\narticulated score, minus lower half"), ("pick", True, "4  Articulated model's pick,\nminus the mean of its drafts")]
X0, STEP, W, TOP, H = 12.5, 35.2, 25.5, 17, 40; NUM = {}; TJ = VO.tradeoff_data(); TG = TJ["group"]
XT = ["Pre-\ntrained", "Superv.\ntuning", "Pref.\ntuning", "Final"]
for k, (basis, brk, title) in enumerate(TITLES):
    l = X0 + STEP * k; ax = box(l, TOP, W, H); NC, _, _ = VO.draw_c(ax, HMM, basis, brk=brk); axs = VO.draw_c.axes
    for a_ in axs: a_.tick_params(labelsize=5.2, length=2, pad=1.5)
    axs[0].set_ylabel(""); axs[0].set_xlabel(""); axs[0].set_xticklabels(XT, fontsize=4.6, linespacing=1.1)
    fig.text(fx(l - 5), fy(TOP - 2.2), title, fontsize=5.6, ha="left", va="bottom", color=INK, linespacing=1.15)
l = X0 + STEP * 4 + 3; ax = box(l, TOP, W, H); ref(ax); xs = np.arange(4); vals = []
for n, v in TJ["ladders"].items():
    y = np.array(TJ["values"][n]["slope"]).mean(1); vals += list(y); ax.plot(xs, y, color=VO.OPEN["tau"], ls=DASH if v["small"] else "-", zorder=2, **VO.THIN)
for gk, small in (("small", True), ("large", False)):
    m = np.array(TG[gk]["slope"]["level"]["est"]); ax.plot(xs, m, color=VO.OPEN["tau"], lw=VO.THICK, ls=DASH if small else "-", zorder=3)
    for x, y in zip(xs, m): pt(ax, x, y, hue=VO.OPEN["tau"], pooled=True, s=10)
ax.set_xlim(-.25, 3.25); ax.set_xticks(xs); ax.set_xticklabels(XT, fontsize=4.6, linespacing=1.1); ax.tick_params(axis="x", length=0, pad=3); ax.tick_params(labelsize=5.2, length=2, pad=1.5)
VO.yticks(ax, -.7, 0.05, .2); ax.tick_params(axis="x", labelsize=4.6)
fig.text(fx(l - 5), fy(TOP - 2.2), "5  Tacit value per s.d. of articulated\nscore, among one prompt's drafts", fontsize=5.6, ha="left", va="bottom", color=INK, linespacing=1.15)
fig.text(fx(2.6), fy(TOP + H / 2), VO.YLAB + " (s.d.)", fontsize=6.2, rotation=90, ha="center", va="center", color=INK)
fig.text(fx(WMM / 2), fy(HMM - 9.0), "Post-training step", fontsize=6.2, ha="center", va="bottom", color=INK)
h1 = [Line2D([], [], color=A, lw=1.6, label="Articulated score"), Line2D([], [], color=T, lw=1.6, label="Tacit value"),
      Line2D([], [], color=F12C.mix(INK, "#d9d9d9", .35), lw=.9, ls=DASH, label="7B and 8B ladders"), Line2D([], [], color=F12C.mix(INK, "#d9d9d9", .35), lw=.9, label="32B and 70B ladders"),
      Line2D([], [], color=MID, lw=VO.THICK, marker="D", markersize=3.2, label="mean over three ladders")]
fig.legend(handles=h1, loc="lower center", bbox_to_anchor=(.5, fy(HMM - 1.5)), ncol=5, handlelength=2.2, columnspacing=1.5, borderaxespad=0, fontsize=5.5)
fig.text(fx(1.2), fy(4.2), "Panel c, five calculations on the same drafts (six post-training ladders, nine tasks)", fontsize=6.5, ha="left", va="bottom", color=INK)
fig.savefig(os.path.join(HERE_, NAME + ".pdf")); fig.savefig(os.path.join(HERE_, NAME + ".png"), dpi=300); plt.close(fig)
g3 = lambda g, k: [round(TG[g][k]["change"][x][-1], 3) for x in ("est", "lo", "hi")]; lv = lambda g, k: [round(x, 3) for x in TG[g][k]["level"]["est"]]
ROWS = {"1, 2 every draft: articulated score": "all_a", "1, 2 every draft: tacit value": "all_tau", "1, 2 every draft: articulated score minus tacit value": "all_a_minus_tau",
        "every draft: median tacit value": "median_tau", "every draft: share with tacit value below zero": "share_tau_below0",
        "3 upper half minus lower half: articulated score": "half_a", "3 upper half minus lower half: tacit value": "half_tau",
        "4 pick minus the mean of its drafts: articulated score": "pick_a", "4 pick minus the mean of its drafts: tacit value": "pick_tau",
        "5 slope of tacit value on articulated score within a prompt": "slope", "correlation of the two within a prompt": "r",
        "slope of the full-model score on articulated score within a prompt": "slope_full", "s.d. of articulated score within a prompt": "sd_a"}
NUM = {lbl: {g: dict(levels_at_the_four_steps=lv(g, k), final_minus_pretrained=g3(g, k)) for g in ("small", "large", "all")} for lbl, k in ROWS.items()}
json.dump(dict(name=NAME, note="comparison sheet, not a paper figure; small = 7B and 8B ladders, large = 32B and 70B ladders, all = six ladders; [estimate, lower, upper] = 95% bootstrap over nine tasks",
               width_mm=WMM, height_mm=HMM, sources=[VO.BASES_JSON, VO.TRADE_JSON], numbers=NUM, every_draft_change_by_task=TJ["every_draft_change_by_task"], slope_by_ladder=TJ["slope_by_ladder"],
               human_beta=TJ["human_beta"]), open(os.path.join(HERE_, NAME + ".json"), "w"), indent=1)
print("saved", NAME)
