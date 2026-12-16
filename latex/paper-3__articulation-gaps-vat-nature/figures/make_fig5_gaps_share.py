#!/usr/bin/env python3
"""Figure 5 v3 (2026-08-20): ONE plot, twin y-axes.
LEFT section + LEFT axis: articulability gap (best-any minus best-articulated
AUC) per DOMAIN, boxplots over that domain's dataset variants. Reproduces the
correlation-table domain means to +-.002:
  humor .019(5) code .025(5) math .026(4) journalism .029(3) regulatory .043(2)
  creative writing .064(2) peer review .106(3)
RIGHT section + RIGHT axis: articulated share of ceiling per CHANNEL (the old
Fig-5 left panel, values unchanged from fig_articulated_share.tex v2 /
notebook ARTICSHARE cell). The old dense-T panel is DROPPED (medians .674/.751/
.770 move to the caption).
Gap sources per variant (all quotable artifacts, 2026-08-20 audit):
  vat_fullgrid_*.json (E-frame; fullfit-at-E counts as articulated),
  *_fused_stack.json (same-rows VA_nl vs max(fused,T)), notebook master-ladder
  dicts (mined VA_new counts as articulated), fig2 unified ladder (CW comm,
  BBC). Convention: gap = max(V,Vn,VA,VAn[,fullfit]) subtracted from
  max(all incl. fused, T); floored at 0.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GAPC = "#46237a"   # torange family (gaps)
SHRC = "#417497"   # aamber family (shares)

# domain -> [(variant, gap)]
GAPS = {
 "Humor": [("HashtagWars verdict", .029), ("joke upvotes", .039),
           ("crowd captions", .000), ("caption finalists", .000),
           ("Style Invitational", .028)],
 "Code": [("PR merge", .054), ("competitions", .000), ("SO votes", .018),
          ("SO accepted", .030), ("SO bounty", .021)],
 "Math": [("math.SE accepted", .012), ("AoPS", .013),
          ("math.SE votes", .048), ("math.SE bounty", .032)],
 "Journalism": [("press pickup", .030), ("homepage", .011), ("BBC most-read", .045)],
 "Regulatory": [("responded", .041), ("outcome", .045)],
 "Creative\nwriting": [("Wigleaf", .000), ("story upvotes", .127)],
 "Peer\nreview": [("accept/reject", .109), ("spotlight/oral", .050),
                  ("citations", .160)],
}
DOMS = sorted(GAPS, key=lambda d: np.mean([g for _, g in GAPS[d]]))

# channel -> [(field, share, unstable)]  (fig_articulated_share v2 values)
SHARES = {
 "curated": [("Math", .954, 0), ("Coding", 1.000, 0), ("N&C", .713, 0),
             ("Peer Review", .640, 1), ("Journalism", .954, 0),
             ("Creative Writing", 1.000, 1)],
 "verdict": [("Math", .917, 1), ("Coding", .719, 0), ("N&C", .877, 0),
             ("Patents", .661, 0), ("Peer Review", .606, 0),
             ("Journalism", .891, 0), ("Humor", .875, 0)],
 "community": [("Math", .745, 0), ("Coding", .921, 0), ("Peer Review", .577, 0),
               ("Journalism", .861, 0), ("Creative Writing", .565, 0),
               ("Humor", .850, 0)],
}
CHANS = ["curated", "verdict", "community"]

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axL = plt.subplots(figsize=(11.2, 3.9))
axR = axL.twinx()
rng = np.random.default_rng(11)

# ---- left section: gap-by-domain boxes (left axis) --------------------------
xs = np.arange(len(DOMS))
data = [[g for _, g in GAPS[d]] for d in DOMS]
bp = axL.boxplot(data, positions=xs, widths=.52, patch_artist=True,
                 showmeans=True, whis=(0, 100),
                 medianprops=dict(color=GAPC, lw=1.8),
                 meanprops=dict(marker="^", markerfacecolor=GAPC,
                                markeredgecolor="none", markersize=6),
                 flierprops=dict(marker=""))
for p in bp["boxes"]:
    p.set_facecolor(GAPC); p.set_alpha(.22); p.set_edgecolor("#2f1754")
for w in bp["whiskers"] + bp["caps"]:
    w.set_color("#2f1754"); w.set_linewidth(.9)
for i, d in enumerate(DOMS):
    ys = [g for _, g in GAPS[d]]
    axL.scatter(rng.normal(i, .06, len(ys)), ys, s=17, color=GAPC, zorder=5)
axL.set_ylabel("articulability gap  (best any $-$ best articulated, AUC pts)",
               color="#2f1754")
axL.tick_params(axis="y", labelcolor="#2f1754")
axL.set_ylim(-.008, .175)
axL.axhline(0, color="gray", lw=.5, ls=":")

# ---- right section: share-by-channel boxes (right axis) ---------------------
x0 = len(DOMS) + .9
xs2 = x0 + np.arange(len(CHANS))
data2 = [[s for _, s, _ in SHARES[c]] for c in CHANS]
bp2 = axR.boxplot(data2, positions=xs2, widths=.52, patch_artist=True,
                  showmeans=True, whis=(0, 100),
                  medianprops=dict(color="#2a5879", lw=1.8),
                  meanprops=dict(marker="^", markerfacecolor="#2a5879",
                                 markeredgecolor="none", markersize=6),
                  flierprops=dict(marker=""))
for p in bp2["boxes"]:
    p.set_facecolor(SHRC); p.set_alpha(.22); p.set_edgecolor("#2a5879")
for w in bp2["whiskers"] + bp2["caps"]:
    w.set_color("#2a5879"); w.set_linewidth(.9)
for i, c in enumerate(CHANS):
    for _, s, un in SHARES[c]:
        axR.scatter(rng.normal(x0 + i, .06), s, s=17, zorder=5,
                    facecolors="white" if un else SHRC, edgecolors=SHRC,
                    linewidths=1.1)
axR.set_ylabel("articulated share of recoverable signal", color="#2a5879")
axR.tick_params(axis="y", labelcolor="#2a5879")
axR.set_ylim(.5, 1.06)
axR.axhline(1.0, color="#2a5879", lw=.5, ls=":", alpha=.6)

# separator + section headers
sep = len(DOMS) - .5 + .7
axL.axvline(sep, color="black", lw=.6, ls=(0, (4, 3)), alpha=.45)
axL.text((len(DOMS) - 1) / 2, .168, "articulability gap by domain",
         ha="center", fontsize=9.5, style="italic", color="#2f1754")
axL.text(x0 + 1.0, .168, "articulated share by channel",
         ha="center", fontsize=9.5, style="italic", color="#2a5879")

ticks = list(xs) + list(xs2)
labels = [f"{d}\n(n={len(GAPS[d])})" for d in DOMS] + \
         [f"{c}\n(n={len(SHARES[c])})" for c in CHANS]
axL.set_xticks(ticks); axL.set_xticklabels(labels, fontsize=8.4)
axL.set_xlim(-.7, xs2[-1] + .7)
for sp in ("top",):
    axL.spines[sp].set_visible(False); axR.spines[sp].set_visible(False)

plt.tight_layout()
plt.savefig(__file__.replace("make_fig5_gaps_share.py", "fig5_gaps_share.pdf"),
            bbox_inches="tight")
print("wrote fig5_gaps_share.pdf")
for d in DOMS:
    v = [g for _, g in GAPS[d]]
    print(f"{d.replace(chr(10),' '):18s} n={len(v)} mean={np.mean(v):.3f} "
          f"spread={min(v):.2f}-{max(v):.2f}")
