#!/usr/bin/env python3
"""Figure 5 v4 (2026-08-20): TWO panels of grouped RANGE bars.
LHS: by DOMAIN. RHS: by CHANNEL. Each group = two floating min-max bars over
that group's dataset variants: (i) best-instrument AUC (any column, incl.
fused/dense), (ii) articulability gap (best any - best articulated). Both in
AUC units on one axis. Variant list = the same 24 cells as v3 (reproduces the
correlation-table domain means to +-.002; provenance in
make_fig5_gaps_share.py and FIGURES.md 2026-08-20).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AUCC, AECC = "#5a6b8c", "#39445c"   # best-instrument AUC (slate)
GAPC, GECC = "#46237a", "#2f1754"   # articulability gap (torange)

# variant: (domain, channel, best_any_AUC, gap)
V = [
 # ("Humor", "curated", .667, .000),  # caption finalists — EXCLUDED (2026-08-20: New Yorker caption-contest cells dropped)
 ("Humor", "curated",   .624, .028),  # Style Invitational
 ("Humor", "verdict",   .732, .029),  # HashtagWars
 ("Humor", "community", .760, .039),  # joke upvotes
 # ("Humor", "community", .622, .000),  # crowd captions — EXCLUDED (2026-08-20: New Yorker caption-contest cells dropped)
 ("Humor", "verdict",   .923, .019),  # r/Jokes mod-removal v2 (bakeoff VAT .923 / VA .904; matched-renderer rebuild, hard-slice checked)
 ("Humor", "verdict",   .816, .102),  # macro-norm removals, 5 humor subs POOLED (v2 era-uniform; VA .714 / T=VAT .816; within-sub shares 72-89% — heterogeneity, see app:subfields)
 ("Code", "verdict",    .692, .054),  # PR merge
 ("Code", "verdict",    .764, .031),  # SO accepted — REBASED 2026-08-26 to bakeoff frame (VAT .764 / VA .733; was .772/.030 pre-bakeoff)
 ("Code", "curated",    .754, .000),  # competitions
 ("Code", "curated",    .811, .021),  # SO bounty
 ("Code", "community",  .728, .018),  # SO votes
 ("Math", "verdict",    .644, .012),  # math.SE accepted
 ("Math", "curated",    .785, .013),  # AoPS
 ("Math", "curated",    .738, .024),  # math.SE bounty — REBASED 2026-08-26 to bakeoff frame (VAT .738 [.717,.759] / VA .714; was .768/.032, T-alone-era frame)
 ("Math", "community",  .688, .048),  # math.SE votes
 ("Journalism", "verdict",   .774, .030),  # press pickup
 ("Journalism", "curated",   .740, .011),  # homepage
 ("Journalism", "community", .823, .045),  # BBC most-read
 ("Journalism", "community", .646, .046),  # tweet engagement v3 (bakeoff VAT .646 [.627,.665] / VA .600; within outlet-day)
 ("Law", "verdict", .832, .044),  # responded — F2 fused_must_beat_bank margin .0443 (certified frame)
 ("Law", "curated", .636, .020),  # outcome — CORRECTED 2026-08-20: notebook fused .657 UNSOURCED; cell's frozen F2 = best_fused .636 vs enriched bank .616, margin .0197 (docket-grouped p_gt_0 .98, "the +.019 SIG"); old .045 retracted
 ("Creative\nwriting", "curated",   .605, .000),  # Wigleaf
 ("Creative\nwriting", "verdict",   .792, .048),  # Kindle Scout publisher accept (bakeoff VAT .792 [.627,.935] / VA .744; PILOT-n 726, wide CI)
 ("Creative\nwriting", "community", .792, .127),  # story upvotes
 ("Creative\nwriting", "community", .698, .066),  # RoyalRoad followers (bakeoff VAT .698 [.639,.752] / VA .632; BATTERY-WEAK A + VA~word-floor notes travel with any quote)
 ("Creative\nwriting", "verdict",  .889, .283),  # macro-norm removals, 4 long-form subs POOLED (v2 era-uniform; VA .606 / T=VAT .889; within-sub shares 56-80% — mostly cross-community heterogeneity, see app:subfields)
 ("Peer\nreview", "verdict",   .777, .109),  # accept/reject
 ("Peer\nreview", "curated",   .639, .050),  # spotlight/oral
 ("Peer\nreview", "community", .884, .160),  # citations
]

# v8 (2026-08-20): main-fig gaps as % OF THE VAT UPPER BOUND's recoverable
# signal, gap/(best_any - .5) -- same noise-invariant normalization as the
# articulated-share convention (fig_articulated_share / notebook ARTICSHARE),
# just quoted as the UNarticulated remainder. Rows gain a 5th element rel_gap.
V = [(d, c, a, g, 100 * g / (a - .5)) for d, c, a, g in V]

# Order by MEDIAN relative gap (2026-08-20, round 16); mean then name
# break ties deterministically (absolute means tied Humor/Regulatory at .0320
# and the order flipped with PYTHONHASHSEED before this key was hardened).
DOMS = sorted({d for d, *_ in V},
              key=lambda d: (np.median([r for dd, _, _, _, r in V if dd == d]),
                             np.mean([r for dd, _, _, _, r in V if dd == d]), d))
CHANS = ["curated", "verdict", "community"]

plt.rcParams.update({"font.size": 9, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
# v7 (2026-08-20): gap panels = MAIN figure; AUC panels -> appendix.
def make(panels, fname, width):
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.55),
                             gridspec_kw={"width_ratios": [7, 3.4], "wspace": .20})
    for ax, (groups, key_idx, val_idx, col, ecol, title, ylim, ylab, hide) in zip(axes, panels):
        rng = np.random.default_rng(7)
        data = [[row[val_idx] for row in V if row[key_idx] == g] for g in groups]
        bp = ax.boxplot(data, positions=range(len(groups)), widths=.58,
                        patch_artist=True, whis=(0, 100),
                        medianprops=dict(color=ecol, lw=1.6),
                        flierprops=dict(marker=""), capwidths=.3)
        for p in bp["boxes"]:
            p.set_facecolor(col); p.set_alpha(.28); p.set_edgecolor(ecol)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(ecol); w.set_linewidth(.9)
        for i, d in enumerate(data):
            ax.scatter(rng.normal(i, .05, len(d)), d, s=11, color=col, zorder=5, alpha=.9)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g.replace("\n", " ") for g in groups], fontsize=7.6,
                           rotation=32, ha="right", rotation_mode="anchor")
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=8.6, style="italic", color="#333", pad=3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ylab: ax.set_ylabel(ylab, fontsize=8.6)
        if hide == "right":          # own scale, ticks on the right spine
            ax.yaxis.tick_right()
            ax.spines["right"].set_visible(True)
            ax.spines["left"].set_visible(False)
        elif hide:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", labelsize=7.6)
        ax.set_xlim(-.6, len(groups) - .4)
        if val_idx in (3, 4): ax.axhline(0, color="gray", lw=.5, ls=":")
    plt.savefig(__file__.replace("make_fig5_ranges.py", fname), bbox_inches="tight")
    print("wrote", fname)

make([(DOMS, 0, 4, GAPC, GECC, "articulability gap — by domain", (-1.5, 46),
       "% of recoverable signal\n(gap / (VAT bound $-$ .5))", False),
      (CHANS, 1, 4, GAPC, GECC, "— by preference channel",
       (-1.5, 46), None, True)],
     "fig5_gaps.pdf", 8.0)
make([(DOMS, 0, 2, AUCC, AECC, "best-instrument AUC — by domain", (.55, .93),
       "held-out AUC", False),
      (CHANS, 1, 2, AUCC, AECC, "— by preference channel", (.55, .93), None, True)],
     "fig5_auc_appendix.pdf", 8.0)
