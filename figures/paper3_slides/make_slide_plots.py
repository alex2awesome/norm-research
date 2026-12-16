#!/usr/bin/env python3
"""Square plots for the 'Consequences of Articulation Gaps' slide (paper 3).

(1) articulated_vs_full.png      -- held-out AUC, articulated model (V+A, bank after mining) vs full
    model (max of dense T and fused VAT), 28 tasks from the master results table (tab:master-results).
(2) goodhart_cross_rank.png      -- Consequence #2 (sec:res-optim / app:pools): on generated pools, where
    each model's top pick lands on the OTHER model's ranking (percentile rank; .5 = random pick,
    1 = it would be the other model's favourite too). Numbers as quoted in the paper's appendix
    (Llama-8B candidates excluded); agreement rates from tab:pools.
(3) unexplained_share_vs_criteria.png -- the earlier dose-response plot, kept for reference.
Run from anywhere: python3 figures/paper3_slides/make_slide_plots.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
VA, VAT, INK, MUTED, GRID = "#417497", "#46237A", "#1b1f26", "#6b7280", "#e3e6eb"
fam = [f for f in ("Arial", "Helvetica", "DejaVu Sans") if any(x.name == f for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": fam[0] if fam else "sans-serif", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 12.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.facecolor": "white"})
SIZE = (4.3, 4.1)   # inches, near-square


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- (1) articulated vs full, 28 tasks
F1 = [  # task, articulated = max(VA, VA+mined), full = max(T, VAT)
    ("GitHub PR merged", .638, .692), ("SO accepted answer", .733, .764), ("Competition editorial approach", .734, .737),
    ("SO bounty award", .787, .811), ("SO answer votes", .710, .728),
    ("Math.SE accepted answer", .632, .644), ("AoPS editorial approach", .772, .785), ("Math.SE bounty award", .714, .738),
    ("Math.SE answer votes", .640, .688),
    ("N&C: received a response", .791, .832), ("N&C: rule change made", .616, .636),
    ("ICLR accept/reject", .668, .777), ("Spotlight/oral pick", .589, .639), ("Citation percentile", .724, .888),
    ("Editorial pickup (press releases)", .749, .774), ("Homepage placement", .729, .740), ("BBC most-read", .778, .823),
    ("Tweet engagement", .600, .646),
    ("Kindle Scout publisher accept", .744, .792), ("Wigleaf Top 50", .605, .593), ("Story upvotes (WritingPrompts)", .665, .792),
    ("RoyalRoad follower count", .632, .699), ("Macro-norm removals (long-form subs)", .606, .889),
    ("r/Jokes moderator removal", .904, .923), ("Macro-norm removals (humor subs)", .714, .816),
    ("#HashtagWars staff picks", .703, .732), ("Style Invitational tiers", .601, .624), ("Joke upvotes (r/Jokes)", .721, .760),
]
art = np.array([r[1] for r in F1]); full = np.array([r[2] for r in F1]); gap = full - art
n_above = int((gap > 0).sum()); med_gap = float(np.median(gap))

fig, ax = plt.subplots(figsize=SIZE)
lo, hi = .45, .95
ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=VAT, alpha=.05, lw=0)
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1)
ax.axhline(.5, color=GRID, lw=1, zorder=0); ax.axvline(.5, color=GRID, lw=1, zorder=0)
ax.scatter(art, full, s=50, color=VAT, edgecolor="white", linewidth=1.2, zorder=3)
ax.text(.935, .478, f"full model ranks better\non {n_above} of {len(F1)} tasks\nmedian gap +{med_gap:.3f} AUC".replace("+0.", "+."),
        color=INK, fontsize=10.5, va="bottom", ha="right", linespacing=1.3)
ax.text(.465, .93, "full model\nranks better", color=MUTED, fontsize=9.5, va="top", ha="left", linespacing=1.15)
labels = {"Macro-norm removals (long-form subs)": (0.0, -0.035, "left"), "Citation percentile": (0.014, 0.0, "left"),
          "Story upvotes (WritingPrompts)": (-0.014, 0.004, "right"), "Wigleaf Top 50": (0.014, 0.0, "left")}
for name, a, f in F1:
    if name in labels:
        dx, dy, ha = labels[name]
        ax.annotate(name.replace(" (long-form subs)", "").replace(" (WritingPrompts)", ""), (a, f), (a + dx, f + dy),
                    fontsize=9, color=INK, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=.7, shrinkA=0, shrinkB=3))
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ticks = [.5, .6, .7, .8, .9]; tl = [".5", ".6", ".7", ".8", ".9"]
ax.set_xticks(ticks); ax.set_xticklabels(tl); ax.set_yticks(ticks); ax.set_yticklabels(tl)
ax.set_xlabel("Articulated model (V + A), held-out AUC")
ax.set_ylabel("Full model (VAT), held-out AUC")
ax.set_title("Held-out AUC per task (n = 28)", pad=6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=3, width=.8)
fig.tight_layout(pad=.4)
save(fig, "articulated_vs_full")

# ---------------------------------------------------------------- (2) Goodhart analogue: cross-model percentile ranks
# (frame, full model's top pick on the articulated ranking, articulated model's top pick on the full ranking, pools, agree)
P = [("Creative\nwriting\n402 prompts", .74, .71, 402, .25), ("Jokes\n300 titles", .73, .70, 300, .26),
     ("Math.SE\n150 questions", .59, .61, 150, .13), ("All\n852 pools", .71, .69, 852, None)]
CI = {"All\n852 pools": ((.69, .73), (.67, .71))}
x = np.arange(len(P)); off = .16
fig, ax = plt.subplots(figsize=SIZE)
ax.axhline(.5, color=MUTED, lw=1, zorder=1); ax.axhline(1.0, color=MUTED, lw=1, zorder=1)
ax.text(len(P) - .55, .507, "random pick", color=MUTED, fontsize=9, ha="right", va="bottom")
ax.text(len(P) - .55, .993, "would be the other model's favourite too", color=MUTED, fontsize=9, ha="right", va="top")
for i, (name, pf, pa, n, agree) in enumerate(P):
    ax.plot([i - off, i + off], [pf, pa], color="#b9bfc9", lw=1.2, zorder=2)
    if name in CI:
        for xx, v, (l, h) in ((i - off, pf, CI[name][0]), (i + off, pa, CI[name][1])):
            ax.plot([xx, xx], [l, h], color=INK, lw=1, zorder=3, solid_capstyle="butt")
    ax.scatter([i - off], [pf], s=80, color=VAT, edgecolor="white", linewidth=1.3, zorder=4)
    ax.scatter([i + off], [pa], s=80, color=VA, edgecolor="white", linewidth=1.3, zorder=4)
    ax.text(i - off, pf + .028, f"{pf:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.text(i + off, pa - .028, f"{pa:.2f}".lstrip("0"), ha="center", va="top", fontsize=9.5, color=INK)
    if agree is not None:
        ax.text(i, .512, f"same favourite\nin {agree*100:.0f}% of pools", ha="center", va="bottom", fontsize=8.5, color=MUTED, linespacing=1.15)
ax.annotate("asymmetry +.023\n[.004, .042]", (len(P) - 1, .745), (len(P) - 1, .83), ha="center", va="bottom", fontsize=9, color=INK,
            linespacing=1.15, arrowprops=dict(arrowstyle="-", color=MUTED, lw=.7))
ax.scatter([], [], s=60, color=VAT, label="full model's top pick, on the articulated ranking")
ax.scatter([], [], s=60, color=VA, label="articulated model's top pick, on the full ranking")
ax.legend(loc="upper left", frameon=False, fontsize=8.5, handletextpad=.4, borderaxespad=.2, labelspacing=.3)
ax.set_xticks(x); ax.set_xticklabels([p[0] for p in P], fontsize=9.5, linespacing=1.1)
ax.set_xlim(-.6, len(P) - .4); ax.set_ylim(.47, 1.13)
ax.set_yticks([.5, .6, .7, .8, .9, 1.0]); ax.set_yticklabels([".5", ".6", ".7", ".8", ".9", "1"])
ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_ylabel("Percentile of the other model's ranking")
ax.set_title("One model's favourite on the other's ranking", pad=6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=3, width=.8)
fig.tight_layout(pad=.4)
save(fig, "goodhart_cross_rank")

# ---------------------------------------------------------------- (3) dose-response (kept for reference)
K = ["4", "8", "16", "32", "64", "all"]
F2 = [("N&C: received a response", .817, [.511, .602, .658, .659, .735, .779]),
      ("Editorial pickup (press releases)", .774, [.526, .546, .558, .611, .679, .683]),
      ("ICLR accept/reject", .777, [.521, .503, .616, .621, .635, .668]),
      ("Citation percentile", .884, [.522, .539, .605, .666, .645, .714]),
      ("Spotlight/oral pick", .594, [.480, .502, .509, .495, .518, .529]),
      ("Joke upvotes (r/Jokes)", .747, [.633, .624, .691, .702, .709, .722]),
      ("#HashtagWars staff picks", .732, [.517, .516, .537, .545, .550, .562]),
      ("Story upvotes (WritingPrompts)", .792, [.574, .598, .628, .637, .659, .665]),
      ("Math.SE answer votes", .654, [.565, .584, .608, .611, .612, .612]),
      ("Math.SE accepted answer", .644, [.559, .550, .557, .567, .583, .569]),
      ("N&C: rule change made", .624, [.585, .559, .585, .598, .611, .608])]
G = np.array([[(t - v) / (t - .5) for v in va] for _, t, va in F2])
xk = np.arange(len(K)); med = np.median(G, 0); q1 = np.percentile(G, 25, 0); q3 = np.percentile(G, 75, 0)
fig, ax = plt.subplots(figsize=SIZE)
ax.axhline(1.0, color=MUTED, lw=1, zorder=1)
ax.text(len(K) - 1 + .08, 1.0, "articulated\nat chance", color=MUTED, fontsize=8.5, va="center", ha="left", linespacing=1.15)
for g in G:
    ax.plot(xk, g, color="#b9bfc9", lw=1.1, marker="o", ms=3, mfc="#b9bfc9", mec="#b9bfc9", zorder=2)
ax.fill_between(xk, q1, q3, color=VA, alpha=.14, lw=0, zorder=2)
ax.plot(xk, med, color=VA, lw=2.4, marker="o", ms=6.5, mfc=VA, mec="white", mew=1.2, zorder=4)
ax.annotate(f"{med[0]*100:.0f}%", (0, med[0]), (8, 9), textcoords="offset points", fontsize=10, color=INK, fontweight="bold")
ax.annotate(f"{med[-1]*100:.0f}%", (len(K) - 1, med[-1]), (-2, -16), textcoords="offset points", fontsize=10, color=INK, fontweight="bold", ha="right")
ax.plot([], [], color="#b9bfc9", lw=1.1, label="one task (11)"); ax.plot([], [], color=VA, lw=2.4, label="median across tasks")
ax.fill_between([], [], [], color=VA, alpha=.14, label="interquartile range")
ax.legend(loc="lower left", frameon=False, fontsize=8.5, handlelength=1.6, borderaxespad=.3, labelspacing=.25)
ax.set_xticks(xk); ax.set_xticklabels(K); ax.set_xlim(-.25, len(K) - .75 + .9)
ax.set_ylim(0, 1.28); ax.set_yticks([0, .25, .5, .75, 1.0]); ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_xlabel("Criteria kept in the articulated bank")
ax.set_ylabel("Unexplained share of the\nfull model's margin")
ax.set_title("Unexplained share vs bank size", pad=6)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=3, width=.8)
fig.tight_layout(pad=.4)
save(fig, "unexplained_share_vs_criteria")
print("rendered:", sorted(f for f in os.listdir(HERE) if f.endswith(".png")))
