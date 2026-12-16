#!/usr/bin/env python3
"""Appendix ladders (Figures 5-7), rebuilt 2026-09-12 (to include all the latest results and fill
the gaps and missing bars). Source of every number = Table 4 (tab:master-results) as of Overleaf 27dca23:
columns V, VA, +mined, T, VAT. EVERY task of the channel is drawn (grouped by field); the full-model bar is
max(T, VAT), the main text's definition (a single quoted full-model AUC is the larger of the two columns);
the mined stack is drawn only where +mined exists and exceeds VA in the same frame; whiskers = Good-Turing
missing-value bounds (Appendix whisker-backtest), dashed tick = calibrated terminal residual (~.005) for the
two converged campaigns. Superscript markers on task names are Table 4's (f i h m p 0 b s). "n/r" = no full
model on record. Withdrawn patents omitted. Outputs keep the old file names so main.tex is unchanged.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

C_V, C_A, C_AN, C_T = "#369661", "#417497", "#bdcfdb", "#46237a"
E_V, E_A, E_T = "#26704a", "#2a5879", "#2f1754"

# (field, task, V, VA, mined, T, VAT, marker, whisker, tick)
VERDICT = [
 ("Coding", "PR merged", .550, .631, .638, None, .692, "m", None, False),
 ("Coding", "SO accepted", .639, .733, None, .743, .764, "f", None, False),
 ("Math", "Math.SE accepted", .591, .632, None, .644, .630, "", None, False),   # +mined .618 is the f frame, below VA: no stack
 ("Law", "N&C responded", .711, .775, .791, .817, .832, "", .013, False),
 ("Academia", "ICLR accept", .610, .654, .668, .777, .747, "f", None, False),
 ("Journalism", "editorial pickup", .653, .658, .749, .774, .750, "h", .130, False),  # 2026-09-29 judge-of-record rescore
 ("Creative\nwriting", "Kindle Scout", .612, .744, None, .744, .792, "p", None, False),
 ("Creative\nwriting", "RoyalRoad market", .554, .566, None, .486, None, "0", None, False),
 ("Creative\nwriting", "macro-norm (4 subs)", .551, .606, None, .889, .889, "s", None, False),
 ("Humor", "r/Jokes removal", .603, .904, None, .922, .923, "f", None, False),
 ("Humor", "macro-norm (5 subs)", .561, .714, None, .816, .816, "s", None, False),
 ("Humor", "SNL cut", .55, .49, None, None, None, "0", None, False),
]
CURATED = [
 ("Coding", "editorial approach", .743, .734, None, .724, .737, "m", None, False),  # 2026-09-29 Gemma-judged bank
 ("Coding", "SO bounty", .739, .787, None, .804, .811, "f", None, False),
 ("Math", "AoPS editorial", .708, .771, .772, .781, .785, "t", .001, False),
 ("Math", "Math.SE bounty", .691, .714, None, .733, .738, "f", None, False),
 ("Law", "N&C rule change", .591, .612, .616, .624, .636, "", None, False),
 ("Academia", "spotlight/oral", .531, .529, .589, .594, .639, "h", .086, False),
 ("Journalism", "homepage", .643, .729, None, .740, .740, "", None, False),
 ("Creative\nwriting", "Wigleaf Top 50", .573, .605, None, .559, .593, "f", None, False),
 ("Creative\nwriting", "RoyalRoad magazine", .510, .624, None, None, None, "p", None, False),
 ("Humor", "#HashtagWars", .569, .529, .703, .732, .706, "h", .101, False),
 ("Humor", "Style Invitational", .596, .601, None, .624, None, "v", None, False),
]
COMMUNITY = [
 ("Coding", "SO votes", .638, .710, None, .723, .728, "", None, False),
 ("Math", "Math.SE votes", .575, .611, .640, .654, .688, "", .011, False),
 ("Academia", "citation pctile", .695, .655, .724, .884, .888, "h", .058, False),
 ("Journalism", "BBC most-read", .672, .737, .778, .823, .817, "h", .065, True),
 ("Journalism", "tweet engagement", .542, .600, None, .643, .646, "f", None, False),
 ("Creative\nwriting", "story upvotes", .609, .650, .665, .792, .790, "i", .009, False),
 ("Creative\nwriting", "RoyalRoad followers", .610, .632, None, .699, .698, "b", None, False),
 ("Humor", "joke upvotes", .634, .689, .721, .747, .760, "i", .022, True),
]

plt.rcParams.update({"font.size": 10.5, "axes.linewidth": .7, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
W, GAP = 0.25, 0.02


def full_of(T, VAT):
    vals = [x for x in (T, VAT) if x is not None]
    return max(vals) if vals else None


def chart(rows, fname, annotate_gaps=None, ylim=(.43, 1.0)):
    fig, ax = plt.subplots(figsize=(11.6, 4.3))
    fields, starts = [], []
    for i, r in enumerate(rows):
        if not fields or r[0] != fields[-1]:
            fields.append(r[0]); starts.append(i)
    starts.append(len(rows))
    for k in range(len(fields)):
        a, b = starts[k], starts[k + 1]
        if k % 2 == 1:
            ax.axvspan(a - .5, b - .5, color="k", alpha=.035, zorder=0)
        ax.text((a + b - 1) / 2, ylim[1] - .005, fields[k].replace("\n", " "), ha="center", va="top", fontsize=9.6, color="#333", style="italic")
    for i, (fld, task, V, VA, mined, T, VAT, mk, wk, tick) in enumerate(rows):
        full = full_of(T, VAT)
        # V
        ax.bar(i - W - GAP, V, W, color=C_V, edgecolor="white", lw=.5, zorder=3)
        ax.text(i - W - GAP, V + .006, f"{V:.2f}".lstrip("0"), ha="center", fontsize=7.6, color=E_V)
        # VA (+ mined stack)
        ax.bar(i, VA, W, color=C_A, edgecolor="white", lw=.5, zorder=3); top = VA
        if mined is not None and mined > VA:
            ax.bar(i, mined - VA, W, bottom=VA, color=C_AN, edgecolor="white", lw=.5, zorder=3); top = mined
        ax.text(i, top + .006, f"{top:.2f}".lstrip("0"), ha="center", fontsize=7.6, color=E_A)
        if wk:
            hi = min(top + wk, ylim[1] - .01)
            ax.plot([i, i], [top, hi], color=E_A, lw=1.1, zorder=4)
            ax.plot([i - .08, i + .08], [hi, hi], color=E_A, lw=1.1, zorder=4)
            if tick:
                ax.plot([i - .12, i + .12], [top + .005] * 2, color=E_A, lw=1.3, zorder=5, linestyle=(0, (2, 1.4)))
        # full model = max(T, VAT)
        if full is not None:
            ax.bar(i + W + GAP, full, W, color=C_T, edgecolor="white", lw=.5, zorder=3, alpha=.88)
            ax.text(i + W + GAP, full + .006, f"{full:.2f}".lstrip("0"), ha="center", fontsize=7.6, color=E_T)
        else:
            ax.text(i + W + GAP, .52, "n/r", ha="center", va="bottom", fontsize=7.4, color=E_T, rotation=90)
    labels = [r[1] + (f"$^{{{r[7]}}}$" if r[7] else "") for r in rows]
    ax.set_xticks(range(len(rows))); ax.set_xticklabels(labels, rotation=32, ha="right", rotation_mode="anchor", fontsize=8.2)
    ax.set_xlim(-.6, len(rows) - .4); ax.set_ylim(*ylim)
    ax.set_ylabel("held-out AUC"); ax.axhline(.5, color="gray", lw=.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Patch(color=C_V, label="verifiable model $V$"),
               Patch(color=C_A, label="articulated model $VA$ (pale: criteria-mining increment)"),
               Patch(color=C_T, label="full model (the larger of $T$ and $VAT$)"),
               Line2D([0], [0], color=E_A, lw=1.1, label="missing-value bound on $VA$")]
    fig.legend(handles=handles, ncol=4, fontsize=8, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.6)
    if annotate_gaps:
        j = [r[1] for r in rows].index(annotate_gaps)
        _, _, V, VA, mined, T, VAT, *_ = rows[j]
        topA = mined if (mined and mined > VA) else VA; full = full_of(T, VAT)
        # body definitions: verification gap = full - V ; articulation gap = full - VA (both spans end at the full-model bar)
        gx1 = j - .47; gx2 = j - .58; AC = "#4a4a4a"   # both arrows inside the gutter between the neighbouring groups
        gst = dict(color=AC, lw=.7, ls=(0, (1, 2)), zorder=5, alpha=.85)
        ax.plot([gx2 - .02, j - W - GAP + W / 2], [V, V], **gst)
        ax.plot([gx1 - .02, j + W / 2], [topA, topA], **gst)
        ax.plot([gx2 - .02, j + W + GAP + W / 2], [full, full], **gst)
        for gx, y0, y1 in ((gx1, topA, full), (gx2, V, full)):
            ax.annotate("", xy=(gx, y1), xytext=(gx, y0), zorder=5, arrowprops=dict(arrowstyle="<->", lw=1.0, color=AC, shrinkA=1.5, shrinkB=1.5))
        gc = (gx1 + gx2) / 2
        ax.text(gc, ylim[1] - .07, "articulation gap (right arrow)", ha="center", va="top", fontsize=7.8, style="italic", fontweight="bold", color=AC)
        ax.text(gc, ylim[1] - .10, "full model $-$ articulated model", ha="center", va="top", fontsize=6.8, style="italic", color=AC)
        ax.text(gc, ylim[1] - .15, "verification gap (left arrow)", ha="center", va="top", fontsize=7.8, style="italic", fontweight="bold", color=AC)
        ax.text(gc, ylim[1] - .18, "full model $-$ verifiable model", ha="center", va="top", fontsize=6.8, style="italic", color=AC)
    plt.tight_layout(); plt.savefig(fname, bbox_inches="tight"); plt.close(fig); print("wrote", fname)


chart(VERDICT, "fig2ch_verdict.pdf")
chart(CURATED, "fig2ch_curated.pdf")
chart(COMMUNITY, "fig2_community_stacked.pdf", annotate_gaps="story upvotes")
