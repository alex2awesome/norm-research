#!/usr/bin/env python3
# SUPERSEDED 2026-09-12 by make_fig_ladders_all.py (all Table-4 tasks per channel, full model = max(T, VAT)).
# Running this script would overwrite fig2_community_stacked.pdf with the old six-field chart.
"""Figure 2 v6 (2026-08-19): COMMUNITY channel, numbers = the notebook
master-ladder COMMUNITY dict (canonical unified frame, 2026-08-18 state), NOT
the old noah-floor numbers. Design:
  per field, two stacked bars:  [V + (V_new-V) stack]  [VA + (VA_new-VA) stack]
  + U13 missing-mass upper whisker on each bar where a campaign + mined column
    exists (frozen rule notes/2026-08-19__u13-va-missing-value-whisker-frozen.md)
  + dense-side reference: T diamond, VAT tick.
Fields ORDERED BY ARTICULABILITY GAP (best instrument - best articulated),
ascending left->right; Notice&Comment + Patents excluded.
V_new: no community cell has a compiled-verifier column yet -> V bars plain,
whisker n/e (no Track-A mass exists for the V side).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_V, C_VN = "#369661", "#c1e4d1"
C_A, C_AN = "#417497", "#bdcfdb"
C_T = "#46237a"

# field: (V, V_new, VA, VA_new, VAT, T, whisker_VA, cell_label)
# whisker_VA per U13: (VA_new-VA) x mass/(1-mass); masses: jokes .564, mathse_vote .283,
# peer_revealed .456, bbc .492; CW (no Track-A), SO-votes (no mined col) = n/e
# ROUND-6 UPDATE (2026-08-24, registry): humor and journalism both closed >=2
# consecutive sub-eps proposing rounds -> per the frozen display rule these two
# show the CALIBRATED tick (terminal-regime realized gain ~ .005, dashed) and the
# Good-Turing BOUNDS move to the appendix text: humor .022 (mass .564->.400),
# journalism .065 (mass .492->.608 -- bound WIDENS; mass != value, backtested).
CALIBRATED = {"Humor", "Journalism"}
D = {
 "Software\ncode":    (.638, None, .710, None, .728, .723, None, "SO answer votes"),
 "Humor":             (.634, None, .689, .721, .760, .747, .022, "r/Jokes upvotes"),  # bound .022 (strict-merge mass .400); tick .005 drawn separately
 "Journalism":        (.672, None, .737, .778, .817, .823, .065, "BBC most-read"),  # bound .065 (mass .608); tick .005 drawn separately
 "Math":              (.575, None, .611, .640, .688, .654, .011, "math.SE votes"),
 "Creative\nwriting": (.609, None, .650, .665, .790, .792, .009, "story upvotes"),  # V rebased 2026-09-08 (matched pop); whisker .009 (U13 ext, cw round6 mass .367)
 "Peer\nreview":      (.695, None, .655, .724, .888, .884, .058, "citation pctile"),
}
def gap(v):
    V, Vn, VA, VAn, VAT, T = v[:6]
    artic = max(x for x in (V, Vn, VA, VAn) if x is not None)
    return max(x for x in (VA, VAn, VAT, T, V) if x is not None) - artic
FIELDS = sorted(D, key=lambda f: gap(D[f]))

plt.rcParams.update({"font.size": 11, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, ax = plt.subplots(figsize=(11.2, 4.0))
w = 0.24
for i, f in enumerate(FIELDS):
    V, Vn, VA, VAn, VAT, T, wk, lab = D[f]
    if i % 2 == 1:
        ax.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
    # V bar (+ V_new stack when it exists)
    ax.bar(i - w - .02, V, w, color=C_V, edgecolor="white", lw=.5, zorder=3)
    if Vn is not None and Vn > V:
        ax.bar(i - w - .02, Vn - V, w, bottom=V, color=C_VN,
               edgecolor="white", lw=.5, zorder=3)
    ax.text(i - w - .02, (Vn or V) + .006, f"{(Vn or V):.2f}".lstrip("0"),
            ha="center", fontsize=8.2, color="#26704a")
    # VA bar + VA_new stack + whisker
    ax.bar(i, VA, w, color=C_A, edgecolor="white", lw=.5, zorder=3)
    topA = VA
    if VAn is not None and VAn > VA:
        ax.bar(i, VAn - VA, w, bottom=VA, color=C_AN,
               edgecolor="white", lw=.5, zorder=3)
        topA = VAn
    ax.text(i, topA + .006, f"{topA:.2f}".lstrip("0"),
            ha="center", fontsize=8.2, color="#2a5879")
    if wk:
        x = i
        # solid = Good-Turing missing-value BOUND (uniform standard, every campaign cell)
        ax.plot([x, x], [topA, min(topA + wk, .99)], color="#2a5879", lw=1.2,
                zorder=4, linestyle="-")
        ax.plot([x - .09, x + .09], [min(topA + wk, .99)] * 2, color="#2a5879",
                lw=1.2, zorder=4, linestyle="-")
        if f in CALIBRATED:
            # dashed = calibrated terminal-regime realized gain (~.005), a POINT
            # ESTIMATE shown alongside the bound, never in place of it
            ax.plot([x - .13, x + .13], [topA + .005] * 2, color="#2a5879", lw=1.4,
                    zorder=5, linestyle=(0, (2, 1.4)))
    # fused VAT as its own bar (2026-08-19: no dense-T marker)
    if VAT is not None:
        ax.bar(i + w + .02, VAT, w, color=C_T, edgecolor="white", lw=.5,
               zorder=3, alpha=.88)
        ax.text(i + w + .02, VAT + .006, f"{VAT:.2f}".lstrip("0"),
                ha="center", fontsize=8.2, color="#2f1754")
    ax.text(i, .445, lab, ha="center", fontsize=7.6, color="#555")
ax.set_xticks(range(len(FIELDS)))
ax.set_xticklabels(FIELDS)
ax.set_ylim(.43, 1.0)
ax.set_ylabel("held-out AUC")
ax.axhline(.5, color="gray", lw=.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[
    Patch(color=C_V, label="Preferences predicted with verifiers"),
    Patch(color=C_A, label="+ Preferences predicted with judges"),
    Patch(color=C_T, label="+ Preferences predicted with dense models"),
], ncol=1, fontsize=8.2, loc="upper left", frameon=False,
   borderpad=.55, labelspacing=.45, handlelength=1.3)

# ---- gap annotation on the creative-writing group (2026-08-19 v3:
# both spans in the LEFT gutter, labels at the TOP with definitions) ---------
cw = FIELDS.index("Creative\nwriting")
V_cw, _, VA_cw, VAn_cw, VAT_cw = D["Creative\nwriting"][:5]
topA_cw = VAn_cw or VA_cw
gx = cw - w - .02 - w/2 - .10          # single annotation column, left gutter
AC = "#4a4a4a"
gst = dict(color=AC, lw=.7, ls=(0, (1, 2)), zorder=5, alpha=.85)
# dotted level guides out to the annotation column
ax.plot([gx - .02, cw - w - .02 + w/2], [V_cw, V_cw], **gst)
ax.plot([gx - .02, cw + w/2], [topA_cw, topA_cw], **gst)
ax.plot([gx - .02, cw + w + .02 + w/2], [VAT_cw, VAT_cw], **gst)
# stacked double-headed spans on one column
for y0, y1 in ((V_cw, topA_cw), (topA_cw, VAT_cw)):
    ax.annotate("", xy=(gx, y1), xytext=(gx, y0), zorder=5,
                arrowprops=dict(arrowstyle="<->", lw=1.0, color=AC,
                                shrinkA=1.5, shrinkB=1.5))
# top labels, stacked directly above the annotation column in span order
# (upper label = upper span); no leader lines
def gaplabel(xc, ytitle, ydef, title, definition):
    ax.text(xc, ytitle, title, ha="center", va="top", fontsize=10.5,
            style="italic", fontweight="bold", color=AC)
    ax.text(xc, ydef, definition, ha="center", va="top", fontsize=8.2,
            style="italic", color=AC)
gaplabel(gx, .998, .952, "articulation gap", "what is shared but resists statement")
gaplabel(gx, .898, .852, "verification gap", "what can be said but not checked")
plt.tight_layout()
plt.savefig("fig2_community_stacked.pdf", bbox_inches="tight")
print("wrote fig2_community_stacked.pdf; field order:", FIELDS)
