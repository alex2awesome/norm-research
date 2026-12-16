#!/usr/bin/env python3
"""Main-text Fig 2, THREE-EXEMPLAR half-page version (2026-08-20):
math / creative writing / peer review, community channel, unified-frame
numbers identical to the full chart (now in the appendix). The two gap labels
sit at the SAME vertical level at the top, each with a curved arrow to its gap
span on the creative-writing group ("anatomy of a ladder" reading key).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_V, C_A, C_AN, C_T = "#3a7d44", "#d99000", "#eec26a", "#c23b22"
AC = "#4a4a4a"

# field: (V, VA, VA_new, fused)  — community channel, unified ladder
D = {
 "Math":              (.575, .611, .640, .688),
 "Creative\nwriting": (.589, .650, .665, .790),
 "Peer\nreview":      (.695, .655, .724, .888),
}

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, ax = plt.subplots(figsize=(4.9, 3.35))
w = 0.24
for i, (f, (V, VA, VAn, VAT)) in enumerate(D.items()):
    ax.bar(i - w - .02, V, w, color=C_V, edgecolor="white", lw=.5, zorder=3)
    ax.text(i - w - .02, V + .008, f"{V:.2f}".lstrip("0"),
            ha="center", fontsize=7.8, color="#2c5e33")
    ax.bar(i, VA, w, color=C_A, edgecolor="white", lw=.5, zorder=3)
    top = VA
    if VAn and VAn > VA:
        ax.bar(i, VAn - VA, w, bottom=VA, color=C_AN,
               edgecolor="white", lw=.5, zorder=3)
        top = VAn
    ax.text(i, top + .008, f"{top:.2f}".lstrip("0"),
            ha="center", fontsize=7.8, color="#96660a")
    wk = {"Math": .011, "Peer\nreview": .058}.get(f)
    if wk:
        ax.plot([i, i], [top, top + wk], color="#96660a", lw=1.2, zorder=4)
        ax.plot([i - .075, i + .075], [top + wk] * 2, color="#96660a",
                lw=1.2, zorder=4)
    ax.bar(i + w + .02, VAT, w, color=C_T, edgecolor="white", lw=.5,
           zorder=3, alpha=.88)
    ax.text(i + w + .02, VAT + .008, f"{VAT:.2f}".lstrip("0"),
            ha="center", fontsize=7.8, color="#8a2a18")

# gap BRACKETS on the LEFT of the creative-writing group (2026-08-20)
V1, VA1, VAn1, VAT1 = D["Creative\nwriting"]
bx = 1 - w - .02 - w/2 - .09          # bracket column, CW left gutter
gst = dict(color=AC, lw=.7, ls=(0, (1, 2)), zorder=5, alpha=.85)
ax.plot([bx - .01, 1 - w - .02 + w/2], [V1, V1], **gst)
ax.plot([bx - .01, 1 + w/2], [VAn1, VAn1], **gst)
ax.plot([bx - .01, 1 + w + .02 + w/2], [VAT1, VAT1], **gst)
import numpy as np
def curly(y0, y1, x, w=.05):
    """Curly brace opening right, sharp cusp pointing LEFT at the midpoint."""
    ym = (y0 + y1) / 2
    u = np.linspace(0, 1, 90)
    prof = np.exp(-9 * u) - np.exp(-9 * (1 - u))   # hooks at ends, cusp at mid
    for a, b in ((y0, ym), (y1, ym)):
        yy = a + (b - a) * u
        ax.plot(x + w * prof, yy, color=AC, lw=1.3, zorder=6,
                solid_capstyle="round")
curly(V1, VAn1, bx)
curly(VAn1, VAT1, bx)

# labels + definitions on ONE level, WAVY arrows to the bracket centers
import numpy as np
def smooth_arrow(points, lw=.95):
    """Catmull-Rom spline through waypoints; arrowhead on the last segment."""
    P = np.array(points, dtype=float)
    ts = np.linspace(0, 1, 40)
    out = []
    for i in range(len(P) - 1):
        p0 = P[max(i - 1, 0)]; p1 = P[i]; p2 = P[i + 1]
        p3 = P[min(i + 2, len(P) - 1)]
        m1 = (p2 - p0) / 2; m2 = (p3 - p1) / 2
        for t in ts:
            h00 = 2*t**3 - 3*t**2 + 1; h10 = t**3 - 2*t**2 + t
            h01 = -2*t**3 + 3*t**2;    h11 = t**3 - t**2
            out.append(h00*p1 + h10*m1 + h01*p2 + h11*m2)
    out = np.array(out)
    ax.plot(out[:-6, 0], out[:-6, 1], color=AC, lw=lw, zorder=6,
            solid_capstyle="round")
    ax.annotate("", xy=tuple(out[-1]), xytext=tuple(out[-9]), zorder=6,
                arrowprops=dict(arrowstyle="-|>", lw=lw, color=AC))

YT, YD = .972, .932
from matplotlib.patches import FancyBboxPatch
for xc, fc, ec in ((.22, "#f5e7cf", "#c9b79b"), (1.52, "#f6ddd4", "#d8b3a6")):
    ax.add_patch(FancyBboxPatch((xc - .57, .856), 1.14, .150,
                 boxstyle="round,pad=0.012", linewidth=.7,
                 facecolor=fc, edgecolor=ec, zorder=4, mutation_aspect=.06))
ax.text(.22, YT, "verification gap", ha="center", va="center",
        fontsize=10.6, style="italic", fontweight="bold", color=AC, zorder=6)
ax.text(.22, YD, "what can be said\nbut not checked", ha="center", va="top",
        fontsize=9.0, style="italic", color=AC, linespacing=1.05, zorder=6)
ax.text(1.52, YT, "articulation gap", ha="center", va="center",
        fontsize=10.6, style="italic", fontweight="bold", color=AC, zorder=6)
ax.text(1.52, YD, "what is shared but\nresists statement", ha="center", va="top",
        fontsize=9.0, style="italic", color=AC, linespacing=1.05, zorder=6)
smooth_arrow([(.22, .845), (.185, .76), (.225, .672), (.32, .632),
              (bx - .058, (V1 + VAn1) / 2)])
smooth_arrow([(1.05, .845), (.68, .812), (.40, .772), (.295, .738),
              (.36, .7285), (bx - .056, (VAn1 + VAT1) / 2)])

ax.set_xticks(range(len(D)))
ax.set_xticklabels(list(D), fontsize=9)
ax.set_ylim(.45, 1.01)
ax.set_ylabel("held-out AUC", fontsize=9)
ax.axhline(.5, color="gray", lw=.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.set_xlim(-.6, 2.75)
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(color=C_V, label="verifiers"),
    Patch(color=C_A, label="+ judges"),
    Patch(color=C_T, label="+ dense models"),
], fontsize=7.6, loc="lower right", frameon=True, framealpha=.92,
   edgecolor="none", borderpad=.35, labelspacing=.35, handlelength=1.1)
plt.tight_layout()
plt.savefig(__file__.replace("make_fig2_exemplar.py", "fig2_exemplar.pdf"),
            bbox_inches="tight")
print("wrote fig2_exemplar.pdf")
