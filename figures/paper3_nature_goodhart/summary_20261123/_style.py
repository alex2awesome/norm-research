"""Summary figures of 2026-11-23 (generated-text results of 12 to 23 November). ONE visual vocabulary for every figure in this folder.

SIZE     one column 89 mm wide (W1); 120 mm (WM) for two panels; 183 mm (W2) only for three panels. Height 55 to 75 mm. At most three panels.
TYPE     Arial 7 pt labels, 6 pt ticks, 5.5 to 6 pt notes; panel letters 8 pt bold lower case. TEXT IS NEVER COLOURED (ink or grey only).
         No title inside the figure: the one-line takeaway is passed to save() and shown above the figure in the gallery.
HUE      = whose judgement the plotted quantity is.
           purple  T      tacit value, the full model                    (dark T, light T_LIGHT, tint T_TINT)
           blue    A      the articulated model                         (dark A, light A_LIGHT)
           green   V      verifiable metrics (only if a figure needs them)
           ink / grey     people (annotators), human-written text, reference lines
           A share of human choices that side with a model takes that model's hue (siding with the full model = purple).
TINT     within purple: dark = closed-weight generators, light = open-weight generators. No other use of tint in one panel.
FILL     filled marker, solid line   = generated text
         hollow marker, dotted line  = human-written text
DASH     dashed line = the smallest tier of a model line (8B or smaller, or a vendor's smallest model). Nothing else is dashed.
MARKER   circle = one estimate; diamond = a pooled estimate over tasks or models; small faint dot or thin faint line = one task or one generator.
INTERVAL 95% bootstrap, a 0.7 pt line in the marker's colour, no caps.
REFERENCE a 0.5 pt ink line at zero (the human reference level) or at chance (50%). No gridlines, no boxes, no shading.
FIELDS   Figure 1's order and names: Math, Code, Journalism, Law, Humor, Peer Review, Creative Writing. New Yorker caption tasks are never plotted.
WORDS    the paper's: "articulated model" and "full model" (never criteria model, dense model), "articulated score", "tacit value"; "task" (not cell), "models" (not arms).

Use pt(), faint(), ref(), hline handles below instead of raw scatter / errorbar calls, so the vocabulary cannot drift.
save(fig, name, takeaway, caption, sources) writes <name>.pdf (vector, editable text), <name>.png (600 dpi), <name>.preview.png (200 dpi), <name>.json.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE); sys.path.insert(0, PARENT)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nature_style as NS
from nature_style import MM, W1, W2, HMAX, INK, MID, LIGHT, RULE
NS.apply()
WM = 120 * MM
T, T_LIGHT, T_TINT = "#46237A", "#A590CF", "#DDD3EE"          # tacit value, the full model
A, A_LIGHT = "#417497", "#A9C3D4"                              # the articulated model
V = "#369661"                                                  # verifiable metrics
HUMAN = "#4d4d4d"                                              # human-written text, annotators
DOT, DASH = (0, (1, 1.3)), (0, (3.2, 1.6))                     # dotted = human-written text; dashed = smallest tier
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
FIELDS = [("Math", "Math"), ("Coding", "Code"), ("Journalism", "Journalism"), ("Law & policy", "Law"), ("Humor", "Humor"), ("Academia", "Peer Review"), ("Fiction", "Creative Writing")]
FIELD_NAME = dict(FIELDS); FIELD_ORDER = [k for k, _ in FIELDS]
RETIRED = ("caption", "newyorker", "new_yorker")
keep = lambda task_key: not any(r in task_key.lower() for r in RETIRED)


def panel(ax, letter, dx=-.2, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def ref(ax, at=0.0, vertical=False):
    """the zero line (human reference level) or the chance line"""
    (ax.axvline if vertical else ax.axhline)(at, color=INK, lw=.5, zorder=1)


def pt(ax, x, y, lo=None, hi=None, hue=T, human=False, pooled=False, vertical_interval=True, s=18, zorder=4):
    """one estimate with its 95% interval. human=True: hollow marker (human-written text). pooled=True: diamond."""
    col = HUMAN if (human and hue is None) else hue
    if lo is not None:
        if vertical_interval: ax.plot([x, x], [lo, hi], color=col, lw=.7, zorder=zorder - 1, solid_capstyle="butt")
        else: ax.plot([lo, hi], [y, y], color=col, lw=.7, zorder=zorder - 1, solid_capstyle="butt")
    ax.scatter([x], [y], s=s * (1.25 if pooled else 1), marker="D" if pooled else "o", facecolor="white" if human else col, edgecolor=col, linewidth=.8, zorder=zorder)


def faint(ax, x, y, hue=T, human=False, s=5, alpha=.45, zorder=2):
    """one task or one generator behind a summary"""
    ax.scatter(x, y, s=s, marker="o", facecolor="white" if human else hue, edgecolor=hue, linewidth=.4, alpha=alpha, zorder=zorder)


def h_marker(label, hue=T, human=False, pooled=False):
    return Line2D([], [], ls="none", marker="D" if pooled else "o", markersize=4, markerfacecolor="white" if human else hue, markeredgecolor=hue, markeredgewidth=.8, label=label)


def h_line(label, hue=T, ls="-", lw=1.1):
    return Line2D([], [], color=hue, lw=lw, ls=ls, label=label)


def legend_below(fig, handles, ncol=2, y=.01, fontsize=6, **kw):
    return fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, y), ncol=ncol, handlelength=2.0, columnspacing=1.4, borderaxespad=0, fontsize=fontsize, **kw)


def save(fig, name, takeaway, caption, sources):
    assert fig.get_figheight() <= HMAX + 1e-6 and fig.get_figwidth() <= W2 + 1e-6, "larger than a Nature page"
    fig.savefig(os.path.join(HERE, name + ".pdf")); fig.savefig(os.path.join(HERE, name + ".png"), dpi=600); fig.savefig(os.path.join(HERE, name + ".preview.png"), dpi=220)
    json.dump(dict(name=name, takeaway=takeaway, caption=caption, sources=sources, width_mm=round(fig.get_figwidth() / MM), height_mm=round(fig.get_figheight() / MM)), open(os.path.join(HERE, name + ".json"), "w"), indent=1)
    plt.close(fig); print("saved", name)
