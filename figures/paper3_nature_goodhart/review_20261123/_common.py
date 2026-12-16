"""Shared helpers for the review figures of 2026-11-23 (results of 14 to 23 November; for author review, not in the paper).
Style: ../nature_style.py (Nature figure guide: 89 or 183 mm wide, Arial 5 to 7 pt, 0.5 pt axes, no gridlines, text never coloured).
Every figure script calls save(fig, name, title, caption, sources): it writes <name>.pdf (vector, editable text), <name>.png (600 dpi),
<name>.preview.png (200 dpi) and <name>.json (title, caption, source files), which the gallery page index.html is built from.
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nature_style as NS
from nature_style import MM, W1, W2, HMAX, INK, MID, LIGHT, RULE, A_COL, T_COL, F_COL, V_COL, T_MID, T_TINT, HUM
NS.apply()
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
A_TINT = "#BDCFDB"                                # tint of the articulated blue (paper palette)
# Seven fields in the order and with the names of the paper's Figure 1: (key used in the result files, name shown)
FIELDS = [("Math", "Math"), ("Coding", "Code"), ("Journalism", "Journalism"), ("Law & policy", "Law"), ("Humor", "Humor"), ("Academia", "Peer Review"), ("Fiction", "Creative Writing")]
FIELD_NAME = dict(FIELDS); FIELD_ORDER = [k for k, _ in FIELDS]


def panel(ax, letter, dx=-.16, dy=1.04): NS.panel(ax, letter, dx, dy)


def note(ax, text, x=.0, y=-.22, **kw):
    """small grey explanatory line under or inside a panel (axes coordinates)"""
    ax.text(x, y, text, transform=ax.transAxes, fontsize=5.5, color=MID, va="top", ha="left", linespacing=1.3, **kw)


def forest(ax, y, est, lo, hi, color=INK, ms=14, marker="o", fill=True, lw=.7, zorder=3):
    """point estimates with interval whiskers on a horizontal axis; y, est, lo, hi are equal-length sequences"""
    y, est, lo, hi = map(np.asarray, (y, est, lo, hi))
    ax.hlines(y, lo, hi, color=color, lw=lw, zorder=zorder)
    ax.scatter(est, y, s=ms, marker=marker, facecolor=color if fill else "white", edgecolor=color, lw=.8, zorder=zorder + 1)


def dumbbell(ax, y, a, b, col_a, col_b, ms=14, line=LIGHT):
    """two values per row joined by a thin line (for example pretrained and post-trained)"""
    y, a, b = map(np.asarray, (y, a, b))
    ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=line, lw=1.0, zorder=2)
    ax.scatter(a, y, s=ms, facecolor=col_a, edgecolor="white", lw=.4, zorder=3); ax.scatter(b, y, s=ms, facecolor=col_b, edgecolor="white", lw=.4, zorder=4)


def bands(ax, groups, horizontal=True):
    """alternate very light bands behind groups of rows; groups = [(first, last)] in data coordinates"""
    for i, (a, b) in enumerate(groups):
        if i % 2 == 0: (ax.axhspan if horizontal else ax.axvspan)(a - .5, b + .5, color="#f4f4f4", lw=0, zorder=0)


def save(fig, name, title, caption, sources):
    assert fig.get_figheight() <= HMAX + 1e-6, "taller than a Nature page"
    for ext, dpi in (("pdf", None), ("png", 600), ("preview.png", 200)): fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig)
    json.dump(dict(name=name, title=title, caption=" ".join(caption.split()), sources=list(sources)), open(os.path.join(HERE, f"{name}.json"), "w"), indent=1)
    print("wrote", os.path.join(HERE, name + ".pdf"))
