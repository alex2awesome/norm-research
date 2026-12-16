"""Shared figure style for the generated-text figures, following Nature's figure guide.

  width      89 mm (one column) or 183 mm (two columns); height at most 247 mm
  type       Arial (Helvetica where Arial is missing), 5 to 7 pt at final size; panel letters 8 pt bold lower case
  lines      0.5 pt axes and ticks, no box, no gridlines; reference lines 0.5 pt
  colour     the paper's palette (articulated blue, tacit purple, verifiable green); text is never coloured
  output     vector PDF with editable text (TrueType, fonttype 42) and a 600 dpi PNG for quick viewing
"""
import os
import matplotlib as mpl
from matplotlib import font_manager

MM = 1 / 25.4
W1, W2, HMAX = 89 * MM, 183 * MM, 247 * MM
INK, MID, LIGHT, RULE = "#1a1a1a", "#6e6e6e", "#b3b3b3", "#dedede"
A_COL, T_COL, F_COL, V_COL = "#417497", "#46237A", "#8A6BB8", "#369661"      # articulated, dense (tacit), fused, verifiable
T_MID, T_TINT, HUM = "#A590CF", "#DDD3EE", "#8c8c8c"


def apply():
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next(f for f in ("Arial", "Helvetica", "DejaVu Sans") if f in have)     # Arial first: its bold face is a separate file, so bold renders
    mpl.rcParams.update({
        "font.family": fam, "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelpad": 3,
        "legend.frameon": False, "lines.linewidth": 1.0, "lines.solid_capstyle": "butt", "axes.unicode_minus": True,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white", "figure.facecolor": "white"})
    return fam


def panel(ax, letter, dx=-.16, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, here, name):
    import matplotlib.pyplot as plt
    assert fig.get_figheight() <= HMAX + 1e-6, "taller than a Nature page"
    for ext, dpi in (("pdf", None), ("png", 600)):
        fig.savefig(os.path.join(here, f"{name}.{ext}"), dpi=dpi)
    plt.close(fig)
