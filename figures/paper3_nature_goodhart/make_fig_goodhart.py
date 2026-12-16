#!/usr/bin/env python3
"""Nature-format figure for the Goodhart analysis on generated text (draft for author review; not in the paper).
Double column (183 mm), Helvetica/Arial 7 pt, panel letters 8 pt bold, vector PDF + 600 dpi PNG.
Data: methods/taste_decomposition/results/goodhart_v2/ (pool_plane_genonly, pool_plane_summary,
plane_summary, direction_regress_*).  Panels are also written one by one (fig_goodhart_{a,b,c,d}).
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
A_COL, T_COL, F_COL, INK, MUTED, GRID = "#417497", "#46237A", "#8A6BB8", "#1b1f26", "#6b7280", "#e6e8ec"
fam = [f for f in ("Helvetica", "Arial", "DejaVu Sans") if any(x.name == f for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": fam[0], "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "legend.fontsize": 6.5})
MM = 1 / 25.4
SETS = [("CW402", "Stories", "o"), ("jokes", "Jokes", "D"), ("mathse", "Math Q&A", "^")]
G = J("pool_plane_genonly.json"); PP = J("pool_plane_summary.json"); PL = J("plane_summary.json")
DR = {s: J(f"direction_regress_{s}.json") for s, _, _ in SETS}
KLAB = ["4", "8", "16", "32", "64", "all"]


def base(ax, zero_h=True, zero_v=False):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=.4, zorder=0); ax.set_axisbelow(True)
    if zero_h: ax.axhline(0, color=INK, lw=.5, zorder=1)
    if zero_v: ax.axvline(0, color=INK, lw=.5, zorder=1)


def panel_a(ax):
    base(ax, zero_v=True)
    for s, lab, mk in SETS:
        e = G[s]["gen_only"]; ks = sorted(e["ladder"], key=int)
        x = np.array([e["ladder"][k]["a"] for k in ks]); y = np.array([e["ladder"][k]["tau"] for k in ks])
        ax.plot(np.r_[0, x], np.r_[0, y], color=A_COL, lw=.9, zorder=3)
        ax.scatter(x[:-1], y[:-1], s=9, marker=mk, facecolor="white", edgecolor=A_COL, lw=.7, zorder=4)
        ax.scatter(x[-1:], y[-1:], s=16, marker=mk, color=A_COL, zorder=5)
        ax.text(x[-1] + .04, y[-1] - .01, lab, color=INK, va="center", fontsize=6.5)
        d = e["dense_pick"]
        ax.plot([0, d["a"]["mean"]], [0, d["tau"]["mean"]], color=T_COL, lw=.9, zorder=3)
        ax.scatter([d["a"]["mean"]], [d["tau"]["mean"]], s=16, marker=mk, color=T_COL, zorder=5)
        ax.text(d["a"]["mean"] + .04, d["tau"]["mean"], lab, color=INK, va="center", fontsize=6.5)
    ax.text(.02, 1.33, "pick by the full dense model", color=T_COL, fontsize=6.5, fontweight="bold")
    ax.text(.03, -.60, "pick by the articulated model,\n4 criteria (open) to all (filled)", color=A_COL, fontsize=6.5, fontweight="bold", va="top")
    ax.set_xlim(-.1, 1.75); ax.set_ylim(-.95, 1.45)
    ax.set_xlabel("Articulated value of the pick (s.d.)"); ax.set_ylabel("Tacit value of the pick (s.d.)")


def panel_b(ax):
    base(ax)
    x = np.arange(6)
    for s, lab, mk in SETS:
        d = DR[s]["directions"]; ks = sorted(d, key=int)
        y = [d[k]["VAT"]["angle"] for k in ks]
        ax.plot(x, y, color=F_COL, lw=.9, zorder=3); ax.scatter(x, y, s=12, marker=mk, color=F_COL, zorder=4)
        ax.text(5.15, y[-1] + (2.2 if s == "jokes" else -2.2 if s == "mathse" else 0), lab, va="center", fontsize=6.5, color=INK)
        ya = [d[k]["VA"]["angle"] for k in ks]
        ax.plot(x, ya, color=A_COL, lw=.9, zorder=3); ax.scatter(x, ya, s=10, marker=mk, color=A_COL, zorder=4)
    dm = np.mean([DR[s]["dense_direction"]["angle"] for s, _, _ in SETS])
    ax.axhline(dm, color=T_COL, lw=.9, ls=(0, (4, 2)), zorder=2)
    ax.text(-.25, dm + 2, "full dense model", color=T_COL, fontsize=6.5, fontweight="bold")
    ax.text(-.25, 33, "fused model", color=F_COL, fontsize=6.5, fontweight="bold")
    ax.text(-.25, 7.5, "articulated model", color=A_COL, fontsize=6.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(KLAB); ax.set_xlim(-.4, 6.6); ax.set_ylim(-8, 68); ax.set_yticks([0, 15, 30, 45, 60])
    ax.set_yticklabels(["0°", "15°", "30°", "45°", "60°"])
    ax.set_xlabel("Criteria given to the model"); ax.set_ylabel("Direction of the model's ranking\n(0° = rubric only, 90° = tacit only)")


def panel_c(ax):
    base(ax)
    NA = ["2", "4", "8", "16", "32", "64", "128", "256"]; x = np.arange(len(NA))
    T = sorted(PL)
    M = np.array([[PL[t]["curves"]["VA"][n]["d_tau"] for n in NA] for t in T])
    ax.fill_between(x, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=MUTED, alpha=.18, lw=0, zorder=2)
    ax.plot(x, np.median(M, 0), color=MUTED, lw=.9, zorder=3)
    ax.text(7.15, np.median(M, 0)[-1] + .06, "Human-written\n(15 tasks)", color=MUTED, va="center", fontsize=6.5)
    for s, lab, mk in SETS:
        y = np.array([G[s]["pressure_generated"][n]["VA_pick_tau"] for n in NA])
        lo = np.array([PP[s]["pressure"]["VA"][n]["tau_ci"][0] for n in NA]); hi = np.array([PP[s]["pressure"]["VA"][n]["tau_ci"][1] for n in NA])
        ax.fill_between(x, lo, hi, color=A_COL, alpha=.13, lw=0, zorder=2)
        ax.plot(x, y, color=A_COL, lw=.9, zorder=3); ax.scatter(x, y, s=10, marker=mk, color=A_COL, zorder=4)
        ax.text(7.15, y[-1] + (.07 if s == "mathse" else -.07 if s == "jokes" else 0), lab, va="center", fontsize=6.5, color=INK)
    ax.text(-.2, -1.62, "generated text", color=A_COL, fontsize=6.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(NA); ax.set_xlim(-.4, 9.3); ax.set_ylim(-1.85, .15)
    ax.set_xlabel("Selection pressure (best of $n$ by the articulated model)"); ax.set_ylabel("Tacit value of the pick (s.d.)")


def panel_d(ax):
    base(ax, zero_h=False, zero_v=True)
    ys = [2, 1, 0]
    for (s, lab, mk), y in zip(SETS, ys):
        e = G[s]["gen_only"]
        for off, key, col in ((.14, ("VA_pick", "tau"), A_COL), (-.14, ("dense_pick", "alpha"), T_COL)):
            v = e[key[0]][key[1]]
            ax.plot(v["ci"], [y + off] * 2, color=col, lw=1.1, zorder=3, solid_capstyle="butt")
            ax.scatter([v["mean"]], [y + off], s=18, marker=mk, color=col, zorder=4)
    ax.set_yticks(ys); ax.set_yticklabels([l for _, l, _ in SETS]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-.6, 2.95); ax.set_xlim(-.9, .6)
    ax.text(-.88, 2.62, "articulated model's pick:\ntacit value", color=A_COL, fontsize=6.5, fontweight="bold", va="center")
    ax.text(.58, 2.62, "dense model's pick:\narticulated remainder", color=T_COL, fontsize=6.5, fontweight="bold", va="center", ha="right")
    ax.set_xlabel("Value of the pick on the axis the selector cannot see (s.d.)")


PAN = [("a", panel_a), ("b", panel_b), ("c", panel_c), ("d", panel_d)]
fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 135 * MM))
for (lab, fn), ax in zip(PAN, axes.ravel()):
    fn(ax); ax.text(-.19, 1.06, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")
fig.subplots_adjust(left=.085, right=.985, top=.955, bottom=.075, wspace=.33, hspace=.36)
for ext, dpi in (("pdf", None), ("png", 600)):
    fig.savefig(os.path.join(HERE, f"fig_goodhart.{ext}"), dpi=dpi)
plt.close(fig)
for lab, fn in PAN:
    f, ax = plt.subplots(figsize=(89 * MM, 68 * MM)); fn(ax); f.subplots_adjust(left=.17, right=.97, top=.96, bottom=.15)
    for ext, dpi in (("pdf", None), ("png", 600)): f.savefig(os.path.join(HERE, f"fig_goodhart_{lab}.{ext}"), dpi=dpi)
    plt.close(f)
print("ok")
