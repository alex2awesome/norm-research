#!/usr/bin/env python3
"""Top-features as a faceted horizontal-bar importance plot (SHAP-summary-bar
style): one panel per field, features sorted by univariate lift over chance
(AUC - .50), bars colored by family (V green / A amber), value at bar end.
Non-AUC mechanistic checks (code's certified odds ratio; CW's codegen rhos)
appear as in-panel annotations rather than fake bars. One y per panel.
Sources: certified fleet (code); mature 364-bank caption run n=10,893 (humor);
cells-DB per-aspect AUCs (CW n~90; math n=174-517; code n=418-744)."""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_V, C_A = "#3a7d44", "#d99000"

PANELS = [
    ("Software code", "$y$: PR merged", [
        ("A", "change / commit communication quality", .57),
        ("A", "commit message structure and content", .57),
        ("A", "small, focused, reviewable changes", .56),
    ], "strongest $V$ is mechanical, not an AUC:\nthe patch introduces no pass$\\to$fail regressions\ncertified merge odds ratio 1.21 ($p{=}7{\\times}10^{-5}$);\nthe fail$\\to$pass direction is null (MH $\\approx$1.06)"),
    ("Humor", "$y$: caption crowd rating", [
        ("A", "virality / shareability drivers", .61),
        ("A", "laugh yield and impact", .61),
        ("A", "misdirection and reveal design", .61),
        ("V", "all 16 surface checks, jointly", .53),
    ], None),
    ("Creative writing", "$y$: story upvotes", [
        ("A", "contrast and juxtaposition to heighten effect", .68),
        ("A", "read-aloud flow and pacing", .63),
        ("A", "reader momentum / page-turnability", .60),
    ], "best codegen'd $V$ checks: compositional design\n$\\rho{=}.16$; worldbuilding specificity $\\rho{=}.13$"),
    ("Math", "$y$: answer accepted", [
        ("A", "line-by-line justifiability, gap-aware", .66),
        ("A", "elegance and beauty of proofs", .66),
        ("A", "logical correctness, rigor, completeness", .65),
        ("V", "deterministic text + structure checks, jointly", .57),
    ], None),
]

plt.rcParams.update({"font.size": 10, "axes.linewidth": .6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(2, 2, figsize=(11.6, 5.6))

for ax, (field, ylab, feats, note) in zip(axes.flat, PANELS):
    feats = sorted(feats, key=lambda t: t[2])
    for i, (fam, name, v) in enumerate(feats):
        c = C_V if fam == "V" else C_A
        ax.barh(i, v - .5, left=0, height=.58, color=c, alpha=.88,
                edgecolor="white", lw=.4, zorder=3)
        ax.text(v - .5 + .004, i, f"{v:.2f}".lstrip("0"), va="center",
                fontsize=9, fontweight="bold", color=c)
        ax.text(-.006, i, "\n".join(textwrap.wrap(name, 40)[:2]), va="center",
                ha="right", fontsize=8.3, color="#333333", linespacing=.95)
    if note:
        ax.text(.205, -0.85, note, fontsize=7.6, color=C_V, style="italic",
                ha="right", va="top", linespacing=1.3)
    ax.axvline(0, color="#444444", lw=.9)
    ax.set_xlim(0, .21)
    ax.set_ylim(-2.4 if note else -.7, len(feats) - .3)
    ax.set_yticks([])
    ax.set_xticks([0, .05, .1, .15, .2])
    ax.set_xticklabels(["chance", "+.05", "+.10", "+.15", "+.20"], fontsize=8)
    ax.xaxis.grid(True, lw=.35, color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=2.2)
    ax.set_title(field, fontsize=11, loc="left", fontweight="bold",
                 color="#222222")
    ax.text(1.0, 1.03, ylab, transform=ax.transAxes, ha="right", fontsize=8.6,
            style="italic", color="#888888")

axes[1][0].set_xlabel("univariate AUC lift over chance", fontsize=9.5)
axes[1][1].set_xlabel("univariate AUC lift over chance", fontsize=9.5)
h = [plt.Rectangle((0, 0), 1, 1, color=C_V), plt.Rectangle((0, 0), 1, 1, color=C_A)]
axes[0][1].legend(h, ["verifiable check $V$", "articulated criterion $A$"],
                  loc="lower right", frameon=False, fontsize=8.6,
                  handlelength=1.1, handleheight=.9)

fig.tight_layout(pad=.8, w_pad=2.4)
out = __file__.replace("make_topfeatures_fig.py", "topfeatures_fig.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
