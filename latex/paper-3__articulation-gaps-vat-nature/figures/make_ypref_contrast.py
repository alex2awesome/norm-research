#!/usr/bin/env python3
"""Fig: the seam depends on WHICH preference you measure (hole-b figure).

Two within-domain multi-y contrasts, same instruments held fixed, only y changes.
Panel (a) academia: verdict / curation / revealed on ICLR papers; the shaded pair
(curation, revealed) is the strict apples-to-apples set (identical 2,202 papers).
Panel (b) notice & comment: outcome / agreement / responded on the same comments
(strict-common outcome&agree = 4,764), frozen GroupKFold design.

Numbers verbatim from datasets/peer-review/vat_3y/vat_3y_results.json and
datasets/notice-and-comment/v4/nc_multiy_results.json (2026-07-23 / 2026-07-26).
Palette (paper-wide): V green, A amber, V+A orange.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_V, C_A, C_VA = "#3a7d44", "#d99000", "#c9552e"

acad = {  # full-pool nested ladder
    "labels": ["verdict\n(committee\naccept/reject)", "curation\n(oral / spotlight)",
               "revealed\n(citation pctile)"],
    "V": [.613, .550, .705], "A": [.683, .563, .751], "VA": [.690, .567, .761],
    # strict apples-to-apples (identical 2,202 papers), curation & revealed only
    "a2a": {"idx": [1, 2], "V": [.516, .706], "A": [.538, .760], "VA": [.548, .769]},
}
nc = {
    "labels": ["outcome\n(change made)", "agreement\n(agency agrees)",
               "responded\n(gets a response)"],
    "V": [.591, .600, .596], "A": [.595, .524, .624], "VA": [.594, .551, .635],
}

plt.rcParams.update({"font.size": 11, "axes.linewidth": .8,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), sharey=True)

for ax, d, title in ((axes[0], acad, "Academia (ICLR papers)"),
                     (axes[1], nc, "Notice & comment (public comments)")):
    x = np.arange(3)
    for key, c, lbl, mk in (("V", C_V, "V — verifiers", "s"),
                            ("A", C_A, "A — articulated criteria", "o"),
                            ("VA", C_VA, "V+A", "D")):
        ax.plot(x, d[key], "-", color=c, lw=1.6, alpha=.85, zorder=3)
        ax.scatter(x, d[key], s=42, color=c, marker=mk, zorder=4, label=lbl)
    if "a2a" in d:
        xa = np.array(d["a2a"]["idx"], dtype=float)
        for key, c in (("V", C_V), ("A", C_A), ("VA", C_VA)):
            ax.plot(xa, d["a2a"][key], ":", color=c, lw=1.4, zorder=3)
            ax.scatter(xa, d["a2a"][key], s=34, facecolors="white",
                       edgecolors=c, marker="o", lw=1.4, zorder=4)
        ax.annotate("open markers: identical\n2,202 papers, only $y$ changes",
                    xy=(1.25, .512), fontsize=8.6, color="#555555", ha="left")
    ax.axhline(.5, color="#333333", lw=.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"], fontsize=9.4)
    ax.set_title(title, fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, lw=.4, color="#e2e2e2")
    ax.set_axisbelow(True)
    ax.set_xlim(-.35, 2.35)

axes[0].set_ylabel("held-out grouped AUC")
axes[0].set_ylim(.48, .80)
axes[0].legend(loc="upper left", frameon=False, fontsize=9.3, handlelength=1.4)
axes[1].annotate("A collapses for agreement-y\nwhile V holds — the seam\ninverts within one domain",
                 xy=(1.03, .530), xytext=(1.08, .69), fontsize=8.8, color="#444444",
                 arrowprops=dict(arrowstyle="-", lw=.7, color="#888888"))

fig.tight_layout(pad=.5)
out = __file__.replace("make_ypref_contrast.py", "ypref_contrast.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
