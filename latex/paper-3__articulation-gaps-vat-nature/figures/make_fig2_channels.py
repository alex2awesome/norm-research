#!/usr/bin/env python3
# SUPERSEDED 2026-09-12 by make_fig_ladders_all.py (all Table-4 tasks per channel, full model = max(T, VAT)).
# Running this script would overwrite fig2ch_verdict.pdf / fig2ch_curated.pdf with the old one-task-per-field charts.
"""Appendix channel ladders, unified frame (2026-08-20): the full Fig-2
community chart moves to the appendix joined by verdict + curated equivalents.
Values = notebook master-ladder dicts (2026-08-18 state) with ONE correction:
nc_outcome fused .657 was UNSOURCED -> F2-certified best_fused .636 (see
FIGURES.md 2026-08-20 round 7; never re-quote .657/.045).
Community panel keeps the U13 missing-mass whiskers + CW gap annotation
conventions of the main-text original (built by make_fig2_community.py, PDF
reused as-is); this script builds the verdict + curated PDFs. 2026-09-09 (whiskers unified across cells):
whiskers now drawn on EVERY cell with a sealed campaign (U13 extension harvest,
results/u13_extension_harvest.json): verdict press .090, hashtagwars .101,
N&C responded .013; curated spotlight .086, AoPS .001. ICLR verdict = campaign
exploratory/not sealed -> no whisker (n/e by rule). Peer verdict VAT .754->.747
(audit 2026-09-08: eval-select/test-report protocol value).
"""
# U13 bound whiskers: (chart, field) -> whisker length atop VA_new (or VA)
WHISKER = {("verdict", "Journalism"): .090, ("verdict", "Humor"): .101,
           ("verdict", "Notice &\nComment"): .013,
           ("curated", "Peer\nreview"): .086, ("curated", "Math"): .001}
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_V, C_A, C_AN, C_T = "#369661", "#417497", "#bdcfdb", "#46237a"

# field: (V, VA, VA_new, fused)   [dense-T omitted per main-fig convention]
VERDICT = {
 "Math":              (.591, .632, None, .630),
 "Coding":            (.550, .631, .638, .692),
 "Notice &\nComment": (.711, .775, .791, .832),
# "Patents":           (.627, .668, None, .754),  # WITHDRAWN 2026-09-10: label-conditional candidate set (gold ref appended to positives only)
 "Peer\nreview":      (.610, .654, .668, .747),   # VAT .754->.747 (protocol, audit 2026-09-08)
 "Journalism":        (.653, .681, .744, .771),
 "Humor":             (.569, .529, .703, .706),
}
CURATED = {
 "Math":              (.708, .771, .772, .785),
 "Coding":            (.743, .754, None, .754),
 "Notice &\nComment": (.591, .612, None, .636),   # fused CORRECTED (F2)
 "Peer\nreview":      (.531, .529, .589, .639),
 "Journalism":        (.643, .729, None, .740),
 "Creative\nwriting": (.573, .605, None, None),
}

plt.rcParams.update({"font.size": 11, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})

def chart(D, fname, key):
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    w = 0.24
    for i, (f, (V, VA, VAn, VAT)) in enumerate(D.items()):
        if i % 2 == 1:
            ax.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
        ax.bar(i - w - .02, V, w, color=C_V, edgecolor="white", lw=.5, zorder=3)
        ax.text(i - w - .02, V + .006, f"{V:.2f}".lstrip("0"),
                ha="center", fontsize=8.2, color="#26704a")
        ax.bar(i, VA, w, color=C_A, edgecolor="white", lw=.5, zorder=3)
        top = VA
        if VAn is not None and VAn > VA:
            ax.bar(i, VAn - VA, w, bottom=VA, color=C_AN,
                   edgecolor="white", lw=.5, zorder=3)
            top = VAn
        ax.text(i, top + .006, f"{top:.2f}".lstrip("0"),
                ha="center", fontsize=8.2, color="#2a5879")
        wk = WHISKER.get((key, f))
        if wk:  # Good-Turing missing-value BOUND (uniform standard across charts)
            ax.plot([i, i], [top, min(top + wk, .99)], color="#2a5879", lw=1.2, zorder=4)
            ax.plot([i - .09, i + .09], [min(top + wk, .99)] * 2, color="#2a5879", lw=1.2, zorder=4)
        if VAT is not None:
            ax.bar(i + w + .02, VAT, w, color=C_T, edgecolor="white", lw=.5,
                   zorder=3, alpha=.88)
            ax.text(i + w + .02, VAT + .006, f"{VAT:.2f}".lstrip("0"),
                    ha="center", fontsize=8.2, color="#2f1754")
    ax.set_xticks(range(len(D)))
    ax.set_xticklabels(list(D))
    ax.set_ylim(.43, .95)
    ax.set_ylabel("held-out AUC")
    ax.axhline(.5, color="gray", lw=.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color=C_V, label="Preferences predicted with verifiers"),
        Patch(color=C_A, label="+ Preferences predicted with judges"),
        Patch(color=C_T, label="+ Preferences predicted with dense models"),
    ], ncol=1, fontsize=8.2, loc="upper left", frameon=False)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight")
    print("wrote", fname)

chart(VERDICT, "fig2ch_verdict.pdf", "verdict")
chart(CURATED, "fig2ch_curated.pdf", "curated")
