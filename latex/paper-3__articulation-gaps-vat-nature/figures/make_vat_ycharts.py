#!/usr/bin/env python3
"""Fig 2 family — the SAME eight fields three times, once per preference-variable
type (2026-07-27): verdict / expert curation / community vote. All tasks
except legal; patents included (the patents task, NOT claim-matching). Main body
gets one chart (currently verdict); the other two go to the appendix.

Cells: value bars where instruments ran; "---" where that preference type does
not exist (or is uncollected) for the field; italic notes + ellipsis for
queued/in-flight builds. Weak-harness V+A (May-2026 noah instrument floor,
verified ~.10-.15 below mature banks) drawn pale + dagger. Run registry:
notes/2026-07-27__vat-run-registry.md. Provenance: FIGURES.md.
Outputs: vat_bars_verdict.pdf / vat_bars_curation.pdf / vat_bars_community.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C_V, C_A, C_T = "#3a7d44", "#d99000", "#c9552e"
PEND = "#9a9a9a"

FIELDS = ["Creative writing", "Humor", "Journalism", "Peer review",
          "Regulatory\ncomments", "Patents", "Math", "Software code"]

# cell: (y-label, V, VA, flags{a_only,weak,tprov}, T, note)  |  None = "---"
CHARTS = {
    "verdict": {
        "Creative writing": ("book deal (Amazon KU)", .570, None, set(), None,
                             "mined-A null (.505); T queued"),
        "Humor": ("#HashtagWars staff picks", None, None, set(), None,
                  "12,734 labels downloaded;\ninstruments queued"),
        "Journalism": ("editorial pickup", .628, .648, {"a_only"}, .679, "T provisional"),
        "Peer review": ("accept / reject", .613, .690, set(), .753, None),
        "Regulatory\ncomments": ("received a response", .596, .635, set(), .808, None),
        "Patents": ("claim fell", .601, .626, set(), None, "T queued"),
        "Math": ("mathlib PR merged", .684, .680, set(), .770,
                 "T provisional; lean\nA-stack .689 (CV)"),
        "Software code": ("GitHub PR merged", .576, .592, set(), .584,
                          "T provisional (audited)"),
    },
    "curation": {
        "Creative writing": ("curated-venue pick", .570, None, set(), None,
                             "A bank queued"),
        "Humor": ("contest finalists vs\ncrowd-loved", .625, .651, set(), .625,
                  "bank $\\gtrsim$ dense; 2nd cell:\nprize tiers V$\\approx$0"),
        "Journalism": ("homepage placement", .593, .531, {"a_only", "weak"}, .824,
                       "outlet-held-out; T provisional"),
        "Peer review": ("best-paper awards", .681, None, set(), None,
                        "A bank queued; alt cell\noral/spotlight .55/.57/.59"),
        "Regulatory\ncomments": ("change made", .591, .594, set(), .622, None),
        "Patents": (None,) * 6,
        "Math": ("AoPS editorial\napproach", .706, None, set(), .769,
                       "V range .64--.71"),
        "Software code": ("editorial-approach\nmatch (AC/CC)", .500, .731, {"a_only"}, .690,
                          "bank $>$ dense here"),
    },
    "community": {
        "Creative writing": ("story upvotes", .496, .520, {"weak"}, .780,
                             "V+A: floor harness$^{\\dagger}$;\nT/A pools differ"),
        "Humor": ("caption crowd rating", .527, .649, set(), .563,
                  "bank $>$ dense; jokes cell\n.57/.56$^{\\dagger}$/.82p"),
        "Journalism": ("tweet engagement", None, None, set(), None,
                       "52K collected;\nlabeling queued"),
        "Peer review": ("citation percentile", .705, .761, set(), .871, None),
        "Regulatory\ncomments": ("comment co-signing", None, None, set(), None,
                                 "build queued"),
        "Patents": ("forward citations", None, None, set(), None, "build queued"),
        "Math": ("accepted$\\wedge$upvoted", .565, .673, set(), .794,
                       "vote-only rebuild queued"),
        "Software code": ("SO answer votes", None, None, set(), None,
                          "instrument queued"),
    },
}
# U13 missing-value UPPER WHISKER on VA bars (frozen 2026-08-19, see
# notes/2026-08-19__u13-va-missing-value-whisker-frozen.md):
#   len = max(0, VA_new - VA)_masterladder x M_A/(1-M_A), M_A = last-round
#   Track-A Good-Turing mass. UPPER BOUND under salience-first concavity.
# Only cells with BOTH a campaign mass and a mined (V+A)_new column qualify:
#   verdict/Journalism:  gain .063 (VA .681->.744) x .589/.411 = +.090
#   community/Peer:      gain .069 (VA .655->.724) x .456/.544 = +.058
#   community/Math:      gain .029 (VA .611->.640) x .283/.717 = +.011
# (whisker LENGTH from the canonical ladder frame, attached atop this chart's
#  VA bar — frames differ, declared here.)
WHISKER = {("verdict", "Journalism"): .090,
           ("community", "Peer review"): .058,
           ("community", "Math"): .011}

TPROV = {("verdict", "Journalism"), ("verdict", "Math"),
         ("verdict", "Software code"),
         ("curation", "Journalism"), ("curation", "Software code"),
         ("community", "Creative writing")}
# NOTE: cell->y mapping follows the dataset-grid slide (2026-07-27): math verdict =
# mathlib PR; N&C verdict = received-a-response; change-made = curation/revealed row.
TITLES = {"verdict": "decision-maker verdict",
          "curation": "expert curation",
          "community": "community vote / crowd attention"}

plt.rcParams.update({"font.size": 11, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})


def draw(chart_key):
    cells = CHARTS[chart_key]
    n = len(FIELDS)
    w = 0.24
    fig, ax = plt.subplots(figsize=(11.8, 4.15))
    for i in range(n):
        if i % 2 == 1:
            ax.axvspan(i - .5, i + .5, color="#000000", alpha=.025, zorder=0)

    def vlabel(xi, v, color):
        ax.text(xi, v + .006, f"{v:.2f}".lstrip("0"), ha="center", va="bottom",
                fontsize=8.2, color=color)

    xlabels = []
    for i, field in enumerate(FIELDS):
        yt, V, VA, flags, T, note = cells[field]
        if yt is None:
            xlabels.append(field.replace("\\&", "&") + "\n—")
            ax.text(i, .47, "—", ha="center", fontsize=13, color="#c9c9c9")
            continue
        xlabels.append(f"{field}\n{yt}".replace("\\&", "&"))
        flags = flags or set()
        if V is not None:
            ax.bar(i - w, V, w, color=C_V, edgecolor="white", lw=.5, zorder=3)
            vlabel(i - w, V, "#2c5e33")
        if VA is not None:
            kw = dict(color=C_A, edgecolor="white", lw=.5, zorder=3)
            if "a_only" in flags:
                kw.update(hatch="////")
            if "weak" in flags:
                kw.update(alpha=.6)
            ax.bar(i, VA, w, **kw)
            vlabel(i, VA, "#96660a")
            wl = WHISKER.get((chart_key, field))
            if wl:
                top = min(VA + wl, .99)
                ax.plot([i, i], [VA, top], color="#96660a", lw=1.1, zorder=4)
                ax.plot([i - w * .35, i + w * .35], [top, top], color="#96660a",
                        lw=1.1, zorder=4)
        if T is not None:
            kw = dict(color=C_T, edgecolor="white", lw=.5, zorder=3)
            if (chart_key, field) in TPROV:
                kw.update(hatch="////", alpha=.9)
            ax.bar(i + w, T, w, **kw)
            vlabel(i + w, T, "#8d3a20")
            if VA is not None:
                d = T - VA
                ax.text(i + w + .01, max(T, VA) + .027,
                        f"$\\Delta$ {d:+.2f}".replace("+0.", "+.").replace("-0.", "−."),
                        ha="center", fontsize=8.8,
                        color=C_T if d > .005 else "#777777", fontweight="bold")
        if note:
            drawn = [v for v in (V, VA, T) if v is not None]
            ax.text(i, (max(drawn) + .047) if drawn else .565, note,
                    ha="center", fontsize=7.0, color=PEND, style="italic")
            if not drawn:
                ax.text(i, .458, "$\\cdots$", ha="center", fontsize=11, color=PEND)
            elif T is None:
                ax.text(i + w, .458, "$\\cdots$", ha="center", fontsize=11, color=PEND)

    ax.axhline(.5, color="#444444", lw=.7, ls=(0, (4, 3)), zorder=2)
    ax.text(-.62, .503, "chance", ha="left", va="bottom", fontsize=7.8, color="#555555")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(xlabels, fontsize=8.7)
    ax.set_ylabel("held-out AUC", fontsize=10.5)
    ax.set_ylim(.445, .95)
    ax.set_xlim(-.65, n - .35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, lw=.35, color="#e4e4e4")
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, labelsize=9)
    ax.text(.005, 1.035, "V — programmatic verifiers", transform=ax.transAxes,
            fontsize=9.4, color=C_V, fontweight="bold")
    ax.text(.225, 1.035, "V+A — + articulated criteria", transform=ax.transAxes,
            fontsize=9.4, color=C_A, fontweight="bold")
    ax.text(.45, 1.035, "T — dense bound (Llama-8B; ModernBERT for code cells)", transform=ax.transAxes,
            fontsize=9.4, color=C_T, fontweight="bold")
    ax.text(.665, 1.035, f"$y$ = {TITLES[chart_key]}", transform=ax.transAxes,
            fontsize=9.4, color="#333333", style="italic")
    fig.tight_layout(pad=.4)
    out = __file__.replace("make_vat_ycharts.py", f"vat_bars_{chart_key}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


for k in CHARTS:
    draw(k)
