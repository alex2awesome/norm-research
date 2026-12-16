#!/usr/bin/env python3
"""For author review (not in the paper): the preference plane with one average vector per domain.
Top row: human-written held-out items, 15 tasks in 7 domains, best of 16. Bottom row: generated candidates
(open-model generators), best of 12 within prompt: the first three pools plus every task of the pool extension
(rung2/pools_ext, results/goodhart_v2/pool_plane_ext.json). Columns: the model that makes the pick.
Each arrow runs from the average item (origin) to the mean pick over the tasks of one domain; small markers are tasks.
Data: methods/taste_decomposition/results/goodhart_v2/{plane_summary,pool_plane_genonly,pool_plane_ext}.json
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
import nature_style as NS                      # 2026-11-17: Nature figure guide (Arial, no gridlines, text never coloured)
from nature_style import MM, INK, MID as MUTED
NS.apply()
# domain -> (colour [Okabe-Ito], marker, human-written tasks, generated pools [first three: pool_plane_genonly keys; ext: task names])
DOM = {
    "Coding":       ("#0072B2", "o", ["code_v3"], ["so_accepted", "so_votes", "so_bounty"]),
    "Math":         ("#D55E00", "s", ["aops_curation", "mathse_accepted_verdict", "mathse_vote_score"], ["mathse", "aops_curation", "mathse_accepted_verdict"]),
    "Law & policy": ("#009E73", "^", ["nc_agree", "nc_outcome", "nc_responded"], ["nc_responded", "nc_outcome", "nc_agree"]),
    "Academia":     ("#CC79A7", "D", ["peer_curation", "peer_revealed", "peer_verdict"], ["peer_verdict", "peer_curation", "peer_revealed"]),
    "Journalism":   ("#E69F00", "v", ["homepage_curation_storygrouped", "press_verdict"], ["press_verdict", "bbc_mostread", "journalism_tweets", "homepage_curation_storygrouped"]),
    "Fiction":      ("#56B4E9", "P", ["cw_community"], ["CW402", "cw_wigleaf_curation", "kindle_scout", "rr_community", "chandra_cw_v2"]),
    "Humor":        ("#555555", "X", ["hashtagwars_verdict", "jokes_community"], ["jokes", "hashtagwars_verdict", "jokes_removal_v2", "chandra_humor_v2", "si_v2"]),
}
PL = J("plane_summary.json"); G = J("pool_plane_genonly.json"); GX = J("pool_plane_ext.json")
# 2026-11-16: the generated tasks of a domain = its first-three pools (listed above) plus EVERY task of pool_plane_ext.json filed under
# that domain, so a task added to the extension appears here without an edit; a listed task that is not in the file is an error.
_listed = {q for d in DOM.values() for q in d[3]}
assert all(q in G or q in GX for q in _listed), sorted(q for q in _listed if q not in G and q not in GX)
assert all(r["domain"] in DOM for r in GX.values()), sorted({r["domain"] for r in GX.values()} - set(DOM))
DOM = {d: (col, mk, tasks, [q for q in pool if q in G] + sorted(k for k, r in GX.items() if r["domain"] == d)) for d, (col, mk, tasks, pool) in DOM.items()}
GSET = os.environ.get("GEN_SET", "open")     # pools_ext readout set: open | codex | all


def gen_pick(pool, m):
    if pool in G:                                   # the first three pools have open-model generators only
        return G[pool]["gen_only"][GEN[m]] if GSET == "open" else None
    if pool in GX and GSET in GX[pool]:
        return GX[pool][GSET][GEN[m]]
    return None
assert sorted(t for d in DOM.values() for t in d[2]) == sorted(PL), "every task must sit in exactly one domain"
MODELS = (("VA", "Pick of the articulated model"), ("T", "Pick of the dense model"), ("VAT", "Pick of the fused model"))
GEN = {"VA": "VA_pick", "T": "dense_pick"}


def vec(ax, pts, col, mk):
    P = np.array(pts); mu = P.mean(0)
    if len(P) > 1: ax.scatter(P[:, 0], P[:, 1], s=7, marker=mk, color=col, alpha=.4, lw=0, zorder=3)
    ax.annotate("", xy=mu, xytext=(0, 0), zorder=4,
                arrowprops=dict(arrowstyle="-|>,head_length=.45,head_width=.2", color=col, lw=1.0, shrinkA=0, shrinkB=1.5))
    ax.scatter(*mu, s=20, marker=mk, color=col, edgecolor="white", lw=.5, zorder=5)
    return mu


fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 125 * MM), sharex=True, sharey=True)
out = {}
for r in range(2):
    for c, (m, title) in enumerate(MODELS):
        ax = axes[r, c]
        if r == 1 and m == "VAT":
            ax.axis("off"); continue
        ax.axhline(0, color=INK, lw=.5, zorder=1); ax.axvline(0, color=INK, lw=.5, zorder=1)
        ax.set_xlim(-.2, 2.0); ax.set_ylim(-1.0, 2.0); ax.set_xticks([0, .5, 1, 1.5, 2]); ax.set_yticks([-1, 0, 1, 2])
        for d, (col, mk, tasks, pool) in DOM.items():
            if r == 0:
                pts = [(PL[t]["curves"][m]["16"]["d_a"], PL[t]["curves"][m]["16"]["d_tau"]) for t in tasks]
            else:
                es = [e for e in (gen_pick(q, m) for q in pool) if e]
                if not es:
                    continue
                pts = [(e["a"]["mean"], e["tau"]["mean"]) for e in es]
            out[f"{'human' if r == 0 else 'generated'}|{m}|{d}"] = [round(float(x), 2) for x in vec(ax, pts, col, mk)]
        if r == 0: ax.set_title(title, fontsize=7, loc="left", pad=4)
        if r == 1 or (r == 0 and m == "VAT"):
            ax.set_xlabel("Articulated value of the pick (s.d.)"); ax.tick_params(labelbottom=True)
for r, lab in enumerate(("Human-written items\nTacit value of the pick (s.d.)", "Generated candidates\nTacit value of the pick (s.d.)")):
    axes[r, 0].set_ylabel(lab)
for lab, ax in zip("abcde", [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]):
    ax.text(-.04, 1.035, lab, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
# legend in the empty slot
N_GEN = sum(1 for d in DOM.values() for q in d[3] if gen_pick(q, "VA"))
lax = axes[1, 2]
h = [Line2D([0], [0], color=col, marker=mk, markersize=4.5, markeredgecolor="white", markeredgewidth=.4, lw=1.0, label=d)
     for d, (col, mk, _, _) in DOM.items()]
leg = lax.legend(handles=h, title="Field", loc="upper left", bbox_to_anchor=(.02, .98), frameon=False, fontsize=6.5,
                 title_fontsize=7, handlelength=2.0, labelspacing=.55, alignment="left")
leg.get_title().set_fontweight("bold")
lax.text(.02, .26, "Arrow: mean pick over the tasks of a field,\nfrom the average item (origin).\nSmall markers: individual tasks.\n"
         f"Human-written: 15 tasks, best of 16.\nGenerated: {N_GEN} tasks, best of 12 per prompt;\nthe fused model was not run on these.",
         transform=lax.transAxes, fontsize=6, color=MUTED, va="top", linespacing=1.35)
fig.subplots_adjust(left=.085, right=.99, top=.95, bottom=.085, wspace=.07, hspace=.16)
NS.save(fig, HERE, f"fig_goodhart_bydomain{'' if GSET == 'open' else '_' + GSET}")
print(json.dumps(out, indent=0))
