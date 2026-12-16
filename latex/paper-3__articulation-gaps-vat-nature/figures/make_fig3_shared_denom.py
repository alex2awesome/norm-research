#!/usr/bin/env python3
"""Figure 3 (2026-09-03; extended 2026-09-11): BOTH shares on ONE denominator — % of the
task's total recoverable signal (best instrument, usually T/VAT):
  amber = articulable share  = (A_best - .5) / (best - .5)
  green = verifiable share   = (V - .5) / (best - .5)
Nested by construction (green <= amber <= 100); the amber-green band is the
articulable-but-not-verifiable slice; 100-amber is the tacit residual.
Every Table-4 row with the three tiers (V, an articulated model, a full model) is a point;
the 2026-09-11 extension adds Kindle Scout, RoyalRoad followers, r/Jokes removals, tweet
engagement and Style Invitational (n = 28). Faint small points are grouped-bootstrap draws of
each task's shares (methods/taste_decomposition/results/fig3_boot/<task>.json), recentred on
the quoted value; clouds exist where the draws could be made (see caption)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BOOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "methods", "taste_decomposition", "results", "fig3_boot"))
spec = importlib.util.spec_from_file_location(
    "vb", os.path.join(HERE, "make_verifiability_boxplots.py"))
vb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vb)

# best full-instrument AUC per (field, channel), from tab:master-results
# (max of T and VAT columns for the SAME cell the vb.CELLS tuple describes)
BEST = {
 ("Math", "verdict"): .644,            # math.SE accepted: T .644 > VAT .630
 ("Math", "curated"): .785,            # AoPS VAT
 ("Math", "community"): .688,          # math.SE votes VAT
 ("Coding", "verdict"): .692,          # GH PR merged VAT
 ("Coding", "curated"): .737,          # competitions (2026-09-29 Gemma bank): fused .737 > T .724 > VA .734
 ("Coding", "community"): .728,        # SO votes VAT
 ("Notice &\nComment", "verdict"): .832,   # N&C responded VAT
 ("Notice &\nComment", "curated"): .636,   # N&C rule change VAT
 ("Peer\nreview", "verdict"): .777,    # ICLR: T .777 > VAT .747
 ("Peer\nreview", "curated"): .639,    # spotlight VAT
 ("Peer\nreview", "community"): .888,  # citations VAT
 ("Journalism", "verdict"): .774,      # press pickup: T .774 > VAT .771
 ("Journalism", "curated"): .740,      # homepage VAT
 ("Journalism", "community"): .823,    # BBC most-read: T .823 > VAT .817
 ("Humor", "verdict"): .732,           # HashtagWars VAT
 ("Humor", "community"): .760,         # joke upvotes VAT
 ("Creative\nwriting", "curated"): None,   # Wigleaf: VA .605 > T .559 -> A-led
 ("Creative\nwriting", "community"): .792, # WP upvotes: T .792 > VAT .790
}
# bootstrap-draw file per vb.CELLS entry (closure cells: full joint draws)
DRAWS = {
 ("Math", "verdict"): "mathse_accepted_verdict", ("Math", "curated"): "aops_curation", ("Math", "community"): "mathse_vote_score",
 ("Coding", "verdict"): "code_v3",
 ("Notice &\nComment", "verdict"): "nc_responded", ("Notice &\nComment", "curated"): "nc_outcome",
 ("Peer\nreview", "verdict"): "peer_verdict", ("Peer\nreview", "curated"): "peer_curation", ("Peer\nreview", "community"): "peer_revealed",
 ("Journalism", "verdict"): "press_verdict", ("Journalism", "community"): "bbc_mostread",
 ("Humor", "verdict"): "hashtagwars_verdict", ("Humor", "community"): "jokes_community",
 ("Creative\nwriting", "community"): "cw_community",
}

DOM_MAP = {"Notice &\nComment": "Law", "Patents": "Law",
           "Coding": "Code"}

# cells NOT in vb.CELLS that have all three tiers (V, A_best, best), from
# tab:master-results: (field, channel, V, A_best, best_full, draws file or None)
EXTRA = [
 ("Math", "curated", .691, .723, .738, "mathse_bounty"),         # math.SE bounty (VAT .738); numerator-only draws
 ("Coding", "curated", .739, .787, .811, "so_bounty"),           # SO bounty (VAT .811); numerator-only draws
 ("Coding", "verdict", .639, .733, .764, "so_accepted"),         # SO accepted (VAT .764); numerator-only draws
 ("Humor", "verdict", .561, .714, .816, None),                   # macro-norm 5 humor subs (T .816); 5 groups, no cloud
 ("Creative\nwriting", "verdict", .551, .606, .889, None),       # macro-norm 4 long-form subs (T .889); 4 groups, no cloud
 # added 2026-09-11 (every remaining Table-4 row with a full model)
 ("Creative\nwriting", "verdict", .612, .744, .792, None),       # Kindle Scout (VAT .792); 3 groups, no cloud
 ("Creative\nwriting", "community", .610, .632, .699, None),     # RoyalRoad followers (T .699); no joint OOF
 ("Humor", "verdict", .603, .904, .923, None),                   # r/Jokes moderator removal (VAT .923); OOF file != quoted instrument
 ("Journalism", "community", .542, .600, .646, None),            # tweet engagement (VAT .646); no V OOF
 ("Humor", "curated", .596, .601, .624, None),                   # Style Invitational (T .624, VAT n/r); no OOF
 ("Patents", "verdict", .627, .668, .754, None),                 # Patent granted (VAT .754); withdrawn after the 2026-09-10 audit, KEPT in the figure (decision of 2026-09-10)
]

rows = []  # (domain, channel, artic_share%, verif_share%, draws-file)
for field, chs in vb.CELLS.items():
    dom = DOM_MAP.get(field, field)
    for ch, (V, VA, VAn) in chs.items():
        a_best = max(x for x in (V, VA, VAn) if x is not None)
        b = BEST[(field, ch)]
        best = max(a_best, b) if b else a_best
        rows.append((dom, ch, 100 * (a_best - .5) / (best - .5),
                     100 * (V - .5) / (best - .5), DRAWS.get((field, ch))))
for field, ch, V, a_best, b, df in EXTRA:
    dom = DOM_MAP.get(field, field)
    best = max(a_best, b)
    rows.append((dom, ch, 100 * (a_best - .5) / (best - .5),
                 100 * (V - .5) / (best - .5), df))


def load_draws(name):
    """-> (artic draws, verif draws) recentred on the quoted point later; None if absent"""
    if not name:
        return None
    f = os.path.join(BOOT, f"{name}.json")
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    if d.get("B", 0) < 50 or d.get("n_groups", 0) < 10:
        return None
    return (np.array([x["artic_share"] for x in d["draws"]]), np.array([x["verif_share"] for x in d["draws"]]),
            bool(d.get("numerator_only", False)))


clouds = {r[4]: load_draws(r[4]) for r in rows if r[4]}
n_cloud_full = sum(1 for v in clouds.values() if v and not v[2]); n_cloud_num = sum(1 for v in clouds.values() if v and v[2])

A_C, A_E = "#417497", "#2a5879"
V_C, V_E = "#369661", "#26704a"
doms = sorted({r[0] for r in rows},
              key=lambda d: -np.median([r[2] for r in rows if r[0] == d]))
chans = ["curated", "verdict", "community"]

plt.rcParams.update({"font.size": 10, "axes.linewidth": .7,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(10.6, 2.9),
                         gridspec_kw={"width_ratios": [7, 3.4], "wspace": .12})
W, OFF = .30, .19
for ax, groups, key in ((axes[0], doms, 0), (axes[1], chans, 1)):
    rng = np.random.default_rng(7)
    for vi, off, col, ecol in ((2, -OFF, A_C, A_E), (3, +OFF, V_C, V_E)):
        data = [[r[vi] for r in rows if r[key] == g] for g in groups]
        bp = ax.boxplot(data, positions=[i + off for i in range(len(groups))],
                        widths=W, patch_artist=True, whis=(0, 100),
                        medianprops=dict(color=ecol, lw=1.6),
                        flierprops=dict(marker=""), capwidths=.16)
        for p in bp["boxes"]:
            p.set_facecolor(col); p.set_alpha(.30); p.set_edgecolor(ecol)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(ecol); w.set_linewidth(.9)
        for i, g in enumerate(groups):
            sel = [r for r in rows if r[key] == g]
            xs = rng.normal(i + off, .035, len(sel))
            # bootstrap clouds: recentred on the quoted point, very light, small, translucent
            for x0, r in zip(xs, sel):
                c = clouds.get(r[4])
                if not c:
                    continue
                dr = c[0] if vi == 2 else c[1]
                dr = dr - dr.mean() + r[vi]
                ax.scatter(rng.normal(x0, .012, len(dr)), np.clip(dr, 0, 104), s=2.2, color=col,
                           alpha=.12, linewidths=0, zorder=3, rasterized=True)
            ax.scatter(xs, [r[vi] for r in sel], s=12, color=col, zorder=5, alpha=.9)
    for i in range(1, len(groups), 2):
        ax.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("\n", " ") for g in groups], fontsize=8.8,
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 105)
    ax.axhline(100, color="#bbb", lw=.7, ls=":")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.6)
    ax.set_xlim(-.6, len(groups) - .4)

axes[0].set_ylabel("discrimination share (%)", fontsize=9.6)
axes[0].set_title("by domain", fontsize=9.8, style="italic", color="#333", pad=3)
axes[1].set_title("by preference channel", fontsize=9.8, style="italic",
                  color="#333", pad=3)
axes[1].set_yticklabels([])
from matplotlib.patches import Patch
fig.legend(handles=[
    Patch(facecolor=A_C, alpha=.45, edgecolor=A_E, label="articulable share"),
    Patch(facecolor=V_C, alpha=.45, edgecolor=V_E, label="verifiable share"),
], frameon=False, fontsize=8.6, ncol=2, loc="lower center",
   bbox_to_anchor=(0.5, -0.30), handlelength=1.4, columnspacing=2.0)
plt.savefig(os.path.join(HERE, "fig3_shared_denom.pdf"), bbox_inches="tight", dpi=300)

print(f"n tasks = {len(rows)}; clouds: {n_cloud_full} full-draw, {n_cloud_num} numerator-only")
print("domain medians (artic / verif, % of recoverable):")
for d in doms:
    a = np.median([r[2] for r in rows if r[0] == d])
    v = np.median([r[3] for r in rows if r[0] == d])
    print(f"  {d.replace(chr(10), ' '):18s} {a:5.1f} / {v:5.1f}  (n={sum(r[0] == d for r in rows)})")
for c in chans:
    a = np.median([r[2] for r in rows if r[1] == c]); v = np.median([r[3] for r in rows if r[1] == c])
    print(f"  {c:18s} {a:5.1f} / {v:5.1f}  (n={sum(r[1] == c for r in rows)})")

# ---- channel-only panel (Figure 3 as a wrap figure; the by-domain panel moved to Figure 1, 2026-09-11) ----
figc, axc = plt.subplots(1, 1, figsize=(4.0, 2.9))
rng = np.random.default_rng(7)
for vi, off, col, ecol in ((2, -OFF, A_C, A_E), (3, +OFF, V_C, V_E)):
    data = [[r[vi] for r in rows if r[1] == g] for g in chans]
    bp = axc.boxplot(data, positions=[i + off for i in range(len(chans))], widths=W, patch_artist=True, whis=(0, 100),
                     medianprops=dict(color=ecol, lw=1.6), flierprops=dict(marker=""), capwidths=.16)
    for p in bp["boxes"]:
        p.set_facecolor(col); p.set_alpha(.30); p.set_edgecolor(ecol)
    for w in bp["whiskers"] + bp["caps"]:
        w.set_color(ecol); w.set_linewidth(.9)
    for i, g in enumerate(chans):
        sel = [r for r in rows if r[1] == g]; xs = rng.normal(i + off, .035, len(sel))
        for x0, r in zip(xs, sel):
            c = clouds.get(r[4])
            if not c:
                continue
            dr = (c[0] if vi == 2 else c[1]); dr = dr - dr.mean() + r[vi]
            axc.scatter(rng.normal(x0, .012, len(dr)), np.clip(dr, 0, 100), s=2.2, color=col, alpha=.12, linewidths=0, zorder=3, rasterized=True)
        axc.scatter(xs, [r[vi] for r in sel], s=12, color=col, zorder=5, alpha=.9, clip_on=False)
for i in range(1, len(chans), 2):
    axc.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
axc.set_xticks(range(len(chans))); axc.set_xticklabels(chans, fontsize=9)
axc.set_ylim(0, 100); axc.set_xlim(-.6, len(chans) - .4)   # strict cap at 100% (2026-09-11)
for sp in ("top", "right"):
    axc.spines[sp].set_visible(False)
axc.tick_params(axis="y", labelsize=8.6); axc.set_ylabel("% share of recoverable signal", fontsize=9)
figc.legend(handles=[Patch(facecolor=A_C, alpha=.45, edgecolor=A_E, label="articulable share"), Patch(facecolor=V_C, alpha=.45, edgecolor=V_E, label="verifiable share")],
            frameon=False, fontsize=8.4, ncol=2, loc="lower center", bbox_to_anchor=(0.55, -0.10), handlelength=1.4, columnspacing=1.6)
figc.savefig(os.path.join(HERE, "fig3_channels.pdf"), bbox_inches="tight", dpi=300)
print("wrote fig3_channels.pdf")
