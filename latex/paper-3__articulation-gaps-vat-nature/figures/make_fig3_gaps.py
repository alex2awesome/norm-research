#!/usr/bin/env python3
"""Figure 3 variant (2026-09-11): instead of shares of recoverable
discrimination, boxplots of the two GAPS in AUC units, on the same 23 tasks
as fig3_shared_denom.py:
  articulability gap = best full-text instrument - best articulated arm
                       (max(T, VAT) - max(V, VA, VA_new)); 0 where the
                       articulated arm is itself the best instrument
  verifiability gap  = best articulated arm - V
Left panel by domain, right panel by preference channel. NOT in the paper;
written to figures/fig3_gaps.pdf and .png for inspection."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("f3", os.path.join(HERE, "make_fig3_shared_denom.py"))
f3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f3)

rows = []  # (domain, channel, artic_gap, verif_gap)
for field, chs in f3.vb.CELLS.items():
    dom = f3.DOM_MAP.get(field, field)
    for ch, (V, VA, VAn) in chs.items():
        a_best = max(x for x in (V, VA, VAn) if x is not None)
        b = f3.BEST[(field, ch)]; best = max(a_best, b) if b else a_best
        rows.append((dom, ch, best - a_best, a_best - V))
for field, ch, V, a_best, b in f3.EXTRA:
    dom = f3.DOM_MAP.get(field, field); best = max(a_best, b)
    rows.append((dom, ch, best - a_best, a_best - V))

A_C, A_E = "#c9552e", "#7a3b26"   # articulability gap
V_C, V_E = "#3a7d44", "#2c5e33"   # verifiability gap
doms = sorted({r[0] for r in rows}, key=lambda d: -np.median([r[2] for r in rows if r[0] == d]))
chans = ["curated", "verdict", "community"]
plt.rcParams.update({"font.size": 10, "axes.linewidth": .7, "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.0), gridspec_kw={"width_ratios": [7, 3.4], "wspace": .12})
W, OFF = .30, .19
for ax, groups, key in ((axes[0], doms, 0), (axes[1], chans, 1)):
    rng = np.random.default_rng(7)
    for vi, off, col, ecol in ((2, -OFF, A_C, A_E), (3, +OFF, V_C, V_E)):
        data = [[r[vi] for r in rows if r[key] == g] for g in groups]
        bp = ax.boxplot(data, positions=[i + off for i in range(len(groups))], widths=W, patch_artist=True, whis=(0, 100),
                        medianprops=dict(color=ecol, lw=1.6), flierprops=dict(marker=""), capwidths=.16)
        for p in bp["boxes"]: p.set_facecolor(col); p.set_alpha(.30); p.set_edgecolor(ecol)
        for w in bp["whiskers"] + bp["caps"]: w.set_color(ecol); w.set_linewidth(.9)
        for i, d in enumerate(data): ax.scatter(rng.normal(i + off, .035, len(d)), d, s=12, color=col, zorder=5, alpha=.9)
    for i in range(1, len(groups), 2): ax.axvspan(i - .5, i + .5, color="k", alpha=.025, zorder=0)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g.replace("\n", " ") for g in groups], fontsize=8.8, rotation=28, ha="right", rotation_mode="anchor")
    ax.axhline(0, color="#999", lw=.7, ls=":")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.6); ax.set_xlim(-.6, len(groups) - .4)
ymax = max(max(r[2], r[3]) for r in rows) + .02
for ax in axes: ax.set_ylim(-.01, ymax)
axes[0].set_ylabel("gap (AUC)", fontsize=9.6)
axes[0].set_title("by domain", fontsize=9.8, style="italic", color="#333", pad=3)
axes[1].set_title("by preference channel", fontsize=9.8, style="italic", color="#333", pad=3)
axes[1].set_yticklabels([])
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=A_C, alpha=.45, edgecolor=A_E, label="articulability gap  (best full-text $-$ best articulated)"),
                    Patch(facecolor=V_C, alpha=.45, edgecolor=V_E, label="verifiability gap  (best articulated $-$ $V$)")],
           frameon=False, fontsize=8.6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.30), handlelength=1.4, columnspacing=2.0)
plt.savefig(os.path.join(HERE, "fig3_gaps.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(HERE, "fig3_gaps.png"), bbox_inches="tight", dpi=150)
print("n tasks", len(rows))
print("domain medians (artic gap / verif gap, AUC):")
for d in doms:
    print(f"  {d.replace(chr(10),' '):18s} {np.median([r[2] for r in rows if r[0]==d]):+.3f} / {np.median([r[3] for r in rows if r[0]==d]):+.3f}")
print("channel medians:")
for c in chans:
    print(f"  {c:10s} {np.median([r[2] for r in rows if r[1]==c]):+.3f} / {np.median([r[3] for r in rows if r[1]==c]):+.3f}")
print("wrote fig3_gaps.pdf / .png")
