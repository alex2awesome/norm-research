#!/usr/bin/env python3
"""Figure-3 VARIANT (2026-09-11, exploratory, NOT in the paper): the same three components as
stacked 0-100 bars per task, so gaps and shares read directly off the bar:
  green  = verifiable share                (V - .5)/(best - .5)
  amber  = articulable-but-not-verifiable  (A_best - V)/(best - .5)
  grey   = tacit residual                   1 - articulable share
Left: one bar per task (28), grouped by domain. Right: domain-level boxplots of the three components.
Second row: the same in BITS where available (results/fig3_bits/<cell>.json from fig3_bits_closure.py):
  I(V;y), I(VA;y)-I(V;y), I(best;y)-I(VA;y), best = max(T, VAT); plus the normalised (0-100) version."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import importlib.util, json, os, sys, io, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
BITS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "methods", "taste_decomposition", "results", "fig3_bits"))
# reuse the rows of the paper figure (executing its module builds `rows`; silence its prints and its savefig)
spec = importlib.util.spec_from_file_location("f3", os.path.join(HERE, "make_fig3_shared_denom.py")); f3 = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    _save = plt.savefig; plt.savefig = lambda *a, **k: None; spec.loader.exec_module(f3); plt.savefig = _save; plt.close("all")
rows = f3.rows   # (domain, channel, artic%, verif%, draws-file)
G_C, A_C, T_C = "#369661", "#417497", "#b8b8b8"
plt.rcParams.update({"font.size": 9, "axes.linewidth": .7, "font.family": "serif", "mathtext.fontset": "dejavuserif"})


def stacked_panel(ax, items, labels, ylabel, unit_max=None):
    """items: list of (verif, band, tacit) per bar; labels: bar labels"""
    x = np.arange(len(items)); v = np.array([i[0] for i in items]); b = np.array([i[1] for i in items]); t = np.array([i[2] for i in items])
    ax.bar(x, v, color=G_C, width=.8, label="verifiable"); ax.bar(x, b, bottom=v, color=A_C, width=.8, label="articulable, not verifiable")
    ax.bar(x, t, bottom=v + b, color=T_C, width=.8, label="tacit residual")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=90, fontsize=6.5); ax.set_ylabel(ylabel, fontsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if unit_max:
        ax.set_ylim(0, unit_max)


def box_panel(ax, groups, comp, ylabel):
    """comp: {group: [(verif, band, tacit), ...]}"""
    W, offs = .22, (-.26, 0, .26)
    for k, (col, name) in enumerate(((G_C, "verifiable"), (A_C, "articulable, not verifiable"), (T_C, "tacit residual"))):
        data = [[c[k] for c in comp[g]] for g in groups]
        bp = ax.boxplot(data, positions=[i + offs[k] for i in range(len(groups))], widths=W, patch_artist=True, whis=(0, 100), medianprops=dict(color="k", lw=1.2), flierprops=dict(marker=""))
        for p in bp["boxes"]:
            p.set_facecolor(col); p.set_alpha(.55); p.set_edgecolor("#444")
        for i, d in enumerate(data):
            ax.scatter(np.random.default_rng(3).normal(i + offs[k], .03, len(d)), d, s=7, color=col, edgecolor="#333", linewidths=.3, zorder=5)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g.replace("\n", " ") for g in groups], rotation=25, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# ---- shares (0-100) ----
doms = sorted({r[0] for r in rows}, key=lambda d: -np.median([r[2] for r in rows if r[0] == d]))
items, labels, comp = [], [], {d: [] for d in doms}
for d in doms:
    for r in sorted([r for r in rows if r[0] == d], key=lambda r: -r[2]):
        c = (max(r[3], 0), max(r[2] - r[3], 0), max(100 - r[2], 0)); items.append(c); labels.append(f"{d.replace(chr(10), ' ')}: {r[1]}"); comp[d].append(c)
F1D = os.path.normpath(os.path.join(HERE, "..", "..", "..", "methods", "taste_decomposition", "results", "fig3_f1"))
f1 = {f[:-5]: json.load(open(os.path.join(F1D, f))) for f in sorted(os.listdir(F1D)) if f.endswith(".json")} if os.path.isdir(F1D) else {}
NROW = 3 if f1 else 2
fig, axes = plt.subplots(NROW, 2, figsize=(13, 3.6 * NROW + .4), gridspec_kw={"width_ratios": [5, 2.6], "hspace": .9, "wspace": .2})
stacked_panel(axes[0, 0], items, labels, "share of recoverable discrimination (%)", 100)
axes[0, 0].set_title("per task, 0-100 shares (full model = 100)", fontsize=9.5, style="italic", loc="left")
box_panel(axes[0, 1], doms, comp, "share (%)"); axes[0, 1].set_title("by domain", fontsize=9.5, style="italic", loc="left")
# domain separators
pos = 0
for d in doms[:-1]:
    pos += len(comp[d]); axes[0, 0].axvline(pos - .5, color="#999", lw=.6, ls=":")

# ---- bits ----
bits = {}
if os.path.isdir(BITS):
    for f in sorted(os.listdir(BITS)):
        if f.endswith(".json"):
            bits[f[:-5]] = json.load(open(os.path.join(BITS, f)))
NAMES = {"aops_curation": ("Math", "curated"), "mathse_accepted_verdict": ("Math", "verdict"), "mathse_vote_score": ("Math", "community"), "code_v3": ("Code", "verdict"),
         "nc_responded": ("Law", "verdict"), "nc_outcome": ("Law", "curated"), "peer_verdict": ("Peer\nreview", "verdict"), "peer_curation": ("Peer\nreview", "curated"),
         "peer_revealed": ("Peer\nreview", "community"), "press_verdict": ("Journalism", "verdict"), "jokes_community": ("Humor", "community"), "cw_community": ("Creative\nwriting", "community"),
         "hashtagwars_verdict": ("Humor", "verdict")}
if bits:
    bitems, blabels, bcomp, ncomp = [], [], {}, {}
    order = sorted(bits, key=lambda c: (doms.index(NAMES[c][0]) if NAMES[c][0] in doms else 99, -bits[c]["best_bits"]))
    for c in order:
        d = bits[c]; dom = NAMES[c][0]
        # debiased bits are noisy at the .01 level near chance; project onto the chain-rule order 0 <= V <= VA <= best
        best = max(d["best_bits"], d["VA_bits"], d["V_bits"], 0); va = min(max(d["VA_bits"], d["V_bits"], 0), best); v = min(max(d["V_bits"], 0), va)
        comp3 = (v, va - v, best - va); bitems.append(comp3); blabels.append(f"{dom.replace(chr(10), chr(32))}: {NAMES[c][1]}")
        bcomp.setdefault(dom, []).append(comp3); tot = max(best, va, 1e-9); ncomp.setdefault(dom, []).append(tuple(100 * x / tot for x in comp3))
    stacked_panel(axes[1, 0], bitems, blabels, "mutual information with the label (bits)")
    axes[1, 0].set_title("per task, in bits: I(V;y), I(VA;y)-I(V;y), I(best;y)-I(VA;y); 13 tasks with a full model on the same rows", fontsize=9.5, style="italic", loc="left")
    bd = [d for d in doms if d in bcomp]
    box_panel(axes[1, 1], bd, ncomp, "share of I(best;y) (%)"); axes[1, 1].set_title("by domain, bits normalised to the full model", fontsize=9.5, style="italic", loc="left")
else:
    axes[1, 0].axis("off"); axes[1, 1].axis("off"); axes[1, 0].text(0, .5, "bits: run methods/taste_decomposition/fig3_bits_closure.py first", fontsize=9)
if f1:
    fitems, flabels, fcomp = [], [], {}
    order = sorted(f1, key=lambda c: (doms.index(NAMES[c][0]) if NAMES[c][0] in doms else 99, -max(f1[c]["T_f1_prev"], f1[c]["VAT_f1_prev"])))
    for c in order:
        d = f1[c]; dom = NAMES[c][0]; base = d["f1_all_positive"]
        best = max(d["T_f1_prev"], d["VAT_f1_prev"], d["VA_f1_prev"], d["V_f1_prev"], base); va = min(max(d["VA_f1_prev"], d["V_f1_prev"], base), best); v = min(max(d["V_f1_prev"], base), va)
        comp3 = (v - base, va - v, best - va); fitems.append(comp3); flabels.append(f"{dom.replace(chr(10), chr(32))}: {NAMES[c][1]}  (all-positive F1 {base:.2f})")
        tot = max(best - base, 1e-9); fcomp.setdefault(dom, []).append(tuple(100 * x / tot for x in comp3))
    stacked_panel(axes[2, 0], fitems, flabels, "F1 above the all-positive baseline")
    axes[2, 0].set_title("per task, F1 at the prevalence-matched threshold, stacked as differences above the all-positive F1 = 2p/(1+p)", fontsize=9.5, style="italic", loc="left")
    fd = [d for d in doms if d in fcomp]
    box_panel(axes[2, 1], fd, fcomp, "share of F1 excess (%)"); axes[2, 1].set_title("by domain, F1 excess normalised to the full model", fontsize=9.5, style="italic", loc="left")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=G_C, label="verifiable"), Patch(facecolor=A_C, label="articulable, not verifiable"), Patch(facecolor=T_C, label="tacit residual")],
           frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.15))
plt.savefig(os.path.join(HERE, "fig3_stacked_variants.pdf"), bbox_inches="tight"); plt.savefig(os.path.join(HERE, "fig3_stacked_variants.png"), bbox_inches="tight", dpi=130)
print(f"shares: {len(items)} tasks; bits: {len(bits)} cells; f1: {len(f1)} cells")
