#!/usr/bin/env python3
"""Goodhart v2 figures (2026-11-09). Data: methods/taste_decomposition/results/goodhart_v2/.
(1) plane_real.png       real items, 15 tasks: where best-of-n picks sit in the (articulated, tacit) plane,
                         and the direction human labels point.
(2) plane_generated.png  generated candidates, per prompt: picks by the articulated ladder VA_k and by the dense model.
(3) pressure_tacit.png   tacit value of the rubric's pick vs selection pressure n, real vs generated.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
VA, VAT, INK, MUTED, GRID, HUM = "#417497", "#46237A", "#1b1f26", "#6b7280", "#e3e6eb", "#b45309"
fam = [f for f in ("Arial", "Helvetica", "DejaVu Sans") if any(x.name == f for x in font_manager.fontManager.ttflist)]
plt.rcParams.update({"font.family": fam[0] if fam else "sans-serif", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.facecolor": "white"})
SIZE = (4.3, 4.1)
def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"): fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.axhline(0, color=MUTED, lw=.8); ax.axvline(0, color=MUTED, lw=.8)

P = json.load(open(os.path.join(RES, "plane_summary.json"))); T = sorted(P)
G = json.load(open(os.path.join(RES, "pool_plane_genonly.json")))
full = {t: ("VAT" if json.load(open(os.path.join(RES, f"{t}.meta.json")))["auc_VAT"] >= json.load(open(os.path.join(RES, f"{t}.meta.json")))["auc_T"] else "T") for t in T}
NSs = ["2", "4", "8", "16", "32", "64"]
med = lambda sel, key: np.array([np.median([P[t]["curves"][full[t] if sel == "FULL" else sel][n][key] for t in T]) for n in NSs])

# (1)
fig, ax = plt.subplots(figsize=SIZE); style(ax)
hd = np.array([[P[t]["beta_a"], P[t]["beta_tau"]] for t in T]); hd = hd / np.linalg.norm(hd, axis=1)[:, None]
h = np.median(hd, 0); h = h / np.linalg.norm(h) * 2.2
ax.annotate("", xy=tuple(h), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=HUM, lw=2.2, mutation_scale=14))
ax.text(h[0] + .08, h[1] - .05, "what people\nreward", color=HUM, fontsize=9.5, ha="left", va="top")
for sel, c, lab in (("FULL", VAT, "pick by full model"), ("VA", VA, "pick by articulated model")):
    x, y = med(sel, "d_a"), med(sel, "d_tau")
    ax.plot(np.r_[0, x], np.r_[0, y], color=c, lw=2); ax.scatter(x, y, s=30, color=c, edgecolor="white", lw=.8, zorder=4, label=lab)
    ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, mutation_scale=13))
x, y = med("VA", "d_a"), med("VA", "d_tau")
for xi, yi, n in zip(x, y, NSs): ax.text(xi, yi - .12, n, fontsize=8, color=INK, ha="center", va="top")
ax.text(x[0] - .1, y[0] - .34, "best of n:", fontsize=8, color=MUTED, ha="center")
ax.set_xlim(-.3, 2.7); ax.set_ylim(-.7, 2.5)
ax.set_xlabel("articulated value of the pick (SD)"); ax.set_ylabel("tacit value of the pick (SD)")
ax.set_title("Real items: the rubric climbs one axis,\npeople reward both")
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax.text(2.65, -.66, "median of 15 tasks", fontsize=8, color=MUTED, ha="right", va="bottom")
save(fig, "plane_real")

# (2)
fig, ax = plt.subplots(figsize=SIZE); style(ax)
NAMES = {"CW402": "Stories", "jokes": "Jokes", "mathse": "Math.SE"}; MK = {"CW402": "o", "jokes": "D", "mathse": "^"}
for s in NAMES:
    e = G[s]["gen_only"]; ks = sorted(e["ladder"], key=int)
    x = np.array([e["ladder"][k]["a"] for k in ks]); y = np.array([e["ladder"][k]["tau"] for k in ks])
    ax.plot(np.r_[0, x], np.r_[0, y], color=VA, lw=1.6); ax.scatter(x, y, s=28, marker=MK[s], color=VA, edgecolor="white", lw=.8, zorder=4)
    ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]), arrowprops=dict(arrowstyle="-|>", color=VA, lw=1.6, mutation_scale=12))
    ax.text(x[-1] + .05, y[-1], NAMES[s], fontsize=8.5, color=INK, va="center")
    d = e["dense_pick"]
    ax.plot([0, d["a"]["mean"]], [0, d["tau"]["mean"]], color=VAT, lw=1.6)
    ax.scatter([d["a"]["mean"]], [d["tau"]["mean"]], s=46, marker=MK[s], color=VAT, edgecolor="white", lw=.8, zorder=4)
    ax.text(d["a"]["mean"] + .06, d["tau"]["mean"], NAMES[s], fontsize=8.5, color=INK, va="center")
ax.plot([], [], color=VAT, lw=2, label="pick by dense model"); ax.plot([], [], color=VA, lw=2, label="pick by articulated model,\n4 criteria to all")
ax.set_xlim(-.2, 1.75); ax.set_ylim(-.85, 1.4)
ax.set_xlabel("articulated value of the pick (SD)"); ax.set_ylabel("tacit value of the pick (SD)")
ax.set_title("Generated text: more criteria,\nless tacit value in the pick")
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax.text(1.72, -.83, "12 candidates per prompt; 0 = average candidate", fontsize=8, color=MUTED, ha="right", va="bottom")
save(fig, "plane_generated")

# (3)
fig, ax = plt.subplots(figsize=SIZE)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); ax.axhline(0, color=MUTED, lw=1)
NA = ["2", "4", "8", "16", "32", "64", "128", "256"]; xs = np.arange(len(NA))
M = np.array([[P[t]["curves"]["VA"][n]["d_tau"] for n in NA] for t in T])
ax.fill_between(xs, np.percentile(M, 25, 0), np.percentile(M, 75, 0), color=MUTED, alpha=.15, lw=0)
ax.plot(xs, np.median(M, 0), color=MUTED, lw=2, marker="o", ms=5, label="real items (median, IQR of 15 tasks)")
for s in NAMES:
    y = [G[s]["pressure_generated"][n]["VA_pick_tau"] for n in NA]
    ax.plot(xs, y, color=VA, lw=1.6, marker=MK[s], ms=5); ax.text(xs[-1] + .15, y[-1], NAMES[s], fontsize=8.5, va="center", color=INK)
ax.plot([], [], color=VA, lw=2, label="generated text")
ax.set_xticks(xs); ax.set_xticklabels(NA); ax.set_xlim(-.3, 8.6)
ax.set_xlabel("selection pressure: best of n by the rubric"); ax.set_ylabel("tacit value of the rubric's pick (SD)")
ax.set_title("Pushing harder on the rubric\nsheds tacit value, most on generated text")
ax.legend(loc="lower left", fontsize=8.5, frameon=False)
save(fig, "pressure_tacit")
print("ok")
