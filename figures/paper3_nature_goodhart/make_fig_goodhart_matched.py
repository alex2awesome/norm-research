#!/usr/bin/env python3
"""For author review (not in the paper): pairs of texts with the same criteria score (sizes_matched.py, pool_plane_sizes_matched.json).

Two texts written for the same prompt by two different generators, which the articulated model scores the same (raw scores
within 0.1 s.d.): which does the dense model prefer? No human items enter this comparison.
a  Per generator: share of its matched pairs (against the 19 other generators) in which the dense model prefers its text.
b  Per task: share of matched pairs in which the dense model prefers the closed-weight generator's text over the open-weight one's.
Grey ticks: the same share over all pairs of the same prompts, without matching on the criteria score.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nature_style as NS
from nature_style import W2, MM, INK, MID, LIGHT, RULE
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
R = json.load(open(os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2", "pool_plane_sizes_matched.json")))
S = json.load(open(os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2", "pool_plane_sizes.json")))["families"]
LINES = ["Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4", "Claude", "OpenAI"]
L = {"Qwen 2.5": dict(col="#0072B2", mk="o"), "Llama 3": dict(col="#D55E00", mk="s"), "Gemma 3": dict(col="#009E73", mk="^"), "Phi-4": dict(col=MID, mk="X"), "Claude": dict(col="#CC79A7", mk="D"), "OpenAI": dict(col="#E69F00", mk="v")}
MODELS = sorted(S, key=lambda f: (LINES.index(S[f]["line"]), S[f]["position"])); GEN = R["generators"]
TASKS = [("mathse_bounty", "Math.SE\nbounty"), ("so_votes", "Stack Overflow\nvotes"), ("so_accepted", "Stack Overflow\naccepted"), ("homepage_curation_storygrouped", "Homepage\nplacement"), ("bbc_mostread", "BBC\nmost-read"),
         ("patent_outcome", "Patent\ngranted"), ("hashtagwars_verdict", "#HashtagWars\nstaff picks"), ("peer_bestpaper", "Best-paper\naward"), ("reedsy_contest", "Reedsy\nshortlist")]
fig, axes = plt.subplots(1, 2, figsize=(W2, 80 * MM), gridspec_kw=dict(width_ratios=[1.75, 1]))
ax = axes[0]; XM, x = [], 0.
for i, f in enumerate(MODELS):
    if i and S[f]["line"] != S[MODELS[i - 1]]["line"]: x += .7
    XM.append(x); x += 1
XM = np.array(XM); ax.axhline(.5, color=INK, lw=.5, zorder=1)
for xx, f in zip(XM, MODELS):
    g = GEN[f]; ln = g["line"]; c = L[ln]["col"]; small = g["group"].endswith("small")
    ax.plot([xx - .28, xx + .28], [g["unmatched"]] * 2, color=LIGHT, lw=1.1, zorder=2); ax.plot([xx] * 2, g["matched"][1:], color=INK, lw=.7, zorder=3)
    ax.scatter(xx, g["matched"][0], s=20, marker=L[ln]["mk"], facecolor="white" if small else c, edgecolor=c, lw=.9, zorder=4)
for ln in LINES:
    xs = XM[[i for i, f in enumerate(MODELS) if S[f]["line"] == ln]]; ax.text(xs.mean(), 1.02, ln, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5)
    ax.plot([xs[0] - .35, xs[-1] + .35], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=INK, lw=.5, clip_on=False)
ax.set_xticks(XM); ax.set_xticklabels([{"gptluna": "Luna", "codex": "Sol", "gptastra": "Astra"}.get(f, S[f]["label"].split(" ")[0]) for f in MODELS], fontsize=5.5, rotation=90); ax.tick_params(axis="x", length=0, pad=3)
ax.set_xlim(XM[0] - .7, XM[-1] + .7); ax.set_ylim(.25, .75); ax.set_yticks([.3, .4, .5, .6, .7])
ax.set_ylabel("Share of pairs with equal criteria score in which\nthe dense model prefers this generator's text")
ax = axes[1]; ax.axvline(.5, color=INK, lw=.5, zorder=1); Y = np.arange(len(TASKS))[::-1]
for y, (t, nm) in zip(Y, TASKS):
    v = R["closed_over_open_by_task"][t]; ax.plot([v["unmatched"]] * 2, [y - .28, y + .28], color=LIGHT, lw=1.1, zorder=2); ax.plot(v["matched"][1:], [y, y], color=INK, lw=.7, zorder=3)
    ax.scatter(v["matched"][0], y, s=18, marker="o", facecolor=INK, edgecolor="white", lw=.4, zorder=4)
ax.set_yticks(Y); ax.set_yticklabels([nm.replace("\n", " ") for _, nm in TASKS]); ax.tick_params(axis="y", length=0); ax.set_xlim(.3, 1.02); ax.set_xticks([.4, .5, .6, .7, .8, .9, 1.0]); ax.set_ylim(-.6, len(TASKS) - .4)
ax.set_xlabel("Share of pairs with equal criteria score in which\nthe dense model prefers the closed-weight text", x=.22)
NS.panel(axes[0], "a", dx=-.12, dy=1.07); NS.panel(axes[1], "b", dx=-.62, dy=1.07)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, mfc=MID, mec=MID, label="Pairs with equal criteria score (95% interval)"), Line2D([], [], color=LIGHT, lw=1.1, label="All pairs of the same prompts"),
                    Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=MID, mew=.9, label="Small model (8B or smaller, or the smallest closed tier)")],
           loc="lower center", bbox_to_anchor=(.5, .008), ncol=3, handletextpad=.4, columnspacing=1.6, borderaxespad=0)
fig.subplots_adjust(left=.085, right=.985, top=.9, bottom=.25, wspace=.62)
NS.save(fig, HERE, "fig_goodhart_matched")
