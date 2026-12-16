#!/usr/bin/env python3
"""For author review (not in the paper): recognition of the human-chosen text, split by whether the chosen text is the longer one.

Same pairs and checkpoints as fig_recognize_by_checkpoint. recognize_by_checkpoint{,.70b,.olmo7b}.json:
  tasks[t].checkpoints[m].accuracy_when_chosen_is_longer / accuracy_when_chosen_is_shorter = [mean, lo, hi, n pairs]
  (95% interval: bootstrap over contexts). The rule "pick the longer text" scores 1 and 0 on the two kinds of pair by construction.
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_recognize_by_checkpoint_b"
FILES = {"8b": "recognize_by_checkpoint.json", "70b": "recognize_by_checkpoint.70b.json", "olmo": "recognize_by_checkpoint.olmo7b.json"}
R = {k: J(f) for k, f in FILES.items()}
TASKS = [("mathse_bounty", "Math.SE bounty"), ("so_accepted", "Stack Overflow accepted"), ("reedsy_contest", "Reedsy shortlist")]
STAGES = ["pretrained", "supervised tuning", "preference tuning", "final"]
LAD = [("8b", "Llama 3.1 8B → Tulu 3 8B", ["llama8b_base", "tulu8b_sft", "tulu8b_dpo", "tulu8b"]),
       ("70b", "Llama 3.1 70B → Tulu 3 70B", ["llama70b_base", "tulu70b_sft", "tulu70b_dpo", "tulu70b"]),
       ("olmo", "OLMo 3 7B", ["olmo7b_base", "olmo7b_inst_sft", "olmo7b_inst_dpo", "olmo7b_inst"])]
for k, _, ms in LAD: assert R[k]["models"] == ms

Y, y, TIES = {}, 0., {}
for k, _, ms in LAD:
    for i in range(4):
        Y[(k, i)] = -y; y += 1
    y += 1.0
ylim = (min(Y.values()) - .7, 1.2)

fig = plt.figure(figsize=(W2, 92 * MM))
gs = fig.add_gridspec(1, 3, left=.2, right=.985, top=.86, bottom=.12, wspace=.1)
axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
for j, (ax, (t, tname)) in enumerate(zip(axes, TASKS)):
    ax.axvline(.5, color=INK, lw=.5, zorder=1)
    nl = ns = None; NT = R['8b']['tasks'][t]['n_pairs']
    for k, _, ms in LAD:
        for i, m in enumerate(ms):
            e = R[k]["tasks"][t]["checkpoints"][m]; L, S = e["accuracy_when_chosen_is_longer"], e["accuracy_when_chosen_is_shorter"]
            assert (nl in (None, L[3])) and (ns in (None, S[3])); nl, ns = L[3], S[3]       # same split of pairs for every checkpoint
            y0 = Y[(k, i)]; ax.plot([L[0], S[0]], [y0, y0], color=RULE, lw=1.2, zorder=2)
            ax.hlines(y0 + .17, L[1], L[2], color=INK, lw=.6, zorder=3); ax.scatter(L[0], y0 + .17, s=12, facecolor=INK, edgecolor=INK, lw=.7, zorder=4)
            ax.hlines(y0 - .17, S[1], S[2], color=INK, lw=.6, zorder=3); ax.scatter(S[0], y0 - .17, s=12, facecolor="white", edgecolor=INK, lw=.7, zorder=4)
    ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(.1, .95); ax.set_xticks([.2, .4, .5, .6, .8]); ax.set_xticklabels(["0.2", "0.4", "0.5", "0.6", "0.8"])
    ax.set_title(f"{tname}\nchosen text longer in {nl} of {nl + ns} pairs", fontsize=6.5, loc="left", pad=3, linespacing=1.3)
    panel(ax, "abc"[j], dx=-.05, dy=1.1); TIES[tname] = NT - nl - ns
axes[1].set_xlabel("Share of pairs in which the model prefers the human-chosen text")

TR = mtrans.blended_transform_factory(fig.transFigure, axes[0].transData)
for k, lname, ms in LAD:
    fig.text(.012, Y[(k, 0)] + .9, lname, transform=TR, ha="left", va="center", fontsize=6.5)
    for i in range(4): fig.text(.025, Y[(k, i)], STAGES[i], transform=TR, ha="left", va="center", fontsize=6)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec=INK, label="Pairs in which the chosen text is the longer one"),
                    Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK, mew=.7, label="Pairs in which it is the shorter one"),
                    Line2D([], [], color=INK, lw=.6, label="95% interval (bootstrap over contexts)")],
           loc="upper left", bbox_to_anchor=(.2, .995), ncol=3, fontsize=6, handletextpad=.4, columnspacing=1.6, borderaxespad=0)

P = lambda f: os.path.join(RES, f)
tie_txt = "; ".join(f"{k}: {v}" for k, v in TIES.items() if v)
caption = f"""Share of pairs in which each checkpoint of three model ladders prefers the human-chosen text (the same pairs as the figure on recognition by training stage),
split into pairs where the chosen text is the longer of the two (filled) and pairs where it is the shorter (open); whiskers are 95% bootstrap
intervals over contexts. The rule 'pick the longer text' is right on every pair of the first kind and wrong on every pair of the second.
The number of pairs of each kind is given above each panel; pairs whose two texts have the same length are in neither group ({tie_txt}). The vertical line is chance."""
save(fig, NAME, "Recognising the human-chosen text, split by which text is longer", caption, [P(f) for f in FILES.values()])

for t, tname in TASKS:
    for k, lname, ms in LAD:
        print(tname, lname, [(R[k]["tasks"][t]["checkpoints"][m]["accuracy_when_chosen_is_longer"][0], R[k]["tasks"][t]["checkpoints"][m]["accuracy_when_chosen_is_shorter"][0]) for m in ms])
