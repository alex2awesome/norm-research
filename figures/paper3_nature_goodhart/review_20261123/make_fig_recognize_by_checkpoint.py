#!/usr/bin/env python3
"""For author review (not in the paper): do training stages change how well a model recognises the human-chosen text?

Pairs: two human texts of one context with different outcomes, 500 pairs per task. A checkpoint reads both (document prompt, both orders);
it is right when it puts more probability on the letter of the chosen text (recognize_readout.py). Intervals: bootstrap over contexts.
  a  accuracy by training stage for three ladders, with the full model, the criteria model and the longer-text rule on the same pairs
     recognize_by_checkpoint{,.70b,.olmo7b}.json: tasks[t].checkpoints[m].accuracy, full_model, criteria_model, longer_text
  b  change between adjacent stages, paired over the same pairs: tasks[t].adjacent_differences["<m1> minus <m0>"]
  c  copies of the supervised 8B checkpoint tuned on full-model, criteria-model or coin rankings of their own drafts (the copies of
     fig_training_cause), minus the untuned checkpoint; pair mean over three seeds, 95% interval over the 500 pairs
     recognize_tuned_copies_minus_untuned.json[t][full | crit | random] = [mean, lo, hi, n]
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_recognize_by_checkpoint"
FILES = {"8b": "recognize_by_checkpoint.json", "70b": "recognize_by_checkpoint.70b.json", "olmo": "recognize_by_checkpoint.olmo7b.json"}
F_TUNED = "recognize_tuned_copies_minus_untuned.json"
R = {k: J(f) for k, f in FILES.items()}; TUNED = J(F_TUNED)
TASKS = [("mathse_bounty", "Math.SE bounty"), ("so_accepted", "Stack Overflow accepted"), ("reedsy_contest", "Reedsy shortlist")]     # Math, Code, Creative Writing
STAGES = ["Pretrained", "Supervised", "Preference", "Final"]
# ladder -> (name, checkpoint keys in stage order, colour, marker, marker filled); OLMo is a lower-priority ladder (lightest grey)
LAD = [("8b", "Llama 3.1 8B → Tulu 3 8B", ["llama8b_base", "tulu8b_sft", "tulu8b_dpo", "tulu8b"], INK, "o", True),
       ("70b", "Llama 3.1 70B → Tulu 3 70B", ["llama70b_base", "tulu70b_sft", "tulu70b_dpo", "tulu70b"], MID, "s", True),
       ("olmo", "OLMo 3 7B ladder", ["olmo7b_base", "olmo7b_inst_sft", "olmo7b_inst_dpo", "olmo7b_inst"], LIGHT, "^", False)]
for k, _, ms, *_ in LAD: assert R[k]["models"] == ms, (k, R[k]["models"])
# the reference rows (full model, criteria model, longer text) are the same pairs in every ladder file
for t, _ in TASKS:
    for key in ("full_model", "criteria_model", "longer_text"):
        assert R["8b"]["tasks"][t][key] == R["70b"]["tasks"][t][key] == R["olmo"]["tasks"][t][key], (t, key)

fig = plt.figure(figsize=(W2, 168 * MM))
gs = fig.add_gridspec(3, 3, left=.215, right=.875, top=.915, bottom=.075, hspace=.5, wspace=.12, height_ratios=[1.25, 1.05, .42])
A = [fig.add_subplot(gs[0, j]) for j in range(3)]; B = [fig.add_subplot(gs[1, j]) for j in range(3)]; C = [fig.add_subplot(gs[2, j]) for j in range(3)]

# ---------------------------------------------------------------- a: accuracy by stage
X = np.arange(4); OFF = {"8b": -.13, "70b": 0., "olmo": .13}
for j, (ax, (t, tname)) in enumerate(zip(A, TASKS)):
    T = R["8b"]["tasks"][t]
    ax.axhline(.5, color=INK, lw=.5, zorder=1)
    refs = [("Full model", T["full_model"], T_COL, T_TINT, "-"), ("Criteria model", T["criteria_model"], A_COL, A_TINT, "-"), ("Longer text", T["longer_text"], HUM, None, (0, (3, 2)))]
    for nm, v, col, tint, ls in refs:
        if tint: ax.axhspan(v[1], v[2], color=tint, alpha=.55, lw=0, zorder=0)
        ax.axhline(v[0], color=col, lw=.9, ls=ls, zorder=2)
    # direct labels for the reference lines at the right edge; equal values share one label
    labs = []
    for nm, v, *_ in refs:
        if labs and abs(labs[-1][1] - v[0]) < .012 and nm != "Longer text": labs[-1] = (labs[-1][0] + " and\n" + nm[0].lower() + nm[1:], labs[-1][1])
        else: labs.append((nm, v[0]))
    for k, lname, ms, col, mk, fill in LAD:
        cp = R[k]["tasks"][t]["checkpoints"]; v = np.array([cp[m]["accuracy"][:3] for m in ms])
        ax.plot(X + OFF[k], v[:, 0], color=col, lw=.8, zorder=3)
        ax.vlines(X + OFF[k], v[:, 1], v[:, 2], color=col, lw=.6, zorder=3)
        ax.scatter(X + OFF[k], v[:, 0], s=12, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
    ax.set_xticks(X); ax.set_xticklabels(STAGES, fontsize=6, rotation=30, ha="right", rotation_mode="anchor"); ax.set_xlim(-.4, 3.4); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylim(.33, .92); ax.set_yticks([.4, .5, .6, .7, .8, .9])
    if j: ax.set_yticklabels([])
    ax.set_title(tname, fontsize=6.5, loc="left", pad=3)
A[0].set_ylabel("Share of pairs in which the model\nprefers the human-chosen text")
A[1].set_xlabel("Training stage")
panel(A[0], "a", dx=-.36, dy=1.04)
HL = [Line2D([], [], color=col, lw=.8, marker=mk, ms=3.4, mfc=col if fill else "white", mec=col, mew=.7, label=lname) for _, lname, _, col, mk, fill in LAD]
HR = [Line2D([], [], color=T_COL, lw=.9, label="Full model"), Line2D([], [], color=A_COL, lw=.9, label="Criteria model"), Line2D([], [], color=HUM, lw=.9, ls=(0, (3, 2)), label="Longer text of the pair")]
fig.legend(handles=[h for pair in zip(HL, HR) for h in pair],
           loc="upper left", bbox_to_anchor=(.215, .995), ncol=3, fontsize=6, handlelength=2.0, columnspacing=1.6, borderaxespad=0, labelspacing=.45)

# ---------------------------------------------------------------- b: change between adjacent stages
STEPS = [("Supervised tuning\nminus pretrained", 0), ("Preference tuning\nminus supervised", 1), ("Final minus\npreference tuning", 2)]
YB, y = {}, 0.
for s_, i in STEPS:
    for k, *_ in LAD:
        YB[(i, k)] = -y; y += 1
    y += .8
for j, (ax, (t, tname)) in enumerate(zip(B, TASKS)):
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for s_, i in STEPS:
        for k, lname, ms, col, mk, fill in LAD:
            v = R[k]["tasks"][t]["adjacent_differences"][f"{ms[i + 1]} minus {ms[i]}"]
            ax.hlines(YB[(i, k)], v[1], v[2], color=col, lw=.7, zorder=3)
            ax.scatter(v[0], YB[(i, k)], s=12, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4)
    ax.set_ylim(min(YB.values()) - .7, .7); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-.17, .12); ax.set_xticks([-.15, -.1, -.05, 0, .05, .1]); ax.set_xticklabels(["−0.15", "", "−0.05", "0", "", "0.1"])
    ax.set_title(tname, fontsize=6.5, loc="left", pad=3)
B[1].set_xlabel("Change in the share of pairs (paired over the same 500 pairs)")
TRB = mtrans.blended_transform_factory(fig.transFigure, B[0].transData)
for s_, i in STEPS:
    yc = np.mean([YB[(i, k)] for k, *_ in LAD]); fig.text(.012, yc, s_, transform=TRB, ha="left", va="center", fontsize=6, linespacing=1.15)
panel(B[0], "b", dx=-.36, dy=1.04)

# ---------------------------------------------------------------- c: tuned copies minus the untuned supervised checkpoint
CL = [("full", "Tuned on full-model rankings", T_COL), ("crit", "Tuned on criteria-model rankings", A_COL), ("random", "Tuned on coin flips", MID)]
for j, (ax, (t, tname)) in enumerate(zip(C, TASKS)):
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for i, (lab, _, col) in enumerate(CL):
        v = TUNED[t][lab]; forest(ax, [-i], [v[0]], [v[1]], [v[2]], color=col, ms=11)
    ax.set_ylim(-2.6, .6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-.17, .12); ax.set_xticks([-.15, -.1, -.05, 0, .05, .1]); ax.set_xticklabels(["−0.15", "", "−0.05", "0", "", "0.1"])
    ax.set_title(tname + (" (not a tuning task)" if t == "reedsy_contest" else ""), fontsize=6.5, loc="left", pad=3)
C[1].set_xlabel("Change in the share of pairs against the untuned supervised 8B checkpoint")
TRC = mtrans.blended_transform_factory(fig.transFigure, C[0].transData)
for i, (lab, lname, col) in enumerate(CL):
    fig.add_artist(Line2D([.012, .026], [-i, -i], transform=TRC, color=col, lw=1.8, solid_capstyle="butt"))
    fig.text(.032, -i, lname, transform=TRC, ha="left", va="center", fontsize=6)
panel(C[0], "c", dx=-.36, dy=1.12)

note(A[2], "Bands: 95%\nintervals of\nthe full and\ncriteria\nmodels; on\nReedsy the\ntwo coincide.", x=1.04, y=1.0)
note(B[2], "Markers as\nin a. Whiskers:\n95% interval,\nbootstrap over\ncontexts.", x=1.04, y=1.0)
note(C[2], "Mean over\nthree seeds;\n95% interval\nover the\n500 pairs.", x=1.04, y=1.15)

P = lambda f: os.path.join(RES, f)
NP = {t: (R["8b"]["tasks"][t]["n_pairs"], R["8b"]["tasks"][t]["n_contexts"]) for t, _ in TASKS}
caption = f"""Pairs of two human-written texts of one context with different outcomes ({"; ".join(f"{nm}: {NP[t][0]} pairs, {NP[t][1]} contexts" for t, nm in TASKS)}); a model is right when it puts more probability on
the chosen text (mean over both orders). a, Share of pairs right for each training stage of three model ladders, beside the full model, the criteria
model and the rule 'pick the longer text' on the same pairs; whiskers and bands are 95% bootstrap intervals over contexts. b, Change between
adjacent stages, paired over the same pairs. c, Copies of the supervised 8B checkpoint tuned on its own drafts ranked by the full model, the
criteria model or a coin (three seeds each; Stack Overflow, Math.SE and BBC drafts, so Reedsy is out of domain), minus the untuned checkpoint.
The Math.SE full model is the first training run on the same split, because the registered retrain's held-out predictions were not saved."""
save(fig, NAME, "Recognising the human-chosen text, by training stage", caption, [P(f) for f in FILES.values()] + [P(F_TUNED)])

for t, tname in TASKS:
    T = R["8b"]["tasks"][t]; print(tname, "full", T["full_model"][0], "crit", T["criteria_model"][0], "longer", T["longer_text"][0])
    for k, lname, ms, *_ in LAD:
        cp = R[k]["tasks"][t]["checkpoints"]; print("  ", lname, [cp[m]["accuracy"][0] for m in ms], [R[k]["tasks"][t]["adjacent_differences"][f"{ms[i + 1]} minus {ms[i]}"][:3] for i in range(3)])
    print("   tuned", {l: TUNED[t][l][:3] for l in ("full", "crit", "random")})
