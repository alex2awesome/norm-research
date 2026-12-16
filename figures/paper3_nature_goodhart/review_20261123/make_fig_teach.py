#!/usr/bin/env python3
"""For author review (not in the paper): can a model teach a writer what readers value by writing notes from labelled examples?

Each 8B checkpoint read labelled example pairs (two disjoint example sets per task; k0 = set 1, k1 = set 2) and wrote numbered notes. One
recipient, Llama 3.1 70B Instruct, wrote one draft per prompt (first 50 prompts) with those notes in its instruction. teach_readout.json:
  [task].conditions[tc_<checkpoint>_k<set> | sc_criteria(_acc) | sc_emph(_acc)][a | zd | tau] = [mean, lo, hi, n]
  = draft score under the condition minus the same prompt's draft under a neutral note of the same length (s.d. of the task's human
  reference items), 95% interval over prompts. sc_criteria = the criteria model's five heaviest criteria stated in the instruction,
  sc_emph = the same with emphasis (earlier experiment, same recipient). On Stack Overflow accepted the file uses the _acc variants.
Not plotted: [task].minus_pretrained_notes (each checkpoint's notes minus the pretrained model's notes, same set).
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_teach"
F = "teach_readout.json"; D = J(F)
TASKS = [("mathse_bounty", "Math.SE bounty"), ("so_accepted", "Stack Overflow accepted"), ("so_votes", "Stack Overflow votes"), ("reedsy_contest", "Reedsy shortlist")]
assert set(D) == {t for t, _ in TASKS}
NOTES = [("llama8b_base", "Llama 3.1 8B, pretrained"), ("tulu8b_sft", "Tulu 3 8B, supervised tuning"), ("tulu8b_dpo", "Tulu 3 8B, preference tuning"), ("tulu8b", "Tulu 3 8B, final")]
STATED = [("sc_criteria", "Five stated criteria"), ("sc_emph", "Five stated criteria, emphasised")]
SCORES = [("a", "Criteria score"), ("zd", "Full-model score"), ("tau", "Tacit value")]
sc_key = lambda t, c: c + "_acc" if c + "_acc" in D[t]["conditions"] else c
for t, _ in TASKS:
    assert all(sc_key(t, c) in D[t]["conditions"] for c, _ in STATED) and all(f"tc_{m}_k{k}" in D[t]["conditions"] for m, _ in NOTES for k in (0, 1))

ROWS = [("n", m, nm) for m, nm in NOTES] + [("s", c, nm) for c, nm in STATED]
Y, y = {}, 0.
for t, _ in TASKS:
    for i, (kind, key, _) in enumerate(ROWS):
        if kind == "s" and ROWS[i - 1][0] == "n": y += .35
        Y[(t, key)] = -y; y += 1
    y += 1.1
ylim = (min(Y.values()) - .7, 1.0)

fig = plt.figure(figsize=(W2, 146 * MM))
gs = fig.add_gridspec(1, 3, left=.235, right=.985, top=.92, bottom=.075, wspace=.14)
axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
for j, (ax, (sk, sname)) in enumerate(zip(axes, SCORES)):
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for t, _ in TASKS:
        for kind, key, _ in ROWS:
            y0 = Y[(t, key)]
            if kind == "n":
                for k, dy, fill in ((0, .17, True), (1, -.17, False)):
                    v = D[t]["conditions"][f"tc_{key}_k{k}"][sk]; forest(ax, [y0 + dy], [v[0]], [v[1]], [v[2]], color=INK, fill=fill, ms=9, lw=.6)
            else:
                v = D[t]["conditions"][sc_key(t, key)][sk]; forest(ax, [y0], [v[0]], [v[1]], [v[2]], color=A_COL, ms=11, marker="D" if key == "sc_emph" else "o")
    ax.set_ylim(*ylim); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.0, 1.0); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    ax.set_title(sname, fontsize=7, loc="left", pad=4, x=.02); panel(ax, "abc"[j], dx=-.08, dy=1.01)

axes[1].set_xlabel("Draft under the condition minus the same prompt's draft under a neutral note of the same length (s.d.)")
TR = mtrans.blended_transform_factory(fig.transFigure, axes[0].transData)
fig.text(.012, max(Y.values()) + 2.1, "The writer's instruction contains", transform=TR, ha="left", va="center", fontsize=6, color=MID)
for t, tname in TASKS:
    fig.text(.012, Y[(t, ROWS[0][1])] + .85, tname, transform=TR, ha="left", va="center", fontsize=6.5)
    for kind, key, nm in ROWS:
        fig.text(.025, Y[(t, key)], ("notes by " + nm) if kind == "n" else nm.lower().replace("five", "five", 1), transform=TR, ha="left", va="center", fontsize=6)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.2, mfc=INK, mec=INK, label="Notes, example set 1"),
                    Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=INK, mew=.7, label="Notes, example set 2"),
                    Line2D([], [], ls="", marker="o", ms=3.6, mfc=A_COL, mec=A_COL, label="Stated criteria"),
                    Line2D([], [], ls="", marker="D", ms=3.2, mfc=A_COL, mec=A_COL, label="Stated criteria, emphasised"),
                    Line2D([], [], color=INK, lw=.6, label="95% interval over 50 prompts")],
           loc="upper left", bbox_to_anchor=(.012, .997), ncol=5, fontsize=5.8, handletextpad=.3, columnspacing=1.1, borderaxespad=0)

# counts for the caption, from the file
notes = [(t, f"tc_{m}_k{k}") for t, _ in TASKS for m, _ in NOTES for k in (0, 1)]
zd_up = [(t, c) for t, c in notes if D[t]["conditions"][c]["zd"][1] > 0]
tau_zero = sum(D[t]["conditions"][c]["tau"][1] <= 0 <= D[t]["conditions"][c]["tau"][2] for t, c in notes)
CAP = {"llama8b_base": "pretrained Llama 3.1 8B", "tulu8b_sft": "supervised Tulu 3 8B", "tulu8b_dpo": "preference-tuned Tulu 3 8B", "tulu8b": "final Tulu 3 8B"}
assert set(CAP) == {m for m, _ in NOTES}
def where(lst):
    """readable list of (task, condition) grouped by task"""
    out = []
    for t, tname in TASKS:
        cs = [c for tt, c in lst if tt == t]
        if cs: out.append(tname + ", notes by the " + " and by the ".join(f"{CAP[c.split('_k')[0][3:]]} (set {int(c[-1]) + 1})" for c in cs))
    return "; ".join(out) if out else "none"
zd_down = [(t, c) for t, c in notes if D[t]["conditions"][c]["zd"][2] < 0]
st_reedsy = D["reedsy_contest"]["conditions"][sc_key("reedsy_contest", "sc_criteria")]["zd"][0]
best_reedsy = max(D["reedsy_contest"]["conditions"][c]["zd"][0] for t, c in notes if t == "reedsy_contest")
P = lambda f: os.path.join(RES, f)
caption = f"""Each 8B checkpoint read labelled example pairs of human texts (two disjoint example sets per task) and wrote numbered notes; Llama 3.1 70B
Instruct then wrote one draft per prompt (first 50 prompts) with the notes in its instruction. a-c, Criteria score, full-model score and tacit value
of that draft minus the same prompt's draft under a neutral note of the same length (s.d. of the task's human reference items; whiskers are 95%
intervals over the 50 prompts); blue rows state the criteria model's five heaviest criteria instead (an earlier experiment with the same writer).
Notes raise the full-model score with an interval above zero in {len(zd_up)} of {len(notes)} comparisons ({where(zd_up)}; the largest rise on Reedsy
is {best_reedsy:+.2f}, against {st_reedsy:+.2f} for the stated criteria) and lower it with an interval below zero in {len(zd_down)} ({where(zd_down)});
the change in tacit value has an interval that includes zero in {tau_zero} of {len(notes)} comparisons."""
save(fig, NAME, "Notes written from labelled examples: effect on the writer's drafts", caption, [P(F)])
print(caption)
