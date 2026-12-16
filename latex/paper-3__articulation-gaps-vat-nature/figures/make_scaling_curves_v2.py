#!/usr/bin/env python3
"""Variant of make_scaling_curves.py (2026-12-08): the same Llama-8B data-scaling
curves without the "Legal outcomes (12-domain pool)" panel, because that corpus is
not a task of the paper. Eight panels in a 2 x 4 grid. Data and styling are those of
make_scaling_curves.py; the original script and scaling_curves_llama8b.pdf are unchanged.
Output: scaling_curves_llama8b_v2.pdf
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

D = Path(__file__).parent
data = json.load(open(D / "scaling_curves_llama8b.json"))

C_MAIN, C_ALT, C_GRP = "#46237a", "#417497", "#369661"

VA_REF = {  # recorded V+A reference (dashed gray line); dagger = floor-harness
    "Creative writing (WritingPrompts)": (.520, "V+A .52$^{\\dagger}$"),
    "Humor (reddit jokes)": (.564, "V+A .56$^{\\dagger}$"),
    "Journalism: press releases": (.648, "A-only .65"),
    "Peer review (venue-confounded; retracted level)": (.690, "V+A .69"),
    "Math Q\\&A (Math.SE)": (.673, "V+A .67"),
    "Software code (PR merge; repo-leaky level)": (.592, "V+A .59"),
    "Patents (partial sweeps)": (.626, "V+A .63"),
}

PANELS = [
    ("Creative writing (WritingPrompts)", [
        ("creative_writing_sweep_llama8b", "ungrouped", C_MAIN, "-"),
        ("creative_writing_clean_sweep_llama8b", "clean build", C_ALT, "-"),
        ("creative_writing_groupsplit_sweep_llama8b", "grouped", C_GRP, "--")]),
    ("Humor (reddit jokes)", [
        ("reddit_humor_sweep_llama8b", "ungrouped", C_MAIN, "-")]),
    ("Journalism: press releases", [
        ("press_release_sweep_llama-8b", "ungrouped (retracted level)", C_MAIN, "-"),
        ("press_release_clean_sweep_llama8b", "deconfounded build", C_GRP, "--"),
        ("press_release_sweep_bradley_terry_llama-8b", "Bradley-Terry", C_ALT, ":")]),
    ("Journalism: homepage newsworthiness", [
        ("homepage_newsworthiness_sweep_llama8b", "ungrouped", C_MAIN, "-"),
        ("homepage_newsworthiness_groupsplit_sweep_llama8b", "grouped", C_GRP, "--")]),
    ("Peer review (venue-confounded; retracted level)", [
        ("peer_review_sweep_llama8b", "ungrouped", C_MAIN, "-")]),
    ("Math Q\\&A (Math.SE)", [
        ("math_se_sweep_llama8b", "ungrouped", C_MAIN, "-")]),
    ("Software code (PR merge; repo-leaky level)", [
        ("code_review_sweep_llama8b", "ungrouped", C_MAIN, "-")]),
    ("Patents (partial sweeps)", [
        ("patents_first_draft_baseline_sweep_llama8b", "first-action", C_MAIN, "-"),
        ("patents_first_draft_with_applicant_cites_sweep_llama8b", "+applicant cites", C_ALT, "-"),
        ("patents_final_outcome_baseline_sweep_llama8b", "final outcome", C_GRP, "--"),
        ("patents_final_outcome_with_examiner_cites_sweep_llama8b", "+examiner cites", "#777777", ":")]),
]

plt.rcParams.update({"font.size": 9.5, "axes.linewidth": .6,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
fig, axes = plt.subplots(2, 4, figsize=(14.6, 5.6), sharex=True)

for ax, (title, series) in zip(axes.flat, PANELS):
    for key, lbl, c, ls in series:
        if key not in data:
            continue
        cur = sorted((float(f), v) for f, v in data[key].items())
        x = [p[0] for p in cur]; y = [p[1] for p in cur]
        ax.plot(x, y, ls, color=c, lw=1.5, marker="o", ms=3.2, label=lbl, alpha=.9)
    ax.set_title(title.replace("\\&", "&"), fontsize=8.6)
    if title in VA_REF:
        v, lab = VA_REF[title]
        ax.axhline(v, color="#555555", lw=.9, ls="--", alpha=.75)
        ax.text(.02, v + .012, lab, fontsize=6.8, color="#555555")
    ax.axhline(.5, color="#999999", lw=.6, ls=(0, (4, 3)))
    ax.set_ylim(.45, .95)
    ax.set_xlim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, lw=.3, color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.2, loc="lower right", handlelength=1.6)
for ax in axes[-1]:
    ax.set_xlabel("fraction of training data", fontsize=9)
for row in axes:
    row[0].set_ylabel("best val AUC", fontsize=9)

fig.tight_layout(pad=.6)
out = D / "scaling_curves_llama8b_v2.pdf"
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
