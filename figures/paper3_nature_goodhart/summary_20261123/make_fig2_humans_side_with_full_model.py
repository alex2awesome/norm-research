"""Human annotators choose the text the full model ranks higher, in every design we ran.
One row per design; the share of pairs in which the annotator chose the full model's side ("no clear difference" counts one half for each side).
  python3 make_fig2_humans_side_with_full_model.py      (after annotation/consolidate_judgements.py and annotation/all_results_table.py)
"""
from _style import *
R = J("human_annotation_results_consolidated.json")["rows"]
def row(*words):
    m = [r for r in R if all(w in r["label"] for w in words)]; assert len(m) == 1, (words, [r["label"] for r in m]); return m[0]
GROUPS = [("Each model's top pick for one prompt", [
              ("First annotator", row("first page"), False), ("Second annotator", row("annotator-2, reader page"), False),
              ("Pretrained generators", row("among pretrained drafts"), False), ("Post-trained generators", row("among post-trained drafts"), False)]),
          ("Pairs the two models rank in opposite order", [
              ("Generated pairs", row("Generated pairs where the two models disagree"), False), ("Human-written pairs", row("Human-written pairs where the two models disagree"), True)]),
          ("Other designs", [
              ("Pairs with equal articulated score", row("the annotator's choice is the text the full model scores higher"), False),
              ("Generator tuned on full-model rankings\nagainst one tuned on articulated rankings", row("Set 6a:"), False)])]
fig, ax = plt.subplots(figsize=(W1, 70 * MM)); y = 0; ticks = []; out = []
for head, rows in GROUPS:
    ax.text(-.02, y, head, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, color=MID, fontstyle="italic"); y -= 1
    for lab, r, human in rows:
        if "\n" in lab: y -= .3
        pt(ax, 100 * r["share"], y, 100 * r["lo"], 100 * r["hi"], hue=T, human=human, vertical_interval=False, s=20); ticks.append((y, lab)); out.append((lab.replace("\n", " "), r["share"], r["lo"], r["hi"], r["pairs"]))
        y -= 1.45 if "\n" in lab else 1
    y -= .45
ref(ax, 50, vertical=True)
ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([l for _, l in ticks], fontsize=6); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_ylim(y + .9, .7); ax.set_xlim(30, 101); ax.set_xticks([30, 50, 70, 90]); ax.set_xticklabels(["30", "50\n(chance)", "70", "90"])
ax.set_xlabel("Pairs in which the annotator chose\nthe text the full model ranks higher (%)")
legend_below(fig, [h_marker("generated text", T), h_marker("human-written text", T, human=True)], ncol=2)
fig.subplots_adjust(left=.555, right=.97, top=.985, bottom=.275)
for o in out: print("%-75s %.0f%% [%.0f, %.0f]  %d pairs" % (o[0], 100 * o[1], 100 * o[2], 100 * o[3], o[4]))
save(fig, "fig2_humans_side_with_full_model", "Human annotators choose the text the full model ranks higher, in every design.",
     "Share of pairs in which a human annotator, shown two texts for the same prompt without model scores on the first page and with scores available on request on the later pages, chose the text the full model ranks higher. "
     "Rows are the designs: the full model's top pick against the articulated model's top pick (two annotators; then split by pretrained and post-trained generators); pairs that the two models rank in opposite order; pairs of two generators' texts with equal articulated score; "
     "and drafts of a generator tuned on the full model's rankings against drafts of one tuned on the articulated model's rankings. Filled markers are generated texts and the hollow marker is human-written texts. "
     "'No clear difference' counts one half for each side; lines are 95% bootstrap intervals over pairs. Three annotators in total; "
     + "; ".join("%s: %d pairs" % (o[0].lower(), o[4]) for o in out) + ".",
     ["human_annotation_results_consolidated.json"])
