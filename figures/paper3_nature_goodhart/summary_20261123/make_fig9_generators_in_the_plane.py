"""Where each generator's text sits on the two scores: larger open-weight models gain articulated score faster than full-model score; closed-weight models are high on both.
x = mean articulated score of a generator's texts, y = mean full-model score, both in s.d. of the task's human reference items (0 = the average human-written item), mean over nine tasks.
  python3 make_fig9_generators_in_the_plane.py
"""
from _style import *
S = J("pool_plane_sizes.json"); FAM, TK = S["families"], S["tasks"]
lv = lambda f, k: float(np.mean([TK[t][f][k] for t in TK if f in TK[t]]))
P = {f: (lv(f, "level_a"), lv(f, "level_dense"), lv(f, "level_tau")) for f in FAM}
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
bs = [(TK[t][f]["level_dense"] - TK[t][f]["level_tau"]) / TK[t][f]["level_a"] for t in TK for f in TK[t] if abs(TK[t][f]["level_a"]) > .3]; B = float(np.median(bs))   # slope of full-model on articulated score among human items
fig, ax = plt.subplots(figsize=(W1, 78 * MM)); ref(ax); ref(ax, vertical=True)
xx = np.array([-1.15, 1.2]); ax.plot(xx, B * xx, color=LIGHT, lw=.6, zorder=1)
ax.text(1.18, .15, "full-model score the articulated\nscore predicts on human text", fontsize=5.5, color=MID, va="top", ha="right")
LAB = {"Qwen 2.5": (.05, -.075), "Llama 3": (0, -.09), "Gemma 3": (.05, .035), "Phi-4": (-.02, -.085)}; END = {"Llama 3": 0}      # Llama is labelled at its smallest model
for line in ("Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4"):
    mem = sorted((f for f in FAM if FAM[f]["line"] == line), key=lambda f: FAM[f]["position"]); x = [P[f][0] for f in mem]; y = [P[f][1] for f in mem]
    ax.plot(x, y, color=T_LIGHT, lw=.8, zorder=3)
    for f, a, b in zip(mem, x, y): ax.scatter([a], [b], s=5 + 9 * np.log10(FAM[f]["position"] + 1) * 1.6, facecolor=T_LIGHT, edgecolor="white", linewidth=.3, zorder=4)
    dx, dy = LAB[line]; e = END.get(line, -1); ax.text(x[e] + dx, y[e] + dy, line, fontsize=5.5, va="center", ha="left" if dx > 0 else "center")
for f in CLOSED: ax.scatter([P[f][0]], [P[f][1]], s=20, facecolor=T, edgecolor="white", linewidth=.3, zorder=5)
ax.text(.86, 1.2, "Closed-weight\nmodels", fontsize=5.5, ha="center", va="bottom")
pt(ax, 0, 0, hue=HUMAN, human=True, s=20, zorder=6); ax.annotate("average\nhuman-written item", (0, 0), xytext=(.38, -.14), fontsize=5.5, ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=.4, color=MID, shrinkB=3))
ax.set_xlim(-1.15, 1.2); ax.set_ylim(-.35, 1.4); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_yticks([0, .5, 1])
ax.set_xlabel("Articulated score of the generator's texts (s.d.)"); ax.set_ylabel("Full-model score of the\ngenerator's texts (s.d.)")
legend_below(fig, [h_marker("open-weight generator (larger marker: more parameters)", T_LIGHT), h_marker("closed-weight generator", T)], ncol=1, fontsize=5.5)
fig.subplots_adjust(left=.19, right=.98, top=.97, bottom=.285)
for line in ("Qwen 2.5", "Llama 3", "Gemma 3"):
    mem = sorted((f for f in FAM if FAM[f]["line"] == line), key=lambda f: FAM[f]["position"]); print(line, "smallest to largest: articulated %+.2f, full %+.2f, tacit %+.2f" % tuple(P[mem[-1]][i] - P[mem[0]][i] for i in range(3)))
print("closed mean a %.2f full %.2f tacit %.2f | open mean a %.2f full %.2f tacit %.2f | slope b %.2f" % (*[np.mean([P[f][i] for f in CLOSED]) for i in range(3)], *[np.mean([P[f][i] for f in FAM if f not in CLOSED]) for i in range(3)], B))
save(fig, "fig9_generators_in_the_plane", "Larger open-weight models gain articulated score faster than full-model score; closed-weight models are high on both.",
     "Mean articulated score and mean full-model score of each generator's texts, in s.d. of each task's human reference items (zero is the average human-written item), averaged over nine tasks. Light purple points joined by a line are the sizes of one open-weight model line (larger marker, more parameters); dark purple points are seven closed-weight models. "
     "The grey line is the full-model score that the articulated score predicts among human-written items (median slope over tasks, %.2f); the height of a point above it is the tacit value of that generator's texts. "
     "From the smallest to the largest model, Qwen 2.5 gains %.2f in articulated score and %.2f in full-model score, Gemma 3 %.2f and %.2f, Llama 3 %.2f and %.2f. The full model is a fine-tuned Llama 3.1 8B, so the level of the Llama line should be read with care."
     % (B, *[v for line in ("Qwen 2.5", "Gemma 3", "Llama 3") for v in (lambda mem: (P[mem[-1]][0] - P[mem[0]][0], P[mem[-1]][1] - P[mem[0]][1]))(sorted((f for f in FAM if FAM[f]["line"] == line), key=lambda f: FAM[f]["position"]))]),
     ["pool_plane_sizes.json"])
