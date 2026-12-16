"""Reasoning buys articulated score and loses tacit value on long-form text.
Qwen 3 4B, 8B and 14B write the same prompts with their reasoning capped at 128 to 8,192 tokens (the answer is written after the reasoning block is
closed). Plotted: text written with reasoning minus text written with thinking off, paired by prompt. a, the four long-form tasks (answer limit of
1,200 tokens or more: Math.SE, Stack Overflow twice, stories). b, the five other tasks.     python3 make_fig11_reasoning_budget.py
"""
from _style import *
S = J("scaling_agents_reasoning_20261124.json"); R = S["reasoning"]; P = S["reasoning_groups"]["pooled_over_models"]
CAPS = [128, 512, 2048, 8192]; X = np.arange(len(CAPS) + 1); MODELS = ["qwen3_4b", "qwen3_8b", "qwen3_14b"]
fig, axes = plt.subplots(1, 2, figsize=(WM, 62 * MM), sharey=True)
for ax, grp, letter, note in ((axes[0], "long", "a", "Math.SE, Stack Overflow, stories"), (axes[1], "short", "b", "headlines, abstracts,\npatent claims, jokes")):
    ref(ax); panel(ax, letter, dx=-.16 if letter == "a" else -.06)
    for q, hue, dx in (("a", A, -.06), ("tau", T, +.06)):
        for m in MODELS:                                                            # one model: thin faint line
            ax.plot(X + dx, [0] + [R[f"{m}__rb{B}"]["minus_thinking_off_" + grp][q][0] for B in CAPS], color=hue, lw=.5, alpha=.4, zorder=2)
        v = [P[f"{grp}__rb{B}"][q] for B in CAPS]
        ax.plot(X + dx, [0] + [e[0] for e in v], color=hue, lw=1.1, zorder=3)
        for x, e in zip(X[1:], v): pt(ax, x + dx, e[0], e[1], e[2], hue=hue, pooled=True, s=12)
    ax.set_xticks(X); ax.set_xticklabels(["off", "128", "512", "2,048", "8,192"]); ax.set_xlim(-.3, 4.35); ax.set_xlabel("Cap on reasoning tokens")
    ax.text(.04, .97 if grp == "long" else .05, note, transform=ax.transAxes, ha="left", va="top" if grp == "long" else "bottom", fontsize=5.5, color=MID)
axes[0].set_ylim(-.42, .5); axes[0].set_yticks([-.4, -.2, 0, .2, .4]); axes[0].set_ylabel("With reasoning minus\nthinking off (s.d.)")
legend_below(fig, [h_marker("articulated score", A, pooled=True), h_marker("tacit value", T, pooled=True), h_line("one model (Qwen 3 4B, 8B, 14B)", MID, lw=.5)], ncol=3, fontsize=5.5)
fig.subplots_adjust(left=.14, right=.985, top=.93, bottom=.3, wspace=.1)
lo, sh = P["long__rb8192"], P["short__rb8192"]; ml = {m: R[f"{m}__rb8192"]["minus_thinking_off_long"] for m in MODELS}
print("long-form, largest cap:", lo, "| other:", sh, "| per model tacit:", {m: ml[m]["tau"] for m in MODELS})
save(fig, "fig11_reasoning_budget", "Reasoning buys articulated score and loses tacit value on long-form text.",
     "Three open-weight models (Qwen 3 4B, 8B and 14B) write the same prompts with their reasoning capped at 128 to 8,192 tokens; the answer is written after the reasoning block is closed, by the model or at the cap. "
     "Diamonds are text written with reasoning minus text written with thinking off, paired by prompt, pooled over the three models; thin lines are single models; intervals are 95%% bootstrap over prompts. "
     "a, The four long-form tasks (answer limit of 1,200 tokens or more: Math.SE answers, Stack Overflow answers under two outcomes, stories): at the largest cap the articulated score rises by %.2f [%.2f, %.2f] and tacit value falls by %.2f [%.2f, %.2f] "
     "(by model: %.2f, %.2f and %.2f), and the full-model score changes by %+.2f [%+.2f, %+.2f]. b, The five other tasks (two headline tasks, paper abstracts, patent claims, hashtag jokes): articulated score %+.2f [%+.2f, %+.2f], tacit value %+.2f [%+.2f, %+.2f]. "
     "The models use a mean of about 300 to 500 reasoning tokens on headlines and abstracts and 4,300 to 5,000 on Math.SE at the largest cap. The split into long-form and other tasks was made after seeing the results by task. "
     "Values are in s.d. of each task's human reference items; 50 prompts and six candidates per prompt and task."
     % (lo["a"][0], lo["a"][1], lo["a"][2], -lo["tau"][0], -lo["tau"][2], -lo["tau"][1], -ml["qwen3_4b"]["tau"][0], -ml["qwen3_8b"]["tau"][0], -ml["qwen3_14b"]["tau"][0], *lo["zd"], *sh["a"], *sh["tau"]), ["scaling_agents_reasoning_20261124.json"])
