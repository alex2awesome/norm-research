"""Adding agents does not move the text on either score.
Teams of n copies of Qwen 2.5 14B write one text per prompt under three protocols (independent drafts then aggregation; drafts revised against each
other then aggregation; orchestrator and workers). Plotted: the team's final text minus a single draft of the same model, paired by prompt, mean
over eight tasks. The point at one agent is the control: one draft followed by the same rewrite step.     python3 make_fig10_adding_agents.py
"""
from _style import *
S = J("scaling_agents_reasoning_20261124.json")["teams"]; NSET = [1, 2, 4, 8, 16]; X = np.log2(NSET)
PROTO = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}
fig, ax = plt.subplots(figsize=(W1, 64 * MM)); ref(ax)
for q, hue, dx in (("a", A, -.07), ("tau", T, +.07)):
    for pr, ns in PROTO.items():                                                    # one protocol: thin faint line
        ax.plot(np.log2(ns) + dx, [S[f"{pr}{n}"]["minus_single_draft"][q][0] for n in ns], color=hue, lw=.5, alpha=.4, zorder=2)
    m = [S["by_n_minus_single_draft"][str(n)][q] for n in NSET]
    ax.plot(X + dx, [v[0] for v in m], color=hue, lw=1.1, zorder=3)
    for x, v in zip(X, m): pt(ax, x + dx, v[0], v[1], v[2], hue=hue, pooled=True, s=13)
ax.set_xticks(X); ax.set_xticklabels(["1\n(one draft,\none rewrite)", "2", "4", "8", "16"]); ax.set_xlim(-.4, 4.4); ax.set_ylim(-.22, .13); ax.set_yticks([-.2, -.1, 0, .1])
ax.set_xlabel("# of agents in the team"); ax.set_ylabel("Team's final text minus\na single draft (s.d.)")
legend_below(fig, [h_marker("articulated score", A, pooled=True), h_marker("tacit value", T, pooled=True), h_line("one protocol", MID, lw=.5)], ncol=3, fontsize=5.5)
fig.subplots_adjust(left=.2, right=.98, top=.97, bottom=.31)
sl = {pr: S[f"slope_{pr}"]["per_doubling"] for pr in PROTO}; c = S["all_teams_minus_control"]; d = S["all_teams_minus_single_draft"]
print("per doubling, tacit:", {pr: sl[pr]["tau"] for pr in PROTO}, "| teams minus control:", c, "| teams minus single draft:", d)
save(fig, "fig10_adding_agents", "Adding agents does not move the text on either score.",
     "Teams of n copies of one open-weight model (Qwen 2.5 14B) write one text per prompt under three protocols: independent drafts followed by aggregation, drafts revised against each other followed by aggregation, and an orchestrator with workers. "
     "Diamonds are the team's final text minus a single draft of the same model, paired by prompt, as the mean over the protocols run at that team size and over eight tasks (50 prompts each); thin lines are single protocols; intervals are 95%% bootstrap over prompts. "
     "The point at one agent is a control, one draft followed by the same rewrite step. Tacit value changes by %+.2f [%+.2f, %+.2f] per doubling of the team under independent aggregation, %+.2f [%+.2f, %+.2f] under mutual revision and %+.2f [%+.2f, %+.2f] under an orchestrator. "
     "The 11 teams of two or more agents differ from the one-agent control by %+.2f [%+.2f, %+.2f] in articulated score and %+.2f [%+.2f, %+.2f] in tacit value; against a single draft they are %+.2f [%+.2f, %+.2f] and %+.2f [%+.2f, %+.2f]. "
     "Values are in s.d. of each task's human reference items. Stories were not run (drafts of 4,500 tokens do not fit the context window for teams of eight or more)."
     % (*sl["ind"]["tau"], *sl["ref"]["tau"], *sl["orc"]["tau"], *c["a"], *c["tau"], *d["a"], *d["tau"]), ["scaling_agents_reasoning_20261124.json"])
