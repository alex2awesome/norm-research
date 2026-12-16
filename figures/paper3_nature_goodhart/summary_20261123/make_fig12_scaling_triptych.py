"""Three ways of scaling a text generator on one axis: model size (a), reasoning budget (b), number of agents in a team (c), and what each does to the
articulated score and the tacit value of the generated text. One shared y axis: the change from the smallest model of the family (a), from thinking
off (b), from a single draft (c), in s.d. of each task's human reference items.

  fig12_scaling_triptych              all three panels on the nine first tasks (the size ladder exists only for those)
  fig12b_scaling_triptych_all_tasks   a unchanged; b and c on every task fitted so far (make_fig12b_scaling_triptych_all_tasks.py calls draw("all"))

Data (read only):
  a  RES/pool_plane_sizes.json: tasks[task][generator]["level_a" | "level_tau"], families[generator] = {line, position (B params), label}.
     Open-weight families with three or more sizes: Qwen 2.5 (3-72B), Llama 3 (1-70B), Gemma 3 (4-27B). Llama 3 1B has no best-paper texts, so the
     Llama thin line (change from 1B) is the mean over the eight tasks that have its 1B; its slope on that task uses its 3B, 8B and 70B.
     MEAN OVER FAMILIES = a per-doubling slope: within each family and task, the OLS slope of the level on log2(parameters); the mean of the three
     family slopes (each family one unit); the mean over tasks; 95% bootstrap over the nine tasks. Drawn as a straight line over the mean family
     span (from the geometric mean of the three smallest models to the geometric mean of the three largest, 4.5 doublings), with the diamond and
     interval at its end. Why: the families share no common size and differ in span (2.8 to 6.1 doublings), so a mean at matched size steps
     would drop families at the upper steps or interpolate between their sizes; the slope uses every model of each family.
  b  RES/scaling_agents_reasoning_all_20261124.json reasoning.all_models[group]["rb<B>"] (mean of Qwen 3 4B, 8B, 14B on the same prompt, minus
     thinking off) and reasoning.by_model[group]["<model>__rb<B>"] (thin lines).
  c  same json, teams.groups[group].by_n_minus_single_draft[n] (mean over the protocols run at that size); thin lines: one protocol, from
     teams.setups (all tasks) or, for the nine first tasks, _fig12_team_protocols.json (written by _fig12_team_protocols.py from the same
     readout, checked against the json).
    python3 make_fig12_scaling_triptych.py
"""
from _style import *

SZ = J("pool_plane_sizes.json"); FAM = SZ["families"]; TID = list(SZ["tasks"])
# 2026-11-26: the size ladder on all 30 tasks (sizes_readout.py with SIZES_ALL=1: the nine first tasks + the 21 of lane_sizes_all_20261125.sh, tag
# osall). fig12_scaling_triptych ("nine") keeps SZ; the all-task figures (fig12b, fig12c, fig12d, fig12e) read SZ_ALL. size_panel(SZ_ALL) draws its
# bootstrap from its own seed, so every figure that calls it shows the same interval.
SZ_ALL_FILE = os.path.join(RES, "pool_plane_sizes_all.json")
SZ_ALL = J("pool_plane_sizes_all.json") if os.path.exists(SZ_ALL_FILE) else SZ; TID_ALL = list(SZ_ALL["tasks"])
SC = J("scaling_agents_reasoning_all_20261124.json"); RE, TE = SC["reasoning"], SC["teams"]
PROT = json.load(open(os.path.join(HERE, "_fig12_team_protocols.json")))["groups"]
LINES = ("Qwen 2.5", "Llama 3", "Gemma 3")
QS = (("a", "level_a", A), ("tau", "level_tau", T))                     # json key in the scaling file, key in the sizes file, hue
CAPS = [128, 512, 2048, 8192]; MODELS = ["qwen3_4b", "qwen3_8b", "qwen3_14b"]
NSET = [1, 2, 4, 8, 16]; PROTO = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}
PNAME = {"ind": "independent, then aggregate", "ref": "refine, then aggregate", "orc": "orchestrator and workers"}
rng = np.random.default_rng(20261125)
lx = np.log10
r3 = lambda v: [round(float(x), 3) for x in v]


def size_panel(S=None):
    """thin lines: change from the family's smallest model, mean over tasks; mean: per-doubling slope (see the docstring).
    S: the sizes json (default SZ, the nine first tasks, on the module's seeded rng as before; any other S draws from its own seed 20261126)"""
    S = SZ if S is None else S; tid = list(S["tasks"]); g = rng if S is SZ else np.random.default_rng(20261126)
    fams = {ln: sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"]) for ln in LINES}
    thin, slopes_t, ends = {}, {q: [] for q, _, _ in QS}, {}
    for ln, fs in fams.items():
        for q, k, _ in QS:
            tk = [t for t in tid if fs[0] in S["tasks"][t]]
            thin[(ln, q)] = [(FAM[f]["position"], float(np.mean([S["tasks"][t][f][k] - S["tasks"][t][fs[0]][k] for t in tk]))) for f in fs]
            ends[(ln, q)] = dict(smallest=FAM[fs[0]]["label"], largest=FAM[fs[-1]]["label"], change=round(thin[(ln, q)][-1][1], 3), n_tasks=len(tk))
    fam_slope = {}
    for q, k, _ in QS:
        per_task = []
        for t in tid:
            s = []
            for ln, fs in fams.items():
                have = [f for f in fs if f in S["tasks"][t]]
                b = np.polyfit(np.log2([FAM[f]["position"] for f in have]), [S["tasks"][t][f][k] for f in have], 1)[0]; s.append(b)
                fam_slope.setdefault((ln, q), []).append(b)
            per_task.append(np.mean(s))
        slopes_t[q] = np.array(per_task)
    span = float(np.mean([np.log2(FAM[fs[-1]]["position"] / FAM[fs[0]]["position"]) for fs in fams.values()]))
    x0 = float(np.exp(np.mean([np.log(FAM[fs[0]]["position"]) for fs in fams.values()]))); x1 = x0 * 2 ** span
    mean = {}
    for q, _, _ in QS:
        v = slopes_t[q]; bs = np.array([g.choice(v, len(v)).mean() for _ in range(5000)])
        sl = [v.mean(), *np.percentile(bs, [2.5, 97.5])]
        mean[q] = dict(per_doubling=r3(sl), over_mean_span=r3(np.array(sl) * span))
    return dict(thin=thin, mean=mean, x0=x0, x1=x1, span=span, ends=ends, fam_slope={f"{ln} {q}": round(float(np.mean(v)), 3) for (ln, q), v in fam_slope.items()})


def draw(version):
    nine = version == "nine"; grp = "nine first tasks" if nine else "all tasks"
    name = "fig12_scaling_triptych" if nine else "fig12b_scaling_triptych_all_tasks"
    P = RE["all_models"][grp]; PM = RE["by_model"][grp]; G = TE["groups"][grp]["by_n_minus_single_draft"]
    proto = {k: e for k, e in PROT[grp].items()} if nine else {k: dict(n_tasks=e["n_tasks"], **e["minus_single_draft"]) for k, e in TE["setups"].items()}
    SZv = SZ if nine else SZ_ALL; TIDv = list(SZv["tasks"])                   # 2026-11-26: panel a of fig12b on all 30 tasks
    SA = size_panel(SZv)

    fig, axes = plt.subplots(1, 3, figsize=(W2, 62 * MM), sharey=True, gridspec_kw=dict(width_ratios=[1.12, 1, 1]))
    for ax in axes: ref(ax)

    # ---- a, model size
    ax = axes[0]
    for q, _, hue in QS:
        for ln in LINES:
            xs, ys = zip(*SA["thin"][(ln, q)])
            ax.plot(lx(xs), ys, color=hue, lw=.5, alpha=.4, zorder=2)
            faint(ax, lx(xs), ys, hue=hue, s=3, alpha=.4)
        m = SA["mean"][q]["over_mean_span"]; dx = -.025 if q == "a" else .025
        ax.plot(lx([SA["x0"], SA["x1"]]), [0, m[0]], color=hue, lw=1.1, zorder=3)
        pt(ax, lx(SA["x1"]) + dx, m[0], m[1], m[2], hue=hue, pooled=True, s=12)
    # families are named in the panel note by their span (labels at the line ends collide: Gemma 3 ends on the Qwen 2.5 line, next to the intervals)
    TK = [1, 3, 8, 32, 72]
    ax.set_xticks(lx(TK)); ax.set_xticklabels([str(t) for t in TK]); ax.set_xlim(lx(.7), lx(115)); ax.spines["bottom"].set_bounds(lx(.7), lx(115))
    ax.set_xlabel("Parameters (billions)")

    # ---- b, reasoning budget
    ax = axes[1]; X = np.arange(len(CAPS) + 1)
    for q, _, hue in QS:
        dx = -.06 if q == "a" else .06
        for mdl in MODELS:
            ax.plot(X + dx, [0] + [PM[f"{mdl}__rb{B}"][q][0] for B in CAPS], color=hue, lw=.5, alpha=.4, zorder=2)
        v = [P[f"rb{B}"][q] for B in CAPS]
        ax.plot(X + dx, [0] + [e[0] for e in v], color=hue, lw=1.1, zorder=3)
        for x, e in zip(X[1:], v): pt(ax, x + dx, e[0], e[1], e[2], hue=hue, pooled=True, s=12)
    ax.set_xticks(X); ax.set_xticklabels(["off", "128", "512", "2,048", "8,192"]); ax.set_xlim(-.35, 4.35); ax.set_xlabel("Cap on reasoning tokens")
    nb = sorted({P[f"rb{B}"]["n_tasks"] for B in CAPS})

    # ---- c, agents in a team
    ax = axes[2]; X = np.log2(NSET)
    for q, _, hue in QS:
        dx = -.07 if q == "a" else .07
        for pr, ns in PROTO.items():
            ax.plot(np.log2(ns) + dx, [proto[f"{pr}{n}"][q][0] for n in ns], color=hue, lw=.5, alpha=.4, zorder=2)
        m = [G[str(n)][q] for n in NSET]
        ax.plot(X + dx, [v[0] for v in m], color=hue, lw=1.1, zorder=3)
        for x, v in zip(X, m): pt(ax, x + dx, v[0], v[1], v[2], hue=hue, pooled=True, s=12)
    ax.set_xticks(X); ax.set_xticklabels(["1", "2", "4", "8", "16"]); ax.set_xlim(-.4, 4.4)
    ax.text(0, -.15, "one draft,\none rewrite", ha="center", va="top", fontsize=5.5, color=MID, linespacing=1.1)
    ax.set_xlabel("Number of agents in the team")
    nc = [G[str(n)]["n_tasks"] for n in NSET]

    # ---- shared
    axes[0].set_ylim(-.62, 1.25); axes[0].set_yticks([-.4, 0, .4, .8, 1.2]); axes[0].set_yticklabels(["−0.4", "0", "0.4", "0.8", "1.2"])
    axes[0].set_ylabel("Change from the smallest model,\nthinking off or a single draft (s.d.)")
    for ax in axes[1:]: ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    num = {9: "nine", 8: "eight"}
    wt = lambda n: num.get(n, str(n))
    span = lambda ln: "%s, %s to %s" % (ln, SA["ends"][(ln, "a")]["smallest"], SA["ends"][(ln, "a")]["largest"])
    notes = ["%s tasks\n" % wt(len(TIDv)) + "\n".join(span(ln) for ln in ("Llama 3", "Qwen 2.5", "Gemma 3")),
             "%s tasks; Qwen 3 4B, 8B, 14B" % "/".join(wt(n) for n in nb),
             ("%s tasks (%s at 16 agents); Qwen 2.5 14B" % (wt(nc[0]), wt(nc[-1]))) if nc[-1] != nc[0] else "%s tasks; Qwen 2.5 14B" % wt(nc[0])]
    for ax, note in zip(axes, notes): ax.text(.04, .98, note[0].upper() + note[1:], transform=ax.transAxes, ha="left", va="top", fontsize=5.5, color=MID, linespacing=1.35)
    legend_below(fig, [h_marker("articulated score", A, pooled=True), h_marker("tacit value", T, pooled=True),
                       h_line("one model family (a), model (b) or protocol (c)", MID, lw=.5)], ncol=3, fontsize=5.5, y=.015)
    fig.subplots_adjust(left=.085, right=.985, top=.93, bottom=.255, wspace=.1)
    pa = axes[0].get_position(); panel(axes[0], "a", dx=(.004 - pa.x0) / pa.width, dy=1.02)
    for ax, l in zip(axes[1:], "bc"): panel(ax, l, dx=-.05, dy=1.02)

    # ---- numbers
    ma, mt = SA["mean"]["a"], SA["mean"]["tau"]; b8a, b8t = P["rb8192"]["a"], P["rb8192"]["tau"]; c16a, c16t = G["16"]["a"], G["16"]["tau"]
    f = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(v)
    print(name, "| a per doubling A", f(ma["per_doubling"]), "T", f(mt["per_doubling"]), "| over %.2f doublings A" % SA["span"], f(ma["over_mean_span"]), "T", f(mt["over_mean_span"]))
    print("   family ends:", SA["ends"]); print("   family slopes:", SA["fam_slope"])
    print("   b 8,192:", f(b8a), f(b8t), "n_tasks", P["rb8192"]["n_tasks"], "| c 16:", f(c16a), f(c16t), "n_tasks", G["16"]["n_tasks"])
    tasks_b = "the nine first tasks" if nine else ("all %d tasks" % P["rb8192"]["n_tasks"] if P["rb8192"]["n_tasks"] >= len(TID_ALL) else "the %d tasks fitted so far" % P["rb8192"]["n_tasks"])
    tasks_c = "the nine first tasks (eight at 16 agents: stories stop at eight)" if nine else "all %d tasks (%d at 16 agents: stories and novel openings stop at eight)" % (G["1"]["n_tasks"], G["16"]["n_tasks"])
    cap = ("Three ways of scaling a text generator, each against the same two scores of its texts: articulated score and tacit value, in s.d. of each task's human reference items, "
           "as the change from the smallest model of the family (a), from thinking off (b) or from a single draft (c). "
           "a, Open-weight families with three or more sizes (Qwen 2.5 3B to 72B, Llama 3 1B to 70B, Gemma 3 4B to 27B) on the nine first tasks; thin lines are one family, the mean over tasks of each model minus the family's smallest model "
           "(Llama 3 1B has no best-paper texts: eight tasks). The thick line is the mean of the three families' within-family slopes per doubling of parameters (articulated score %s, tacit value %s per doubling; 95%% bootstrap over the nine tasks), "
           "drawn over the families' mean span of %.1f doublings (geometric means %.1fB to %.0fB); the diamond is its end, %s and %s. "
           "b, Qwen 3 4B, 8B and 14B with reasoning capped at 128 to 8,192 tokens, minus thinking off on the same prompt, on %s; diamonds are the mean of the three models on the same prompt, thin lines single models; "
           "at 8,192 tokens articulated score %s, tacit value %s. "
           "c, Teams of Qwen 2.5 14B under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), the team's final text minus a single draft, on %s; "
           "diamonds are the mean over the protocols run at that size, thin lines single protocols; the point at one agent is one draft followed by the same rewrite step; at 16 agents articulated score %s, tacit value %s. "
           "Intervals in b and c are 95%% bootstrap over prompts (up to 50 per task)."
           % (f(ma["per_doubling"]), f(mt["per_doubling"]), SA["span"], SA["x0"], SA["x1"], f(ma["over_mean_span"]), f(mt["over_mean_span"]), tasks_b, f(b8a), f(b8t), tasks_c, f(c16a), f(c16t)))
    na = len(TIDv); nl1 = SA["ends"][("Llama 3", "a")]["n_tasks"]
    if not nine:                                                               # 2026-11-26: panel a on all 30 tasks
        cap = (cap.replace("on the nine first tasks; thin lines", "on all %d tasks; thin lines" % na)
                  .replace("(Llama 3 1B has no best-paper texts: eight tasks)", "(Llama 3 1B on %d tasks)" % nl1)
                  .replace("95% bootstrap over the nine tasks", "95%% bootstrap over the %d tasks" % na))
    save(fig, name, "Three ways of scaling a generator on one axis: model size, reasoning budget and team size, against articulated score and tacit value"
         + (" (nine first tasks)." if nine else " (every task fitted so far)."), cap,
         [SZ_ALL_FILE if not nine else os.path.join(RES, "pool_plane_sizes.json"), os.path.join(RES, "scaling_agents_reasoning_all_20261124.json")] + ([os.path.join(HERE, "_fig12_team_protocols.json")] if nine else []))
    # numbers for the gallery json
    jf = os.path.join(HERE, name + ".json"); j = json.load(open(jf))
    j["numbers"] = dict(
        units="s.d. of each task's human reference items; [estimate, 2.5%, 97.5%]",
        a_model_size=dict(tasks=len(TIDv), families={ln: dict(sizes=[FAM[g]["label"] for g in sorted([g for g in FAM if FAM[g]["line"] == ln], key=lambda g: FAM[g]["position"])],
                                                                  change_smallest_to_largest=dict(a=SA["ends"][(ln, "a")]["change"], tau=SA["ends"][(ln, "tau")]["change"]),
                                                                  n_tasks=SA["ends"][(ln, "a")]["n_tasks"], slope_per_doubling=dict(a=SA["fam_slope"][f"{ln} a"], tau=SA["fam_slope"][f"{ln} tau"])) for ln in LINES},
                          mean_of_family_changes_smallest_to_largest=dict(a=round(float(np.mean([SA["ends"][(ln, "a")]["change"] for ln in LINES])), 3), tau=round(float(np.mean([SA["ends"][(ln, "tau")]["change"] for ln in LINES])), 3)),
                          slope_per_doubling=dict(a=ma["per_doubling"], tau=mt["per_doubling"]),
                          largest_step=dict(drawn_at_B_params=round(SA["x1"], 1), from_B_params=round(SA["x0"], 2), doublings=round(SA["span"], 2), a=ma["over_mean_span"], tau=mt["over_mean_span"]),
                          interval="95%% bootstrap over the %s tasks (5,000 draws)" % ("nine" if nine else len(TIDv))),
        b_reasoning=dict(group=grp, by_cap={str(B): dict(n_tasks=P[f"rb{B}"]["n_tasks"], a=P[f"rb{B}"]["a"], tau=P[f"rb{B}"]["tau"]) for B in CAPS},
                         by_model_8192={mdl: dict(a=PM[f"{mdl}__rb8192"]["a"], tau=PM[f"{mdl}__rb8192"]["tau"]) for mdl in MODELS}, interval="95% bootstrap over prompts"),
        c_teams=dict(group=grp, by_n={str(n): dict(n_tasks=G[str(n)]["n_tasks"], a=G[str(n)]["a"], tau=G[str(n)]["tau"]) for n in NSET},
                     by_protocol={f"{pr}{n}": dict(protocol=PNAME[pr], n_tasks=proto[f"{pr}{n}"]["n_tasks"], a=proto[f"{pr}{n}"]["a"][0], tau=proto[f"{pr}{n}"]["tau"][0]) for pr, ns in PROTO.items() for n in ns},
                     interval="95% bootstrap over prompts"))
    j["panel_a_mean_method"] = ("Mean over families = the mean of the three families' within-family OLS slopes of the level on log2(parameters), per task, then the mean over the nine tasks "
                                "(95%% bootstrap over tasks); drawn as a straight line from zero at the geometric mean of the three smallest models (%.2fB) over the families' mean span "
                                "(%.2f doublings, to %.1fB), with the diamond and interval at its end. Chosen because the families share no common size and differ in span (2.8 to 6.1 doublings): "
                                "a mean at matched size steps would drop families at the upper steps or interpolate between their sizes, while the slope uses every model of each family "
                                "and weights each family equally. Llama 3 1B has no best-paper texts: its thin line is over eight tasks and its best-paper slope uses 3B, 8B and 70B." % (SA["x0"], SA["span"], SA["x1"]))
    if not nine:
        j["panel_a_mean_method"] = (j["panel_a_mean_method"].replace("then the mean over the nine tasks", "then the mean over the %d tasks" % na)
                                    .replace("its thin line is over eight tasks", "its thin line is over %d tasks" % nl1))
    json.dump(j, open(jf, "w"), indent=1)


if __name__ == "__main__":
    draw("nine")
