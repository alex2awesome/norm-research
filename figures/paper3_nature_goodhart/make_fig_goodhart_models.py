#!/usr/bin/env python3
"""For author review (not in the paper): the generated-text test by generator model.

Data: the generator size ladder (20 post-trained generators, nine tasks, the same 50 prompts per task, six candidates per
prompt and generator). pool_plane_sizes.json (sizes_readout.py) and pool_plane_sizes_pressure.json (sizes_pressure.py).

Groupings (mine, stated in each figure):
  size group   open weights, 8B or smaller | open weights, 12B or larger | closed weights, smallest tier | closed weights, larger tiers
  family       Qwen 2.5, Llama 3, Gemma 3, Claude, OpenAI (Phi-4 is a single model and is drawn in grey)

Pressure figures (the quantity of fig_goodhart_pressure, one curve per generator = mean over the nine tasks):
  fig_goodhart_pressure_models_v1          all generators in one shade; human-written items of the same tasks beside them
  fig_goodhart_pressure_models_v2          coloured by size group; right panel = group means
  fig_goodhart_pressure_models_v3          coloured by family; right panel = family means
  fig_goodhart_pressure_models_v3_panels   one panel per family, lines shaded from the smallest to the largest model
Group figures (the quantity of fig_goodhart_groups: tacit value of the articulated model's pick, best of six per prompt):
  fig_goodhart_groups_models_v1            by field, one marker per generator, one shade
  fig_goodhart_groups_models_v2            by field, generators in four columns by size group
  fig_goodhart_groups_models_v3            by field, generators in columns by family, ordered small to large within a column
  fig_goodhart_groups_models_bymodel       by generator; markers are tasks; second panel removes each task's mean
  fig_goodhart_groups_models_bytask        one panel per task; the value against model size, one line per family
  fig_goodhart_groups_models_heatmap       generator by task table, shaded by the value
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import nature_style as NS
from nature_style import W1, W2, MM, INK, MID, LIGHT, RULE, A_COL, T_COL, V_COL
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
S, P = J("pool_plane_sizes.json"), J("pool_plane_sizes_pressure.json"); FAM = S["families"]
YLAB = "Tacit value of the articulated\nmodel's pick (s.d.)"

# ---------------------------------------------------------------------------------------------------- groupings and encodings
LINES = ["Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4", "Claude", "OpenAI"]
MODELS = sorted(FAM, key=lambda f: (LINES.index(FAM[f]["line"]), FAM[f]["position"]))
CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
group = lambda f: ("closed" if f in CLOSED else "open") + "_" + ("small" if f in SMALL else "large")
# hue = open or closed weights (validated pair: CVD dE 21.9); small models are the lighter tint, a dashed line and an open marker
G = {"open_small":   dict(lab="Open weights, 8B or smaller",    col="#EFA273", ls=(0, (3.2, 1.6)), fill=False, base="#D55E00"),
     "open_large":   dict(lab="Open weights, 12B or larger",    col="#D55E00", ls="-",             fill=True,  base="#D55E00"),
     "closed_small": dict(lab="Closed weights, smallest tier",  col="#6FAEDB", ls=(0, (3.2, 1.6)), fill=False, base="#0072B2"),
     "closed_large": dict(lab="Closed weights, larger tiers",   col="#0072B2", ls="-",             fill=True,  base="#0072B2")}
GORDER = list(G)
# five families: Okabe-Ito hues (validator: all checks pass; two pairs need a second cue, so each family also has its own marker and a direct label)
L = {"Qwen 2.5": dict(col="#0072B2", mk="o"), "Llama 3": dict(col="#D55E00", mk="s"), "Gemma 3": dict(col="#009E73", mk="^"),
     "Phi-4": dict(col=MID, mk="X"), "Claude": dict(col="#CC79A7", mk="D"), "OpenAI": dict(col="#E69F00", mk="v")}
line_of = lambda f: FAM[f]["line"]

TASKS = [("mathse_bounty", "Math.SE\nbounty", "Math"), ("so_votes", "Stack Overflow\nvotes", "Code"), ("so_accepted", "Stack Overflow\naccepted", "Code"),
         ("homepage_curation_storygrouped", "Homepage\nplacement", "Journalism"), ("bbc_mostread", "BBC\nmost-read", "Journalism"), ("patent_outcome", "Patent\ngranted", "Law"),
         ("hashtagwars_verdict", "#HashtagWars\nstaff picks", "Humor"), ("peer_bestpaper", "Best-paper\naward", "Peer Review"), ("reedsy_contest", "Reedsy\nshortlist", "Creative Writing")]
FIELDS = ["Math", "Code", "Journalism", "Law", "Humor", "Peer Review", "Creative Writing"]          # the order of Figure 1 of the paper
TID = [t for t, _, _ in TASKS]
V = np.array([[S["tasks"][t].get(f, {}).get("tau_pick", [np.nan])[0] for t in TID] for f in MODELS])           # generators x tasks
LO = np.array([[S["tasks"][t].get(f, {}).get("tau_pick", [np.nan] * 3)[1] for t in TID] for f in MODELS])
HI = np.array([[S["tasks"][t].get(f, {}).get("tau_pick", [np.nan] * 3)[2] for t in TID] for f in MODELS])
fmean = lambda v: float(np.mean(v[~np.isnan(v)])) if (~np.isnan(v)).any() else np.nan                # Llama 3 1B has no best-paper candidates (eight tasks)
VF = np.array([[fmean(V[i, [j for j, (_, _, fl) in enumerate(TASKS) if fl == F]]) for F in FIELDS] for i in range(len(MODELS))])      # generators x fields


def dodge(ys, gap):
    """move label positions apart so that neighbours are at least `gap` apart; order is kept"""
    out = np.array(ys, float); order = np.argsort(out)
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap - 1e-9:
                mid = (out[a] + out[b]) / 2; out[a], out[b] = mid - gap / 2, mid + gap / 2; moved = True
        if not moved: break
    return out


def tint(col, k):
    """mix a colour with white: k = 0 white, k = 1 the colour"""
    c = np.array(to_rgb(col)); return tuple(1 - k * (1 - c))


# ==================================================================================================== pressure figures
NN = [str(n) for n in P["ns"]]; X = np.arange(len(NN))
CUR = {f: np.mean([e["tau"] for e in P["generated"][f].values()], 0) for f in MODELS}
HUMT = {t: np.array(P["human"][t]["tau"]) for t in TID}; HUM = np.mean(list(HUMT.values()), 0)
FEW = 5.5                                                             # from n = 128 a pick rests on fewer than five of a generator's ~300 texts per task


def paxis(ax, right=None):
    ax.axvspan(FEW, len(NN) - .7, color="#f3f3f3", lw=0, zorder=0); ax.plot([-.3, len(NN) - .7], [0, 0], color=INK, lw=.5, zorder=1)
    ax.set_xticks(X); ax.set_xticklabels(NN); ax.set_xlim(-.3, right if right else len(NN) - .7); ax.set_xlabel("Selection pressure (best of n)", x=(len(NN) / 2 - .2) / ((right if right else len(NN) - .7) + .3))
    ax.spines["bottom"].set_bounds(-.3, len(NN) - .7)


def few_note(ax):
    ax.text((FEW + len(NN) - .7) / 2, .975, "fewer than\nfive texts per task\ndecide the pick", transform=ax.get_xaxis_transform(), fontsize=5, color=MID, ha="center", va="top", linespacing=1.15)


def end_labels(ax, items, gap=.105, x0=None):
    """items: (label, y at the right end, colour, line style); labels in ink beside the line ends, with a short leader in the series colour"""
    x0 = len(NN) - 1 if x0 is None else x0; yy = dodge([y for _, y, _, _ in items], gap)
    for (lab, y, col, ls), yl in zip(items, yy):
        ax.plot([x0 + .08, x0 + .42], [y, yl], color=col, lw=.6, ls="-", clip_on=False, zorder=4)
        ax.text(x0 + .5, yl, lab, fontsize=5.5, va="center", ha="left", color=INK)


def pressure_summary(name, key, order, style, label, head):
    """left: one line per generator in its group's colour; right: group means and the human-written items, labelled at the line ends"""
    fig, axes = plt.subplots(1, 2, figsize=(W2, 72 * MM), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.42]))
    ax = axes[0]; paxis(ax); few_note(ax)
    for f in MODELS:
        st = style(key(f)); ax.plot(X, CUR[f], color=st["col"], lw=.75, ls=st.get("ls", "-"), alpha=.9, zorder=3)
    ax.plot(X, HUM, color=INK, lw=.9, ls=(0, (1, 1.2)), zorder=4)
    ax.text(.03, .05, f"One line per generator ({len(MODELS)}),\nmean over nine tasks", transform=ax.transAxes, fontsize=6.5, color=MID, va="bottom")
    ax = axes[1]; paxis(ax, right=len(NN) + 3.5); items = []
    for g in order:
        mem = [f for f in MODELS if key(f) == g]
        if not mem: continue
        st = style(g); m = np.mean([CUR[f] for f in mem], 0)
        ax.plot(X, m, color=st["col"], lw=1.5 if len(mem) > 1 else .9, ls=st.get("ls", "-"), marker=st.get("mk"), ms=3.2, mfc=st["col"] if st.get("fill", True) else "white", mec=st["col"], mew=.7, zorder=3)
        items.append((f"{label(g)} ({len(mem)})", m[-1], st["col"], st.get("ls", "-")))
    ax.plot(X, HUM, color=INK, lw=.9, ls=(0, (1, 1.2)), zorder=4); items.append(("Human-written items", HUM[-1], INK, "-"))
    end_labels(ax, items); ax.text(.03, .05, head, transform=ax.transAxes, fontsize=6.5, color=MID, va="bottom")
    axes[0].set_ylim(-1.4, .5); axes[0].set_yticks([-1, -.5, 0, .5]); axes[0].set_ylabel(YLAB)
    for lab, a in zip("ab", axes): NS.panel(a, lab, dx=-.17 if lab == "a" else -.03, dy=1.02)
    fig.subplots_adjust(left=.075, right=.995, top=.93, bottom=.135, wspace=.05)
    NS.save(fig, HERE, name)


# v1: every generator in one shade, human-written items of the same nine tasks beside them
fig, axes = plt.subplots(1, 2, figsize=(W2, 72 * MM), sharey=True)
ax = axes[0]; paxis(ax); few_note(ax)
for f in MODELS: ax.plot(X, CUR[f], color=T_COL, lw=.6, alpha=.5, zorder=2)
ax.plot(X, np.median([CUR[f] for f in MODELS], 0), color=INK, lw=1.4, zorder=5)
ax.text(.03, .05, f"Generated candidates\n{len(MODELS)} generators, each the mean over nine tasks", transform=ax.transAxes, fontsize=6.5, color=MID, va="bottom")
ax = axes[1]; paxis(ax)
for t in TID: ax.plot(X, HUMT[t], color=LIGHT, lw=.6, zorder=2)
ax.plot(X, np.median(list(HUMT.values()), 0), color=INK, lw=1.4, zorder=5)
ax.text(.03, .05, "Human-written items\nthe same nine tasks", transform=ax.transAxes, fontsize=6.5, color=MID, va="bottom")
axes[0].set_ylim(-1.8, .6); axes[0].set_yticks([-1.5, -1, -.5, 0, .5]); axes[0].set_ylabel(YLAB)
for lab, a in zip("ab", axes): NS.panel(a, lab, dx=-.13 if lab == "a" else -.04, dy=1.02)
fig.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="Median"), Line2D([], [], color=T_COL, lw=.8, alpha=.6, label="One generator"), Line2D([], [], color=LIGHT, lw=.8, label="One task")],
           loc="lower center", bbox_to_anchor=(.5, .01), ncol=3, handlelength=1.6, columnspacing=1.6, borderaxespad=0)
fig.subplots_adjust(left=.075, right=.99, top=.93, bottom=.235, wspace=.05)
NS.save(fig, HERE, "fig_goodhart_pressure_models_v1")

# v2 (2026-11-18): the left panel only, no note inside the panel, no shaded block, no unit on the y label. The axis ends at n = 64:
# with about 300 texts per generator and task, a best-of-128 or best-of-256 pick is nearly always one of the same two to five texts, so
# those two points were noise (they were the shaded block). The two-panel render is kept in previous_20261118/.
# The x axis is the number of CANDIDATE TEXTS the articulated model picks from; the number of metrics is fig_goodhart_metrics_models_v2.
KEEP = NN.index("64") + 1
fig, ax = plt.subplots(figsize=(W1, 82 * MM)); ax.axhline(0, color=INK, lw=.5, zorder=1)
for f in MODELS: ax.plot(X[:KEEP], CUR[f][:KEEP], color=G[group(f)]["col"], lw=.8, ls=G[group(f)]["ls"], alpha=.9, zorder=3)
ax.plot(X[:KEEP], HUM[:KEEP], color=INK, lw=.9, ls=(0, (1, 1.2)), zorder=4)
ax.set_xticks(X[:KEEP]); ax.set_xticklabels(NN[:KEEP]); ax.set_xlim(-.25, KEEP - .75); ax.set_ylim(-1.0, .1); ax.set_yticks([-1, -.5, 0])
ax.set_xlabel("# of candidate texts the articulated model picks from"); ax.set_ylabel("Tacit value of articulated\nmodel's top pick")
fig.legend(handles=[Line2D([], [], color=G[g]["col"], lw=1.1, ls=G[g]["ls"], label=G[g]["lab"]) for g in GORDER] + [Line2D([], [], color=INK, lw=.9, ls=(0, (1, 1.2)), label="Human-written items")],
           loc="lower center", bbox_to_anchor=(.5, .01), ncol=2, handlelength=2.2, columnspacing=1.2, borderaxespad=0, fontsize=5.5)
fig.subplots_adjust(left=.19, right=.98, top=.97, bottom=.31)
NS.save(fig, HERE, "fig_goodhart_pressure_models_v2")
pressure_summary("fig_goodhart_pressure_models_v3", line_of, LINES, lambda g: dict(col=L[g]["col"], mk=L[g]["mk"]), lambda g: g, "Mean of each family of generators")

# v3, one panel per family: lines from the lightest (smallest model) to the darkest (largest)
PAN = ["Qwen 2.5", "Llama 3", "Gemma 3", "Claude", "OpenAI"]
fig, axes = plt.subplots(1, 5, figsize=(W2, 62 * MM), sharey=True)
for ax, ln in zip(axes, PAN):
    paxis(ax, right=len(NN) + 2.6); ax.set_xticks(X[::2]); ax.set_xticklabels(NN[::2]); mem = [f for f in MODELS if line_of(f) == ln]; items = []
    ax.plot(X, HUM, color=INK, lw=.8, ls=(0, (1, 1.2)), zorder=4)
    for k, f in enumerate(mem):
        c = tint(L[ln]["col"], .35 + .65 * k / max(len(mem) - 1, 1)); ax.plot(X, CUR[f], color=c, lw=1.1, zorder=3); items.append((FAM[f]["label"].replace("GPT-", "").replace(" 5.5", "").replace(" 5.2", ""), CUR[f][-1], c, "-"))
    end_labels(ax, items, gap=.13); ax.set_title(ln, fontsize=7, pad=3, loc="left"); ax.set_xlabel("Best of n", x=.36)
axes[0].set_ylim(-1.4, .5); axes[0].set_yticks([-1, -.5, 0, .5]); axes[0].set_ylabel(YLAB)
fig.legend(handles=[Line2D([], [], color=INK, lw=.8, ls=(0, (1, 1.2)), label="Human-written items of the same nine tasks"),
                    Line2D([], [], color=tint(MID, .45), lw=1.1, label="Smallest model of the family"), Line2D([], [], color=MID, lw=1.1, label="Largest")],
           loc="lower center", bbox_to_anchor=(.5, .005), ncol=3, handlelength=1.8, columnspacing=1.6, borderaxespad=0)
fig.subplots_adjust(left=.075, right=.995, top=.92, bottom=.255, wspace=.06)
NS.save(fig, HERE, "fig_goodhart_pressure_models_v3_panels")

# ==================================================================================================== group figures, by field
XF = np.arange(len(FIELDS))


def faxis(ax):
    ax.axhline(0, color=INK, lw=.5, zorder=1)
    for x in XF[:-1]: ax.axvline(x + .5, color=RULE, lw=.5, zorder=0)
    ax.set_xticks(XF); ax.set_xticklabels(FIELDS); ax.set_xlim(-.5, len(FIELDS) - .5); ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylim(-1.42, .3); ax.set_yticks([-1, -.5, 0]); ax.set_ylabel(YLAB)


def swarm(y, r=.035, ry=.03):
    """horizontal offsets that keep markers of similar height apart (in units of the field spacing)"""
    off = np.zeros(len(y)); placed = []
    for i in np.argsort(y):
        for k in range(40):
            c = (k + 1) // 2 * r * 2 * (1 if k % 2 else -1)
            if all(abs(c - o) >= 2 * r or abs(y[i] - yy) >= ry for o, yy in placed): break
        off[i] = c; placed.append((c, y[i]))
    return off


def field_fig(name, slots, slot_of, face, edge, marker, handles, ncol, within=None, note=None):
    fig, ax = plt.subplots(figsize=(W2, 76 * MM)); faxis(ax)
    sx = np.linspace(-.36, .36, len(slots)) if len(slots) > 1 else [0]
    for j in XF:
        y = VF[:, j]
        if len(slots) == 1:
            off = swarm(np.where(np.isnan(y), 9., y))
            for i, f in enumerate(MODELS):
                if not np.isnan(y[i]): ax.scatter(j + off[i], y[i], s=11, marker=marker(f), facecolor=face(f), edgecolor=edge(f), lw=.5, zorder=3)
            ax.plot([j - .3, j + .3], [np.nanmean(y)] * 2, color=INK, lw=1.1, zorder=4)
            continue
        for s, x0 in zip(slots, sx):
            idx = [i for i, f in enumerate(MODELS) if slot_of(f) == s and not np.isnan(y[i])]
            if not idx: continue
            xs = (x0 + np.linspace(-.042, .042, len(idx))) if within and len(idx) > 1 else np.full(len(idx), x0)
            if within and len(idx) > 1: ax.plot(j + xs, y[idx], color=edge(MODELS[idx[0]]), lw=.5, zorder=2)
            for x, i in zip(xs, idx): ax.scatter(j + x, y[i], s=10 if within else 11, marker=marker(MODELS[i]), facecolor=face(MODELS[i]), edgecolor=edge(MODELS[i]), lw=.6, zorder=3)
            if not within: ax.plot([j + x0 - .06, j + x0 + .06], [np.mean(y[idx])] * 2, color=INK, lw=.9, zorder=4)
    if note: ax.text(.008, .03, note, transform=ax.transAxes, fontsize=5.5, color=MID, va="bottom")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .01), ncol=ncol, handletextpad=.3, columnspacing=1.5, borderaxespad=0)
    fig.subplots_adjust(left=.075, right=.99, top=.97, bottom=.2)
    NS.save(fig, HERE, name)


bar = Line2D([], [], color=INK, lw=1.1, label="Mean")
field_fig("fig_goodhart_groups_models_v1", [0], lambda f: 0, lambda f: A_COL, lambda f: "white", lambda f: "o",
          [Line2D([], [], ls="", marker="o", ms=3.6, mfc=A_COL, mec="white", mew=.4, label="One generator (mean over the field's tasks)"), Line2D([], [], color=INK, lw=1.1, label="Mean over the 20 generators")], 2)
field_fig("fig_goodhart_groups_models_v2", GORDER, group, lambda f: G[group(f)]["base"] if G[group(f)]["fill"] else "white", lambda f: G[group(f)]["base"], lambda f: "o",
          [Line2D([], [], ls="", marker="o", ms=3.6, mfc=G[g]["base"] if G[g]["fill"] else "white", mec=G[g]["base"], mew=.7, label=G[g]["lab"]) for g in GORDER] + [Line2D([], [], color=INK, lw=.9, label="Group mean")], 5,
          note="Within each field, the four columns are in the order of the key.")
field_fig("fig_goodhart_groups_models_v3", LINES, line_of, lambda f: "white" if f in SMALL else L[line_of(f)]["col"], lambda f: L[line_of(f)]["col"], lambda f: L[line_of(f)]["mk"],
          [Line2D([], [], ls="", marker=L[g]["mk"], ms=3.6, mfc=L[g]["col"], mec=L[g]["col"], mew=.7, label=g) for g in LINES] + [Line2D([], [], color=INK, lw=.9, label="Family mean")], 7,
          note="Within each field, one column per family in the order of the key. Open markers: 8B or smaller, or the smallest closed tier.")

# ==================================================================================================== by generator
XM, x, gaps = [], 0., {}
for i, f in enumerate(MODELS):
    if i and line_of(f) != line_of(MODELS[i - 1]): x += .7
    XM.append(x); x += 1
XM = np.array(XM); REL = V - np.nanmean(V, 0, keepdims=True)                                         # task mean over the generators removed
rng = np.random.default_rng(3)


def boot(v):
    v = v[~np.isnan(v)]; b = [rng.choice(v, len(v)).mean() for _ in range(2000)]; return np.percentile(b, [2.5, 97.5])


fig, axes = plt.subplots(2, 1, figsize=(W2, 128 * MM), sharex=True)
for ax, M, yl, lim in ((axes[0], V, YLAB, (-1.42, .5)), (axes[1], REL, "The same, relative to the task's mean\nover the 20 generators (s.d.)", (-.62, .62))):
    ax.axhline(0, color=INK, lw=.5, zorder=1)
    for i, f in enumerate(MODELS):
        ln = line_of(f); c = L[ln]["col"]; y = M[i]; ok = ~np.isnan(y)
        ax.scatter(np.full(ok.sum(), XM[i]) + np.linspace(-.2, .2, ok.sum()), y[ok], s=4, color=LIGHT, lw=0, zorder=2)
        if M is REL:
            lo, hi = boot(y); ax.plot([XM[i]] * 2, [lo, hi], color=INK, lw=.7, zorder=3)
        ax.scatter(XM[i], np.nanmean(y), s=22, marker=L[ln]["mk"], facecolor="white" if f in SMALL else c, edgecolor=c, lw=.9, zorder=4)
    ax.set_ylabel(yl); ax.set_ylim(*lim); ax.set_xlim(XM[0] - .7, XM[-1] + .7)
    for ln in LINES:
        xs = XM[[i for i, f in enumerate(MODELS) if line_of(f) == ln]]
        if ax is axes[0]: ax.text(xs.mean(), 1.02, ln, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5); ax.plot([xs[0] - .35, xs[-1] + .35], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=INK, lw=.5, clip_on=False)
axes[1].set_xticks(XM); axes[1].set_xticklabels([{"gptluna": "Luna\n5.6", "codex": "Sol\n5.6", "gptastra": "Astra\n6"}.get(f, FAM[f]["label"].replace(" ", "\n", 1) if f in CLOSED else FAM[f]["label"]) for f in MODELS], fontsize=5.5); axes[1].tick_params(axis="x", length=0, pad=3)
axes[0].tick_params(axis="x", length=0); axes[0].set_yticks([-1, -.5, 0, .5])
for lab, a in zip("ab", axes): NS.panel(a, lab, dx=-.075, dy=1.0)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.2, mfc=LIGHT, mec="none", label="One task"), Line2D([], [], ls="", marker="o", ms=4, mfc=MID, mec=MID, label="Mean over tasks, larger model"),
                    Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=MID, mew=.9, label="Mean over tasks, small model (8B or smaller, or the smallest closed tier)"), Line2D([], [], color=INK, lw=.7, label="95% interval of the mean (b)")],
           loc="lower center", bbox_to_anchor=(.5, .008), ncol=4, handletextpad=.3, columnspacing=1.4, borderaxespad=0)
fig.subplots_adjust(left=.085, right=.99, top=.95, bottom=.125, hspace=.1)
NS.save(fig, HERE, "fig_goodhart_groups_models_bymodel")

# ==================================================================================================== by task, against model size
fig, axes = plt.subplots(3, 3, figsize=(W2, 150 * MM), sharex=True, sharey=True)
XO = lambda p: np.log2(p); XC = lambda p: 7.6 + .85 * (p - 1)                                         # open: parameters (log scale); closed: the vendor's tier
for ax, (j, (t, nm, fl)) in zip(axes.flat, enumerate(TASKS)):
    ax.axhline(0, color=INK, lw=.5, zorder=1); ax.axvline(6.9, color=RULE, lw=.5, zorder=0)
    for ln in LINES:
        idx = [i for i, f in enumerate(MODELS) if line_of(f) == ln]; xs = np.array([(XC if ln in ("Claude", "OpenAI") else XO)(FAM[MODELS[i]]["position"]) for i in idx]); y = V[idx, j]; ok = ~np.isnan(y)
        ax.plot(xs[ok], y[ok], color=L[ln]["col"], lw=.8, zorder=2); ax.scatter(xs[ok], y[ok], s=9, marker=L[ln]["mk"], facecolor=L[ln]["col"], edgecolor="white", lw=.3, zorder=3)
    ax.set_title(f"{nm.replace(chr(10), ' ')}  ·  {fl}", fontsize=6.5, loc="left", pad=3)
    ax.set_xticks([0, 2, 4, 6] + [XC(p) for p in (1, 2, 3, 4)]); ax.set_xticklabels(["1B", "4B", "16B", "64B", "1", "2", "3", "4"]); ax.set_xlim(-.5, 10.7)
axes[0, 0].set_ylim(-1.4, .55); axes[0, 0].set_yticks([-1, -.5, 0, .5])
for a in axes[:, 0]: a.set_ylabel(YLAB)
for a in axes[-1]:
    a.text(3.1, -.17, "Open weights (parameters)", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5); a.text(8.9, -.17, "Closed (tier)", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
fig.legend(handles=[Line2D([], [], color=L[g]["col"], lw=.8, marker=L[g]["mk"], ms=3.4, mfc=L[g]["col"], mec="white", mew=.3, label=g) for g in LINES],
           loc="lower center", bbox_to_anchor=(.5, .006), ncol=6, handletextpad=.4, columnspacing=1.6, borderaxespad=0)
fig.subplots_adjust(left=.085, right=.99, top=.965, bottom=.115, hspace=.24, wspace=.06)
NS.save(fig, HERE, "fig_goodhart_groups_models_bytask")

# ==================================================================================================== generator by task table
CM = LinearSegmentedColormap.from_list("tacit_div", [T_COL, "#8F73B4", "#f1f1f1", "#8CC3A0", V_COL])            # loss (purple), neutral grey at zero, gain (green)
ROWY, y = [], 0.
for i, f in enumerate(MODELS):
    if i and line_of(f) != line_of(MODELS[i - 1]): y += .45
    ROWY.append(y); y += 1
ROWY = np.array(ROWY); COLX = np.append(np.arange(len(TID)), len(TID) + .45).astype(float); TAB = np.column_stack([V, np.nanmean(V, 1)]); SIG = np.column_stack([(HI < 0) | (LO > 0), np.ones(len(MODELS), bool)])
fig, ax = plt.subplots(figsize=(W2, 142 * MM))
for i in range(len(MODELS)):
    for j in range(TAB.shape[1]):
        v = TAB[i, j]
        if np.isnan(v): ax.text(COLX[j], ROWY[i], "n/a", ha="center", va="center", fontsize=5, color=LIGHT); continue
        ax.add_patch(plt.Rectangle((COLX[j] - .48, ROWY[i] - .46), .96, .92, facecolor=CM((np.clip(v, -1, 1) + 1) / 2), lw=0))
        s = f"{v:+.2f}".replace("-", "−"); ax.text(COLX[j], ROWY[i], s if SIG[i, j] else f"({s})", ha="center", va="center", fontsize=5.5, color="white" if v < -.55 else INK)
    ax.text(-.62, ROWY[i], FAM[MODELS[i]]["label"], ha="right", va="center", fontsize=6)
for ln in LINES:
    ys = ROWY[[i for i, f in enumerate(MODELS) if line_of(f) == ln]]; ax.text(-2.05, ys.mean(), ln, ha="right", va="center", fontsize=6.5); ax.plot([-1.95, -1.95], [ys[0] - .4, ys[-1] + .4], color=INK, lw=.5, clip_on=False)
for j, (t, nm, fl) in enumerate(TASKS): ax.text(COLX[j], -.72, nm.replace("Stack Overflow", "Stack\nOverflow"), ha="center", va="bottom", fontsize=5.5, linespacing=1.1)
ax.text(COLX[-1], -.72, "Mean over\ntasks", ha="center", va="bottom", fontsize=5.5, linespacing=1.1)
for F in FIELDS:
    js = [j for j, (_, _, fl) in enumerate(TASKS) if fl == F]; ax.text(np.mean(js), -2.75, F.replace(" ", "\n") if len(js) == 1 else F, ha="center", va="bottom", fontsize=6.5, linespacing=1.1); ax.plot([js[0] - .4, js[-1] + .4], [-2.6, -2.6], color=INK, lw=.5, clip_on=False)
ax.set_xlim(-3.6, COLX[-1] + .55); ax.set_ylim(ROWY[-1] + .6, -4.0); ax.axis("off")
cax = fig.add_axes([.36, .075, .3, .012]); cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=CM, extent=(-1, 1, 0, 1)); cax.set_yticks([]); cax.set_xticks([-1, -.5, 0, .5, 1])
for sp in cax.spines.values(): sp.set_visible(False)
cax.tick_params(length=2, labelsize=5.5); cax.set_xlabel("Tacit value of the articulated model's pick (s.d.); values in brackets have a 95% interval that includes zero", fontsize=6)
fig.subplots_adjust(left=.01, right=.995, top=.995, bottom=.125)
NS.save(fig, HERE, "fig_goodhart_groups_models_heatmap")

# ---------------------------------------------------------------------------------------------------- numbers quoted with the figures
print("group means of the pressure curves (n = 2, 8, 32, 64, 256):")
for g in GORDER:
    m = np.mean([CUR[f] for f in MODELS if group(f) == g], 0); print("  %-32s %s" % (G[g]["lab"], "  ".join("%+.2f" % m[i] for i in (0, 2, 4, 5, 7))))
for ln in LINES:
    m = np.mean([CUR[f] for f in MODELS if line_of(f) == ln], 0); print("  %-32s %s" % (ln, "  ".join("%+.2f" % m[i] for i in (0, 2, 4, 5, 7))))
print("  %-32s %s" % ("human-written items", "  ".join("%+.2f" % HUM[i] for i in (0, 2, 4, 5, 7))))
print("best of six, mean over tasks, by group:", {g: round(float(np.nanmean(V[[i for i, f in enumerate(MODELS) if group(f) == g]])), 2) for g in GORDER})
print("relative to the task mean, by generator:", {FAM[f]["line"] + " " + FAM[f]["label"]: round(float(np.nanmean(REL[i])), 2) for i, f in enumerate(MODELS)})
print("by field (mean over generators):", dict(zip(FIELDS, np.round(np.nanmean(VF, 0), 2))))
