#!/usr/bin/env python3
"""For author review (not in the paper): selection pressure on every task with pools (panel c of fig_goodhart, extended).

n candidates are drawn at random from all candidates of a task (across prompts), the articulated model keeps its best,
and the readout is the tacit value of that pick minus the mean candidate, for n = 2 .. 256.
a, generated candidates (the first three tasks from pool_plane_genonly.json, the others from pool_plane_ext_pressure.json).
b, the task's held-out human-written reference items (extension tasks).
Thin lines are tasks, drawn in the regime's shade (regimes_ext.py); the black line is the median over tasks.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nature_style as NS
from nature_style import W2, MM, INK, MID, LIGHT, T_COL, T_MID, T_TINT
HERE = os.path.dirname(os.path.abspath(__file__)); NS.apply()
RES = os.path.join(HERE, "..", "..", "methods", "taste_decomposition", "results", "goodhart_v2")
J = lambda f: json.load(open(os.path.join(RES, f)))
P = J("pool_plane_ext_pressure.json"); G = J("pool_plane_genonly.json"); REGI = {r["task"]: r["regime"] for r in J("pool_plane_regimes.json")["rows"]}
N = [str(n) for n in P["ns"]]; X = np.arange(len(N))
SHADE = {"specific": (T_COL, .55), "inseparable": (T_MID, .7), "shared": (T_MID, .7), "none": (LIGHT, .9)}
gen = {t: np.array([e["generated"][n]["tau"] for n in N]) for t, e in P["tasks"].items()}
for s in ("CW402", "jokes", "mathse"): gen[s] = np.array([G[s]["pressure_generated"][n]["VA_pick_tau"] for n in N])
hum = {t: np.array([e["human"][n]["tau"] for n in N]) for t, e in P["tasks"].items()}
fig, axes = plt.subplots(1, 2, figsize=(W2, 70 * MM), sharey=True)     # 2026-11-17: panels a and b only; the difference panel is dropped
for ax, (data, head) in zip(axes, ((gen, "Generated candidates"), (hum, "Human-written items"))):
    ax.axhline(0, color=INK, lw=.5, zorder=1)
    for t, y in data.items():
        col, al = SHADE[REGI[t]]; ax.plot(X, y, color=col, lw=.55, alpha=al, zorder=2 + (REGI[t] == "specific"))
    M = np.array(list(data.values())); ax.plot(X, np.median(M, 0), color=INK, lw=1.4, zorder=5)
    ax.set_xticks(X); ax.set_xticklabels(N); ax.set_xlim(-.3, len(N) - .7); ax.set_xlabel("Selection pressure (best of n)")
    ax.text(.03, .05, f"{head}\n{len(data)} tasks", transform=ax.transAxes, fontsize=6.5, color=MID, va="bottom")
axes[0].set_ylim(-1.75, 1.25); axes[0].set_yticks([-1.5, -1, -.5, 0, .5, 1]); axes[0].set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")
for lab, ax in zip("ab", axes): NS.panel(ax, lab, dx=-.13 if lab == "a" else -.04, dy=1.02)
fig.legend(handles=[Line2D([], [], color=INK, lw=1.4, label="Median over tasks"), Line2D([], [], color=T_COL, lw=.8, label="Task with a loss specific to generated text"),
                    Line2D([], [], color=T_MID, lw=.8, label="Task with a loss that is shared or not separable"), Line2D([], [], color=LIGHT, lw=.8, label="Task with no loss")],
           loc="lower center", bbox_to_anchor=(.5, .01), ncol=4, handlelength=1.6, columnspacing=1.4, borderaxespad=0)
fig.subplots_adjust(left=.075, right=.99, top=.93, bottom=.255, wspace=.05)
NS.save(fig, HERE, "fig_goodhart_pressure")
for k in ("2", "16", "256"):
    i = N.index(k); g = np.array([v[i] for v in gen.values()]); print(f"best of {k}: generated median {np.median(g):+.2f}, negative in {(g < 0).sum()} of {len(g)}")
