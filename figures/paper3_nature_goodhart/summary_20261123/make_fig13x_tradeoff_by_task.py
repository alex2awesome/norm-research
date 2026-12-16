"""fig13x (for author review, 2026-11-28; not a paper figure): across tasks, is a generator change's gain split between articulated score and tacit value?
Data: _tradeoff_articulated_vs_tacit_by_task.json (written by _tradeoff_articulated_vs_tacit_by_task.py: per task and axis, per-prompt changes of the
articulated score a, the full model's score zd and the tacit value tau; dzd = b da + s dtau exactly, b and s from the task's human items).
  top row     da against dtau, one dot per task, field means labelled; header: raw and cross-fitted r (prompt halves), 95% bootstrap over tasks
  bottom row  dzd against b da (the full model's gain the articulated change alone predicts); ink line slope 1 (tacit change unrelated to the articulated
              change), grey line slope 0 through the mean (a fixed budget: whatever the articulated model gains is paid in tacit value); header: the
              cross-fitted slope, corrected for the split-half reliability of b da
    python3 make_fig13x_tradeoff_by_task.py   -> fig13x_tradeoff_by_task.{pdf, png, preview.png, json}
"""
from _style import *
D = json.load(open(os.path.join(HERE, "_tradeoff_articulated_vs_tacit_by_task.json")))
AX = (("size", "Model size, over 4.5 doublings"), ("reasoning", "Reasoning, 8,192 tokens vs off"), ("teams", "Team of 8 vs one draft"))
MINUS = "\N{MINUS SIGN}"; f2 = lambda v: ("%+.2f" % v).replace("-", MINUS); iv = lambda e: "%s [%s, %s]" % tuple(f2(x) for x in e)
fig, ax = plt.subplots(2, 3, figsize=(W2, 112 * MM)); fig.subplots_adjust(left=.075, right=.985, top=.9, bottom=.1, wspace=.32, hspace=.62)
for c, (k, title) in enumerate(AX):
    e = D[k]; bt = e["by_task"]; ts = sorted(bt)
    da = np.array([bt[t]["da"] for t in ts]); dt = np.array([bt[t]["dtau"] for t in ts]); dz = np.array([bt[t]["dzd"] for t in ts]); b = np.array([bt[t]["b"] for t in ts])
    fl = {}
    for t in ts: fl.setdefault(bt[t]["field"], []).append(t)
    for r, (x, y, xl, yl) in enumerate(((da, dt, "Change in articulated score (s.d.)", "Change in tacit value (s.d.)"),
                                        (b * da, dz, "Full model's gain predicted by the\narticulated change, b \N{MULTIPLICATION SIGN} change (s.d.)", "Change in the full model's score (s.d.)"))):
        a = ax[r][c]; ref(a); ref(a, vertical=True)
        a.scatter(x, y, s=9, color=MID, alpha=.55, lw=0, zorder=3)
        for f, tt in fl.items():
            ix = [ts.index(t) for t in tt]; mx, my = x[ix].mean(), y[ix].mean()
            a.scatter([mx], [my], s=16, facecolor="white", edgecolor=INK, lw=.8, zorder=5)
            a.annotate("%s (%d)" % (f, len(tt)), (mx, my), xytext=(3, 2), textcoords="offset points", fontsize=5, color=INK, zorder=6)
        lo, hi = min(x.min(), y.min()) - .08, max(x.max(), y.max()) + .08
        if r == 1:
            g = np.linspace(lo, hi, 2); a.plot(g, g, color=INK, lw=.6, zorder=2); a.axhline(dz.mean(), color=LIGHT, lw=.8, zorder=2)
            a.text(hi, hi, "slope 1", fontsize=5, ha="right", va="bottom", color=MID); a.text(hi, dz.mean(), "fixed gain", fontsize=5, ha="right", va="bottom", color=MID)
        a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal", adjustable="box")
        a.set_xlabel(xl, fontsize=6); a.set_ylabel(yl, fontsize=6); a.tick_params(labelsize=5.5, length=2)
    ax[0][c].set_title("%s, %d tasks\nr cross-fitted %s (raw %s)" % (title, e["n_tasks"], iv(e["r_a_tau_crossfit"]), f2(e["r_a_tau_raw"][0])), fontsize=6, loc="left")
    ax[1][c].set_title("slope %s" % iv(e["slope_dzd_on_bda_corrected"]), fontsize=6, loc="left")
for c, l in enumerate("abc"): ax[0][c].text(-.28, 1.25, l, transform=ax[0][c].transAxes, fontsize=8, fontweight="bold")
cap = ("Across tasks, the split of a generator change between articulated score and tacit value. One grey dot per task; hollow circles the mean over the tasks of a field. "
       "Top: change in articulated score against change in tacit value; r is the correlation over tasks with the articulated change from one half of each task's prompts "
       "and the tacit change from the other half (sampling noise in the articulated change enters the tacit change with the opposite sign within the same prompts), 95% "
       "bootstrap over tasks. Bottom: change in the full model's score against b times the change in articulated score, where b is the task's slope of the full model's score "
       "on the articulated score among human items; the change in the full model's score equals that term plus s times the change in tacit value. A slope of 1 means the tacit "
       "change is unrelated to the articulated change; a slope of 0 means the full model's gain is the same whatever the articulated gain. The slope is cross-fitted (prompt halves) "
       "and divided by the split-half reliability of the predicted gain. Teams: Qwen 2.5 14B.")
# takeaway = the result, not a reading of it (review 2026-11-28): a slope below 1 also fits "the full model credits a generated text's articulated gain
# at less than the human-item rate b", so "trade" is one reading only. Size holds under a bootstrap over prompt sets (r -0.60, -0.80 to -0.14) and within
# fields (-0.57); reasoning holds under the prompt-set bootstrap (-0.71 to -0.16) and is weaker within fields (-0.28).
take = ("Across tasks, the change in tacit value correlates with the change in articulated score at r = %s under model size, %s under reasoning "
        "and %s under team size (cross-fitted over prompt halves)." % tuple(f2(D[k]["r_a_tau_crossfit"][0]) for k in ("size", "reasoning", "teams")))
save(fig, "fig13x_tradeoff_by_task", take, cap,
     [os.path.join(HERE, "_tradeoff_articulated_vs_tacit_by_task.json")])
