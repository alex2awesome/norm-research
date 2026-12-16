"""fig12c: the three ways of scaling a generator (model size d, reasoning budget e, agents in a team f), with EVERY task that has data drawn faintly,
one line per field, the mean over the long-form tasks and the mean over all tasks. Top row: articulated score (blue). Bottom row: tacit value (purple).
The panel letters are d-f because this block is panels d-f of fig13_consequences (make_fig13_consequences.py imports draw_block from here).

LAYERS (bottom to top, every one in the hue of its row: hue = whose judgement)
  faint thin line     one task. d: one task and one model family (each model minus the family's smallest model on that task; raw values, real sizes).
                      e: one task, the mean of Qwen 3 4B, 8B and 14B on the same prompt. f: one task, the mean over the protocols run at that team size.
  medium line         one field (Figure 1's seven fields), the mean over that field's tasks, labelled in ink at its end with its number of tasks.
                      A field with one or two tasks is drawn thinner and lighter: it is one or two tasks, not a field estimate.
  thick line, squares mean over the long-form tasks (answer limit >= 1,200 tokens: the readout's rule, scaling_agents_reasoning_all_20261124.json
                      long_form_tasks), 95% bootstrap over those tasks.
  thick line, diamonds mean over all tasks of the panel, 95% bootstrap over tasks.
  d: the field, long-form and all-task lines are per-doubling slopes (the fig12 method): per task, the mean of the three families' OLS slopes of the
     level on log2(parameters), times the families' mean span (4.5 doublings), drawn as a straight line from zero at the geometric mean of the three
     smallest models. The all-task mean and its interval are F12.size_panel() (same seed and draws as fig12b). Why slopes: the families share no common
     size, so a per-task mean over families at matched sizes does not exist without dropping or interpolating families.
  e, f: every mean is the plain mean of the per-task values at that cap or team size, over the tasks that have it.

DATA (read only; no result file is written)
  d  RES/pool_plane_sizes.json tasks[task][generator]["level_a" | "level_tau"]; families of make_fig12_scaling_triptych.py (Qwen 2.5, Llama 3, Gemma 3).
  e  RES/scaling_agents_reasoning_all_20261124.json reasoning.by_task[task].by_cap["rb<B>"] (mean of the three models on the same prompt, minus thinking
     off); every task listed there is drawn, so tasks added to the readout appear on re-run. Checked against reasoning.all_models["all tasks"] and
     ["long-form, all"] where the task counts agree. Per-field intervals (report only): reasoning.by_field (readout, bootstrap over prompts, largest cap).
  f  _fig12c_team_by_task.json, written by _fig12c_team_by_task.py from the readout's own loading (per task and team size; the readout json stores
     teams.by_task only pooled over sizes). Re-run automatically when stale (readout json newer, or a different task list). The helper checks itself
     against teams.by_task and teams.groups. Per-field intervals (report only): its by_field (readout's boot, over prompts).
  task fields and names: the readout json's task_field and task_names.
    python3 make_fig12c_scaling_every_task.py   -> fig12c_scaling_every_task.{pdf, png, preview.png, json}
"""
from _style import *
import subprocess
from matplotlib.transforms import blended_transform_factory as blend
import make_fig12_scaling_triptych as F12            # module import only loads data; its draw() is not run

SC = F12.SC; RE, TE = F12.RE, F12.TE
SRC_SC = os.path.join(RES, "scaling_agents_reasoning_all_20261124.json"); SRC_SZ = F12.SZ_ALL_FILE   # 2026-11-26: all 30 tasks (was pool_plane_sizes.json, the nine first tasks)
TEAM_JSON = os.path.join(HERE, "_fig12c_team_by_task.json"); TEAM_PY = os.path.join(HERE, "_fig12c_team_by_task.py")
LONG = set(SC["long_form_tasks"]); TFIELD = SC["task_field"]; TNAME = SC["task_names"]
FORDER = [FIELD_NAME[k] for k in FIELD_ORDER]
CAPS = F12.CAPS; NSET = F12.NSET; LINES = F12.LINES
QS = (("a", "level_a", A, A_LIGHT, "Articulated score"), ("tau", "level_tau", T, T_LIGHT, "Tacit value"))
MINUS = "\N{MINUS SIGN}"
rng = np.random.default_rng(20261125 + 3)
NB = 10000
f2 = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(v)
r3 = lambda v: [round(float(x), 3) for x in v]


def mix(c1, c2, w):
    """w of c1 and 1 - w of c2 (hex colours): the field lines sit between the faint task lines and the dark mean"""
    a, b = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (c1, c2)]
    return "#%02x%02x%02x" % tuple(np.round(w * a + (1 - w) * b).astype(int))


FIELD_COL = {"a": mix(A, A_LIGHT, .55), "tau": mix(T, T_LIGHT, .55)}


def team_cache():
    stale = (not os.path.exists(TEAM_JSON)) or os.path.getmtime(SRC_SC) > os.path.getmtime(TEAM_JSON)
    if not stale: stale = sorted(json.load(open(TEAM_JSON))["tasks"]) != sorted(TE["tasks"])
    if stale: print("team cache stale: running", TEAM_PY, flush=True); subprocess.run([sys.executable, TEAM_PY], check=True, cwd=HERE)
    return json.load(open(TEAM_JSON))


def tboot(M):
    """M: tasks x positions (NaN where a task lacks that position) -> est, lo, hi per position; 95% bootstrap over tasks (rows)"""
    M = np.asarray(M, float); n = len(M); idx = rng.integers(0, n, (NB, n))
    with np.errstate(all="ignore"):
        bs = np.nanmean(M[idx], axis=1)
    return np.nanmean(M, 0), np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)


def order_tasks(ts):
    return sorted(ts, key=lambda t: (FORDER.index(TFIELD[t]), t))


# ============================================================ data per panel
def size_data():
    SA = F12.size_panel(F12.SZ_ALL)                    # own seed inside size_panel: same all-task mean and interval as fig12b
    SZ, FAM, TID = F12.SZ_ALL, F12.FAM, F12.TID_ALL
    fams = {ln: sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"]) for ln in LINES}
    tasks = order_tasks([t for t in TID if keep(t)]); assert len(tasks) == len(TID)
    raw, slope = {q: [] for q, *_ in QS}, {q: {} for q, *_ in QS}
    for q, k, *_ in QS:
        for t in tasks:
            s = []
            for ln, fs in fams.items():
                have = [f for f in fs if f in SZ["tasks"][t]]; x = [FAM[f]["position"] for f in have]; y = [SZ["tasks"][t][f][k] for f in have]
                raw[q].append((t, ln, x, [v - y[0] for v in y])); s.append(np.polyfit(np.log2(x), y, 1)[0])
            slope[q][t] = float(np.mean(s))
        assert abs(np.mean(list(slope[q].values())) - SA["mean"][q]["per_doubling"][0]) < 1e-3
    span = SA["span"]; out = dict(SA=SA, tasks=tasks, raw=raw, x0=SA["x0"], x1=SA["x1"], span=span, task_end={}, field={}, long={}, mean={})
    for q, *_ in QS:
        out["task_end"][q] = {t: slope[q][t] * span for t in tasks}
        out["mean"][q] = dict(end=SA["mean"][q]["over_mean_span"], per_doubling=SA["mean"][q]["per_doubling"])
        lt = [t for t in tasks if t in LONG]; e = tboot(np.array([[slope[q][t]] for t in lt]))
        out["long"][q] = dict(n=len(lt), tasks=lt, per_doubling=r3([e[0][0], e[1][0], e[2][0]]), end=r3([e[0][0] * span, e[1][0] * span, e[2][0] * span]))
        for f in FORDER:
            ft = [t for t in tasks if TFIELD[t] == f]
            if ft: out["field"].setdefault(f, dict(n=len(ft), tasks=ft))[q] = round(float(np.mean([out["task_end"][q][t] for t in ft])), 3)
    return out


def curve_data(by_task_values, xs_keys, json_means=None):
    """by_task_values: {task: {q: [value per position or nan]}} -> task lines, field means, long-form and all-task means with bootstrap over tasks"""
    tasks = order_tasks(by_task_values); out = dict(tasks=tasks, task=by_task_values, field={}, long={}, mean={}, keys=xs_keys)
    for q, *_ in QS:
        M = np.array([by_task_values[t][q] for t in tasks]); e = tboot(M)
        out["mean"][q] = dict(est=r3(e[0]), lo=r3(e[1]), hi=r3(e[2]), n=[int(np.sum(~np.isnan(M[:, j]))) for j in range(M.shape[1])])
        lt = [t for t in tasks if t in LONG]; ML = np.array([by_task_values[t][q] for t in lt]); e = tboot(ML)
        out["long"][q] = dict(est=r3(e[0]), lo=r3(e[1]), hi=r3(e[2]), n=[int(np.sum(~np.isnan(ML[:, j]))) for j in range(ML.shape[1])], tasks=lt)
        for f in FORDER:
            ft = [t for t in tasks if TFIELD[t] == f]
            if not ft: continue
            MF = np.array([by_task_values[t][q] for t in ft])
            with np.errstate(all="ignore"): fm = np.nanmean(MF, 0)
            out["field"].setdefault(f, dict(n=len(ft), tasks=ft, n_at=[int(np.sum(~np.isnan(MF[:, j]))) for j in range(MF.shape[1])]))[q] = r3(fm)
    return out


def reasoning_data():
    BT = {t: e for t, e in RE["by_task"].items() if keep(t)}
    vals = {t: {q: [0.0] + [e["by_cap"][f"rb{B}"][q][0] if f"rb{B}" in e["by_cap"] else np.nan for B in CAPS] for q, *_ in QS} for t, e in BT.items()}
    out = curve_data(vals, ["off"] + [str(B) for B in CAPS])
    # the readout's own means (bootstrap over prompts) where they cover the same tasks: point estimates must agree
    out["checked"] = []
    for gname, sel in (("all tasks", lambda t: True), ("long-form, all", lambda t: t in LONG)):
        for j, B in enumerate(CAPS, 1):
            ref = RE["all_models"].get(gname, {}).get(f"rb{B}")
            if ref is None: continue
            ts = [t for t in vals if sel(t) and not np.isnan(vals[t]["a"][j])]
            if ref["n_tasks"] != len(ts): print("note: readout %s rb%d has %d tasks, by_task has %d (no check)" % (gname, B, ref["n_tasks"], len(ts))); continue
            for q, *_ in QS: assert abs(np.mean([vals[t][q][j] for t in ts]) - ref[q][0]) < 2e-3, (gname, B, q)
            out["checked"].append(f"{gname} rb{B}")
    out["prompt_boot_field_largest_cap"] = {f: v for f, v in RE.get("by_field", {}).items()}
    return out


def team_data():
    C = team_cache()
    assert sorted(C["tasks"]) == sorted(TE["tasks"])
    vals = {t: {q: [e[str(n)][q] if str(n) in e else np.nan for n in NSET] for q, *_ in QS} for t, e in C["by_task"].items() if keep(t)}
    out = curve_data(vals, [str(n) for n in NSET])
    G = TE["groups"]["all tasks"]["by_n_minus_single_draft"]
    for j, n in enumerate(NSET):
        for q, *_ in QS: assert abs(out["mean"][q]["est"][j] - G[str(n)][q][0]) < 2e-3 and out["mean"][q]["n"][j] == G[str(n)]["n_tasks"], (n, q)
    out["prompt_boot_field"] = C["by_field"]
    return out


# ============================================================ drawing
def ylim_for(values, pad=.06, step=.2):
    v = np.asarray([x for x in values if np.isfinite(x)]); lo, hi = v.min() - pad, v.max() + pad
    return lo, hi, np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)


def place_labels(ax, items, fig_h_mm, x_text=1.035, gap_mm=2.05, fs=5, lead_dx=0.0):
    """items: (y at the line end, x of the line end, text, weight). Labels in ink to the right of the axes, stacked without overlap, each joined to
    its line end by a 0.3 pt grey leader (starting lead_dx to the right of the line end, past the mean markers)."""
    y0, y1 = ax.get_ylim(); h_mm = ax.get_position().height * fig_h_mm; g = gap_mm * (y1 - y0) / h_mm
    it = sorted(items, key=lambda r: r[0]); n = len(it)
    cl = [[i] for i in range(n)]

    def pos(c):
        m = np.mean([it[i][0] for i in c]); return [m + (k - (len(c) - 1) / 2) * g for k in range(len(c))]
    while True:                                          # merge overlapping neighbours and centre each cluster on its members
        P = [pos(c) for c in cl]; merged = False
        for k in range(len(cl) - 1):
            if P[k + 1][0] - P[k][-1] < g - 1e-12: cl[k] = cl[k] + cl.pop(k + 1); merged = True; break
        if not merged: break
    ys = [p for c in cl for p in pos(c)]
    lo, hi = y0 + g * .5, y1 - g * .5                   # keep the stack inside the axes height
    if ys[0] < lo: ys = [y + lo - ys[0] for y in ys]
    if ys[-1] > hi: ys = [y - (ys[-1] - hi) for y in ys]
    for k in range(1, n): ys[k] = max(ys[k], ys[k - 1] + g)
    tr = blend(ax.transAxes, ax.transData)
    for (y, x, txt, _), yl in zip(it, ys):
        ax.annotate(txt, xy=(x + lead_dx, y), xycoords="data", xytext=(x_text, yl), textcoords=tr, fontsize=fs, va="center", ha="left", color=INK,
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=LIGHT, lw=.3, shrinkA=1.0, shrinkB=0, relpos=(0, .5)))


def field_line_kw(q, n):
    """a field with three or more tasks: 0.8 pt; one or two tasks: 0.5 pt and lighter (one or two tasks are not a field estimate)"""
    return dict(color=FIELD_COL[q], lw=.8, alpha=1, zorder=4) if n >= 3 else dict(color=FIELD_COL[q], lw=.5, alpha=.75, zorder=4)


def draw_means(ax, xs, D, q, dark, dx=.07):
    """thick lines: all tasks (diamonds) and long-form tasks (squares), each with its 95% interval over tasks"""
    for key, mk, off in (("long", "s", +dx), ("mean", "D", -dx)):
        e = D[key][q]; x = np.asarray(xs, float) + off
        ok = ~np.isnan(np.asarray(e["est"], float))
        ax.plot(np.asarray(xs, float)[ok], np.asarray(e["est"])[ok], color=dark, lw=1.25 if key == "mean" else 1.0, zorder=6 if key == "mean" else 5, solid_joinstyle="round")
        for j in np.where(ok)[0]:
            if xs[j] == 0 and e["est"][j] == 0 and e["lo"][j] == 0: continue          # reasoning: "off" is zero by construction
            ax.plot([x[j], x[j]], [e["lo"][j], e["hi"][j]], color=dark, lw=.7, zorder=6, solid_capstyle="butt")
            ax.scatter([x[j]], [e["est"][j]], s=11 if key == "mean" else 8, marker=mk, facecolor=dark, edgecolor="white" if key == "long" else dark, linewidth=.35 if key == "long" else .6, zorder=7)


def draw_block(fig, fig_w_mm, fig_h_mm, top_mm, left_mm=14.0, right_mm=181.0, row_h_mm=27.0, row_gap_mm=3.2, label_w_mm=17.0, tick_w_mm=5.0,
               letters="def", data=None, header_fs=6, letter_dx0=9.5):
    """the six axes of the block (rows: articulated, tacit; columns: size, reasoning, teams), in mm from the figure's top-left corner.
    Returns the axes, the data and the legend handles."""
    D = data or dict(d=size_data(), e=reasoning_data(), f=team_data())
    gap_f = 2.0
    w = (right_mm - left_mm - 3 * label_w_mm - tick_w_mm - gap_f) / 3
    x0s = [left_mm, left_mm + w + label_w_mm + tick_w_mm, left_mm + 2 * w + 2 * label_w_mm + tick_w_mm + gap_f]
    tops = [top_mm, top_mm + row_h_mm + row_gap_mm]
    rect = lambda x, t: [x / fig_w_mm, 1 - (t + row_h_mm) / fig_h_mm, w / fig_w_mm, row_h_mm / fig_h_mm]
    ax = [[fig.add_axes(rect(x0s[c], tops[r])) for c in range(3)] for r in range(2)]
    lx = np.log10; S, Rr, Tm = D["d"], D["e"], D["f"]
    # ---- y limits: d per row; e and f shared per row (and both rows of e and f the same, so magnitudes compare)
    ef_vals = [v for P in (Rr, Tm) for q, *_ in QS for t in P["tasks"] for v in P["task"][t][q]]
    ef_lo, ef_hi, ef_ticks = ylim_for(ef_vals)
    for r, (q, _, dark, light, rowname) in enumerate(QS):
        # ---- d, model size
        a = ax[r][0]; ref(a)
        for (t, ln, x, y) in S["raw"][q]: a.plot(lx(x), y, color=light, lw=.4, alpha=.55, zorder=2)
        X = lx([S["x0"], S["x1"]]); items = []
        for f, e in S["field"].items():
            a.plot(X, [0, e[q]], **field_line_kw(q, e["n"])); items.append((e[q], X[1], "%s (%d)" % (f, e["n"]), e["n"]))
        for key, mk, off in (("long", "s", .035), ("mean", "D", -.035)):
            e = S[key][q]["end"]; a.plot(X, [0, e[0]], color=dark, lw=1.25 if key == "mean" else 1.0, zorder=6 if key == "mean" else 5)
            a.plot([X[1] + off] * 2, [e[1], e[2]], color=dark, lw=.7, zorder=6)
            a.scatter([X[1] + off], [e[0]], s=11 if key == "mean" else 8, marker=mk, facecolor=dark, edgecolor="white" if key == "long" else dark, linewidth=.35 if key == "long" else .6, zorder=7)
        lo, hi, tk = ylim_for([v for (_, _, _, y) in S["raw"][q] for v in y] + [S["long"][q]["end"][1], S["long"][q]["end"][2], S["mean"][q]["end"][1], S["mean"][q]["end"][2]], step=.5)
        a.set_ylim(lo, hi); a.set_yticks(tk); a.set_xlim(lx(.7), lx(115))
        a.set_xticks(lx([1, 3, 8, 32, 72])); a.set_xticklabels(["1", "3", "8", "32", "72"] if r == 1 else [])
        place_labels(a, items, fig_h_mm, lead_dx=.065)
        # ---- e, reasoning budget and f, agents in a team
        for c, P, xs in ((1, Rr, np.arange(len(CAPS) + 1)), (2, Tm, np.log2(NSET))):
            a = ax[r][c]; ref(a)
            for t in P["tasks"]:
                y = np.asarray(P["task"][t][q], float); ok = ~np.isnan(y); a.plot(xs[ok], y[ok], color=light, lw=.4, alpha=.55, zorder=2)
            items = []
            for f, e in P["field"].items():
                y = np.asarray(e[q], float); ok = ~np.isnan(y); a.plot(xs[ok], y[ok], **field_line_kw(q, e["n"]))
                items.append((y[ok][-1], xs[ok][-1], "%s (%d)" % (f, e["n"]), e["n"]))
            draw_means(a, xs, P, q, dark)
            a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_ticks); a.set_xlim(-.3, 4.3)
            a.set_xticks(xs); a.set_xticklabels((["off", "128", "512", "2,048", "8,192"] if c == 1 else ["1", "2", "4", "8", "16"]) if r == 1 else [])
            if c == 2: a.tick_params(axis="y", labelleft=False)
            if c == 2 and r == 0: a.text(-.25, ef_hi - .03, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="top")
            place_labels(a, items, fig_h_mm, lead_dx=.12)
        ax[r][0].set_ylabel(rowname + "\n(change, s.d.)", fontsize=6.5, linespacing=1.2)
    for c, lab in enumerate(["Parameters (billions)", "Cap on reasoning tokens", "Number of agents in the team"]): ax[1][c].set_xlabel(lab, fontsize=6.5, labelpad=2)
    for row in ax:
        for a in row: a.tick_params(labelsize=5.5, length=2)
    # ---- panel letters and one-line headers (ink and grey only)
    nd, ne, nf = len(S["tasks"]), len(Rr["tasks"]), len(Tm["tasks"])
    n16 = Tm["mean"]["a"]["n"][-1]
    heads = ["Model size: %d tasks, three open-weight families" % nd,
             "Reasoning budget: %d tasks, Qwen 3 4B, 8B, 14B" % ne,
             "Team of Qwen 2.5 14B: %d tasks%s" % (nf, "" if n16 == nf else " (%d at 16)" % n16)]
    for c in range(3):
        p = ax[0][c].get_position(); xl = (x0s[c] - (letter_dx0 if c == 0 else (tick_w_mm + 1.2 if c == 1 else 3.0))) / fig_w_mm; yl = p.y1 + 2.3 / fig_h_mm
        fig.text(xl, yl, letters[c], fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text(xl + 3.6 / fig_w_mm, yl, heads[c], fontsize=header_fs, ha="left", va="baseline", color=INK)
    handles = [Line2D([], [], color=MID, lw=1.25, marker="D", markersize=3.2, markerfacecolor=MID, markeredgecolor=MID, label="mean over all tasks"),
               Line2D([], [], color=MID, lw=1.0, marker="s", markersize=3.0, markerfacecolor=MID, markeredgecolor="white", markeredgewidth=.35, label="mean over long-form tasks"),
               Line2D([], [], color=mix(MID, LIGHT, .5), lw=.8, label="one field (number of tasks)"),
               Line2D([], [], color=mix(MID, LIGHT, .5), lw=.5, alpha=.75, label="field with one or two tasks"),
               Line2D([], [], color=LIGHT, lw=.4, label="one task (d: one task and model family)")]
    return ax, D, handles


# ============================================================ numbers and caption
def numbers(D):
    S, Rr, Tm = D["d"], D["e"], D["f"]; j = {}
    j["units"] = "s.d. of each task's human reference items; [estimate, 2.5%, 97.5%]"
    j["d_model_size"] = dict(tasks=S["tasks"], n_tasks=len(S["tasks"]), span_doublings=round(S["span"], 2), from_B=round(S["x0"], 2), to_B=round(S["x1"], 1),
                             all_tasks=dict(a=S["mean"]["a"], tau=S["mean"]["tau"], interval="95%% bootstrap over the %d tasks (F12.size_panel, 5,000 draws)" % len(S["tasks"])),
                             long_form=dict(tasks=S["long"]["a"]["n"], a=S["long"]["a"], tau=S["long"]["tau"], interval="95% bootstrap over the long-form tasks (10,000 draws)"),
                             by_field={f: dict(n_tasks=e["n"], tasks=e["tasks"], a=e["a"], tau=e["tau"]) for f, e in S["field"].items()},
                             by_task={t: dict(field=TFIELD[t], long_form=t in LONG, a=round(S["task_end"]["a"][t], 3), tau=round(S["task_end"]["tau"][t], 3)) for t in S["tasks"]},
                             note="change over the families' mean span = (mean of the three families' per-doubling OLS slopes) x span")
    for key, P, lab in (("e_reasoning", Rr, "cap"), ("f_teams", Tm, "team size")):
        j[key] = dict(positions=P["keys"], n_tasks=len(P["tasks"]), tasks=P["tasks"],
                      all_tasks={q: dict(est=P["mean"][q]["est"], lo=P["mean"][q]["lo"], hi=P["mean"][q]["hi"], n_tasks=P["mean"][q]["n"]) for q, *_ in QS},
                      long_form={q: dict(est=P["long"][q]["est"], lo=P["long"][q]["lo"], hi=P["long"][q]["hi"], n_tasks=P["long"][q]["n"]) for q, *_ in QS} | dict(tasks=P["long"]["a"]["tasks"]),
                      by_field={f: dict(n_tasks=e["n"], n_tasks_at=e["n_at"], a=e["a"], tau=e["tau"]) for f, e in P["field"].items()},
                      by_task={t: dict(field=TFIELD[t], long_form=t in LONG, a=r3(P["task"][t]["a"]), tau=r3(P["task"][t]["tau"])) for t in P["tasks"]},
                      interval="all tasks and long-form: 95% bootstrap over tasks (10,000 draws); by_field: point estimates (mean over the field's tasks)")
    j["e_reasoning"]["by_field_largest_cap_prompt_bootstrap"] = Rr["prompt_boot_field_largest_cap"]
    j["e_reasoning"]["checked_against_readout"] = Rr["checked"]
    j["f_teams"]["by_field_prompt_bootstrap"] = Tm["prompt_boot_field"]
    return j


def against(D):
    """tasks whose line ends on the other side of zero from the all-task mean, by at least 0.1 s.d."""
    out = {}
    S, Rr, Tm = D["d"], D["e"], D["f"]
    for q, *_ in QS:
        m = S["mean"][q]["end"][0]; out[f"d {q}"] = {t: round(v, 2) for t, v in S["task_end"][q].items() if np.sign(v) != np.sign(m) and abs(v) >= .1}
        for key, P in (("e", Rr), ("f", Tm)):
            m = P["mean"][q]["est"][-1]
            out[f"{key} {q}"] = {t: round(float(P["task"][t][q][-1]), 2) for t in P["tasks"] if np.isfinite(P["task"][t][q][-1]) and np.sign(P["task"][t][q][-1]) != np.sign(m) and abs(P["task"][t][q][-1]) >= .1}
    return out


TAKEAWAY = ("Every task drawn: model size and reasoning raise the articulated score; tacit value falls with size and, under reasoning, in Math and Code; "
            "team size moves neither score by more than 0.2 s.d. in any field.")


def takeaway_holds(D):
    """the takeaway is static text: these checks say whether the data still support it (printed; re-word the takeaway if one fails)"""
    S, Rr, Tm = D["d"], D["e"], D["f"]; fv = lambda P, f, q: P["field"][f][q][-1] if f in P["field"] else np.nan
    return {"size raises articulated (interval above zero)": S["mean"]["a"]["end"][1] > 0, "size lowers tacit (interval below zero)": S["mean"]["tau"]["end"][2] < 0,
            "reasoning raises articulated (all tasks, largest cap)": Rr["mean"]["a"]["est"][-1] > 0,
            "reasoning lowers tacit in Math and Code": fv(Rr, "Math", "tau") < 0 and fv(Rr, "Code", "tau") < 0,
            "no other field below -0.1 under reasoning": all(e["tau"][-1] >= -.1 for f, e in Rr["field"].items() if f not in ("Math", "Code")),
            "teams: every field within 0.2 at every size": all(abs(v) < .2 for e in Tm["field"].values() for q, *_ in QS for v in e[q] if np.isfinite(v))}


TAU_DEF = ("Tacit value is the full model's score of a text relative to a human-written text with the same articulated score: "
           "lower is worse on what the criteria miss, and a high value alone does not make a text better overall.")   # 2026-11-25: make the direction stick


def caption_parts(D, tex=False, b=lambda l: l):
    """the panel text, from computed numbers only. tex=True: LaTeX (math minus signs, escaped %). b: how a panel letter is set (bold in fig13)."""
    S, Rr, Tm = D["d"], D["e"], D["f"]
    pct = "95\\%" if tex else "95%"
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v)
    iv = lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2]))
    pe = lambda P, k, q: [P[k][q]["est"][-1], P[k][q]["lo"][-1], P[k][q]["hi"][-1]]
    wt = lambda n: {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}.get(n, str(n))
    nl = lambda P: len(P["long"]["a"]["tasks"])
    log2 = "$\\log_2$" if tex else "log2"
    by_field = lambda P: "; ".join("%s (%d) %s" % (f, P["field"][f]["n"], s(P["field"][f]["tau"][-1])) for f in FORDER if f in P["field"])
    cw16 = Tm["field"].get("Creative Writing", {}).get("n_at", [0])[-1]
    lt = Rr["long"]["a"]["tasks"]; up = [t for t in lt if Rr["task"][t]["tau"][-1] > 0]; dn = [t for t in lt if Rr["task"][t]["tau"][-1] <= 0]
    and_ = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    nm = lambda ts: and_(["%s (%s)" % (TNAME[t], s(Rr["task"][t]["tau"][-1])) for t in ts]) if ts else ""
    common = ("Each column scales the generator one way; the top row is the articulated score of its texts and the bottom row their tacit value, as the change from the "
              "smallest model of a family (d), from thinking off (e) or from a single draft (f), in s.d. of each task's human reference items. Faint lines are single tasks; "
              "labelled lines are the mean over the tasks of one field (number of tasks in brackets; thinner, lighter lines are fields with one or two tasks, which are single "
              "tasks rather than field estimates); squares are the mean over the long-form tasks (answer limit of 1,200 tokens or more, the rule fixed before the newer tasks were "
              "generated) and diamonds the mean over all tasks, each with its %s bootstrap interval over tasks. " % pct)
    # 2026-11-26: the size ladder on 30 tasks: the Llama 3 1B gap and the field sizes are read from the data
    n_l1 = sum(1 for t in S["tasks"] if "llama1b" not in F12.SZ_ALL["tasks"][t])
    l1_note = ("Llama 3 1B has no best-paper texts; that line starts at 3B" if n_l1 == 1 else "Llama 3 1B has no texts on %s tasks; their lines start at 3B" % wt(n_l1)) if n_l1 else "every family has all its sizes on every task"
    fn = [e["n"] for e in S["field"].values()]
    field_note = "every field here has one or two tasks" if max(fn) <= 2 else "fields have %s to %s tasks" % (wt(min(fn)), wt(max(fn)))
    d = (b("d") + ", Qwen 2.5 3B to 72B, Llama 3 1B to 70B and Gemma 3 4B to 27B on the %s tasks the size ladder ran; faint lines are one task and one family, each model minus the "
         "family's smallest (%s). Field, long-form and all-task lines are per-doubling slopes (per task the mean of "
         "the three families' slopes on %s parameters) drawn over the families' mean span of %.1f doublings (%.1fB to %.0fB); %s. "
         "Over that span the articulated score changes by %s and the tacit value by %s over all tasks, and by %s and %s over the %s long-form tasks. "
         % (wt(len(S["tasks"])), l1_note, log2, S["span"], S["x0"], S["x1"], field_note, iv(S["mean"]["a"]["end"]), iv(S["mean"]["tau"]["end"]), iv(S["long"]["a"]["end"]), iv(S["long"]["tau"]["end"]), wt(nl(S))))
    e = (b("e") + ", Qwen 3 4B, 8B and 14B with reasoning capped at 128 to 8,192 tokens, minus thinking off on the same prompt (mean of the three models), on %d tasks. "
         "At 8,192 tokens the articulated score changes by %s and the tacit value by %s over all tasks, and by %s and %s over the %s long-form tasks, "
         "where tacit value falls on %s and rises on %s. Tacit value at 8,192 tokens by field (number of tasks): %s. "
         % (len(Rr["tasks"]), iv(pe(Rr, "mean", "a")), iv(pe(Rr, "mean", "tau")), iv(pe(Rr, "long", "a")), iv(pe(Rr, "long", "tau")), wt(nl(Rr)),
            nm(dn) or "none", nm(up) or "none", by_field(Rr)))
    f = (b("f") + ", Teams of Qwen 2.5 14B under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), "
         "the team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size, on %d tasks (%d at 16 agents: stories and Kindle "
         "novel openings stop at eight, so Creative Writing has %s of its tasks at 16); one agent is one draft followed by the same rewrite step. At 16 agents the "
         "articulated score changes by %s and the tacit value by %s over all tasks, and by %s and %s over the %d long-form tasks (%d at 16 agents). Tacit value at 16 agents by field: %s."
         % (len(Tm["tasks"]), Tm["mean"]["a"]["n"][-1], wt(cw16), iv(pe(Tm, "mean", "a")), iv(pe(Tm, "mean", "tau")), iv(pe(Tm, "long", "a")), iv(pe(Tm, "long", "tau")),
            nl(Tm), Tm["long"]["a"]["n"][-1], by_field(Tm)))
    return common, d, e, f


if __name__ == "__main__":
    WMM, HMM = 183, 84
    fig = plt.figure(figsize=(WMM * MM, HMM * MM))
    ax, D, handles = draw_block(fig, WMM, HMM, top_mm=8.0, row_h_mm=29.0, row_gap_mm=3.2)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .008), ncol=5, handlelength=2.2, columnspacing=1.3, borderaxespad=0, fontsize=5.5)
    N = numbers(D); AG = against(D)
    common, d, e, f = caption_parts(D)
    cap = TAU_DEF + " " + common + d + e + f
    for bad in ("\N{EM DASH}", "metric", " cell", "criteria model", "dense", "New Yorker"): assert bad not in cap, bad
    TH = takeaway_holds(D)
    for k, v in TH.items(): print(("ok      " if v else "WARNING ") + k)
    save(fig, "fig12c_scaling_every_task", TAKEAWAY, cap,
         [SRC_SZ, SRC_SC, TEAM_JSON])
    jf = os.path.join(HERE, "fig12c_scaling_every_task.json"); jj = json.load(open(jf))
    jj["numbers"] = N; jj["against_the_mean"] = AG; jj["takeaway_checks"] = TH
    jj["number_sources"] = {
        "d all tasks": "F12.size_panel(F12.SZ_ALL) on RES/pool_plane_sizes_all.json (same seed and draws as fig12b): mean over tasks of the per-task mean family slope x mean span",
        "d long-form, fields, tasks": "RES/pool_plane_sizes_all.json level_a / level_tau; per-task slope as F12; long-form bootstrap here (seed 20261128, 10,000 draws)",
        "e tasks and fields": "RES/scaling_agents_reasoning_all_20261124.json reasoning.by_task[*].by_cap (stored per task, mean of the three models, minus thinking off)",
        "e all tasks, long-form": "mean of those per-task values; 95% bootstrap over tasks here; point estimates checked against reasoning.all_models where the task counts agree",
        "e by field, prompt intervals": "reasoning.by_field (readout, 95% bootstrap over prompts, largest cap)",
        "f tasks and fields": "_fig12c_team_by_task.json (by _fig12c_team_by_task.py with the readout's loading; checked against teams.by_task and teams.groups)",
        "f all tasks, long-form": "mean of the per-task values; 95% bootstrap over tasks here; point estimates equal teams.groups['all tasks'].by_n_minus_single_draft",
        "f by field, prompt intervals": "_fig12c_team_by_task.json by_field (readout boot(), over prompts)"}
    json.dump(jj, open(jf, "w"), indent=1)
    print(json.dumps(AG, indent=0))
    for k in ("d", "e", "f"): print(k, json.dumps({kk: vv for kk, vv in N[{"d": "d_model_size", "e": "e_reasoning", "f": "f_teams"}[k]].items() if kk in ("all_tasks", "long_form")}))
