"""fig12d: the three ways of scaling a generator (columns: model size d, reasoning budget e, agents in a team f), split by field (rows: Figure 1's seven
fields). Each panel: the articulated score (blue) and the tacit value (purple) of the field's tasks, faint lines for single tasks and a thick line with
diamonds for the mean over the field's tasks. Same quantities, tasks and per-task values as fig12c (imported from make_fig12c_scaling_every_task.py).

  faint line   one task; in d one task and one model family (each model minus the family's smallest, real sizes), as fig12c.
  thick line   mean over the field's tasks. d: the per-doubling slope over the families' mean span (fig12c's method), drawn from zero at the geometric
               mean of the smallest models to its end. e, f: the mean of the per-task values at each cap or team size.
  interval     95% bootstrap over the field's tasks (10,000 draws) where the field has three or more tasks under that scaling; where it has one or two,
               95% bootstrap over prompts (the readout's, from _fig12de_data.json for d and e and _fig12c_team_by_task.json for f), and the panel's
               title says so. d: at the end of the line only.
  empty panel  a field with no task under that scaling: a short ink note, no axes.
  y axis       shared within each column.
DATA (read only): as fig12c, plus _fig12de_data.json (written by _fig12de_data.py, re-run when stale; see _fig12de_common.py).
    python3 make_fig12d_scaling_by_field.py   -> fig12d_scaling_by_field.{pdf, png, preview.png, json}
"""
from _style import *
from matplotlib.legend_handler import HandlerTuple
import make_fig12c_scaling_every_task as F12C
import _fig12de_common as CM

QS, FORDER, TFIELD, CAPS, NSET = F12C.QS, F12C.FORDER, F12C.TFIELD, F12C.CAPS, F12C.NSET
r3 = F12C.r3
NAME = "fig12d_scaling_by_field"
COLS = (("d", "Model size: Qwen 2.5, Llama 3, Gemma 3"), ("e", "Reasoning budget: Qwen 3 4B, 8B, 14B"), ("f", "Agents in a team: Qwen 2.5 14B"))


def field_data():
    D = dict(d=F12C.size_data(), e=F12C.reasoning_data(), f=F12C.team_data())       # fig12c's order: its draws are unchanged
    X = CM.ensure_data(F12C.SRC_SC, F12C.TEAM_JSON); TB = json.load(open(F12C.TEAM_JSON))["by_field"]
    S, Rr, Tm = D["d"], D["e"], D["f"]; out = {}
    for f in FORDER:
        c = {}
        # ---- d
        ts = [t for t in S["tasks"] if TFIELD[t] == f]
        if ts:
            e = dict(n=len(ts), tasks=ts, prompts=len(ts) < 3)
            for q, *_ in QS:
                v = [S["task_end"][q][t] for t in ts]
                if len(ts) >= 3: est, lo, hi = CM.tboot(np.array(v)[:, None]); e[q] = r3([est[0], lo[0], hi[0]])
                else:
                    e[q] = X["size_prompt"]["by_field"][f][q]; assert abs(e[q][0] - np.mean(v)) < 2e-3, (f, q)
            c["d"] = e
        # ---- e and f
        for key, P, xs in (("e", Rr, ["off"] + [f"rb{B}" for B in CAPS]), ("f", Tm, [str(n) for n in NSET])):
            ts = [t for t in P["tasks"] if TFIELD[t] == f]
            if not ts: continue
            e = dict(n=len(ts), tasks=ts, prompts=len(ts) < 3, n_at=[int(sum(np.isfinite(P["task"][t]["a"][j]) for t in ts)) for j in range(len(xs))])
            for q, *_ in QS:
                M = np.array([P["task"][t][q] for t in ts])
                if len(ts) >= 3:
                    est, lo, hi = CM.tboot(M); e[q] = dict(est=r3(est), lo=r3(lo), hi=r3(hi))
                else:
                    with np.errstate(all="ignore"): est = np.nanmean(M, 0)
                    lo, hi = [np.nan] * len(xs), [np.nan] * len(xs)
                    for j, k in enumerate(xs):
                        src = (X["reasoning"]["by_field_prompt_boot"].get(f, {}).get(k) if key == "e" else TB.get(f, {}).get(k))
                        if src is None: continue
                        assert src["n_tasks"] == e["n_at"][j] and abs(src[q][0] - est[j]) < 2e-3, (key, f, k, q, src[q], est[j])
                        lo[j], hi[j] = src[q][1], src[q][2]
                    if key == "e": lo[0] = hi[0] = 0.0                          # thinking off: zero by construction
                    e[q] = dict(est=r3(est), lo=r3(lo), hi=r3(hi))
            c[key] = e
        out[f] = c
    return D, X, out


def draw(D, FD):
    WMM, HMM = 183, 186
    fig = plt.figure(figsize=(WMM * MM, HMM * MM))
    L, TOP, RH, GAP = 17.0, 12.0, 18.0, 5.6
    W = [47.0, 47.0, 47.0]; X0 = [L, L + W[0] + 10.5, L + W[0] + W[1] + 21.0]          # right edge at 178 mm
    S, Rr, Tm = D["d"], D["e"], D["f"]; lx = np.log10
    # ---- shared y per column, from every drawn value and interval
    vals = {"d": [v for q, *_ in QS for (_, _, _, y) in S["raw"][q] for v in y], "e": [], "f": []}
    for f, c in FD.items():
        for key in ("d", "e", "f"):
            if key not in c: continue
            for q, *_ in QS:
                e = c[key][q]; vals[key] += (list(e) if key == "d" else e["est"] + e["lo"] + e["hi"])
    for key, P in (("e", Rr), ("f", Tm)): vals[key] += [v for q, *_ in QS for t in P["tasks"] for v in P["task"][t][q]]
    YL = {"d": F12C.ylim_for(vals["d"], pad=.08, step=1.0), "e": F12C.ylim_for(vals["e"], pad=.04, step=.4), "f": F12C.ylim_for(vals["f"], pad=.04, step=.4)}
    axes = {}
    for r, f in enumerate(FORDER):
        top = TOP + r * (RH + GAP)
        for c, (key, _) in enumerate(COLS):
            ax = fig.add_axes([X0[c] / WMM, 1 - (top + RH) / HMM, W[c] / WMM, RH / HMM]); axes[(f, key)] = ax
            cell = FD[f].get(key)
            if cell is None:
                ax.axis("off"); ax.text(.5, .5, "No %s task under this scaling" % f, transform=ax.transAxes, ha="center", va="center", fontsize=5.5, color=INK); continue
            ref(ax); ylo, yhi, tk = YL[key]; ax.set_ylim(ylo, yhi); ax.set_yticks(tk); ax.tick_params(labelsize=5.5, length=2)
            n16 = cell.get("n_at", [cell["n"]])[-1]
            ttl = "%s, %d task%s" % (f, cell["n"], "" if cell["n"] == 1 else "s")
            if key == "f" and n16 != cell["n"]: ttl += " (%d at 16 agents)" % n16
            if cell["prompts"]: ttl += "; interval over prompts"
            ax.set_title(ttl, loc="left", fontsize=5.5, pad=1.6, color=INK)
            if key == "d":
                for q, _, dark, light, _ in QS:
                    for (t, ln, x, y) in S["raw"][q]:
                        if t in cell["tasks"]: ax.plot(lx(x), y, color=light, lw=.45, alpha=.7, zorder=2)
                X = lx([S["x0"], S["x1"]])
                for q, _, dark, light, _ in QS:
                    e = cell[q]; off = -.03 if q == "a" else .03
                    ax.plot(X, [0, e[0]], color=dark, lw=1.1, zorder=5)
                    ax.plot([X[1] + off] * 2, [e[1], e[2]], color=dark, lw=.7, zorder=6)
                    ax.scatter([X[1] + off], [e[0]], s=10, marker="D", facecolor=dark, edgecolor=dark, linewidth=.5, zorder=7)
                ax.set_xlim(lx(.7), lx(100)); ax.set_xticks(lx([1, 3, 8, 32, 72])); ax.set_xticklabels(["1", "3", "8", "32", "72"] if r == len(FORDER) - 1 else [])
            else:
                P = Rr if key == "e" else Tm; xs = np.arange(len(CAPS) + 1) if key == "e" else np.log2(NSET)
                for q, _, dark, light, _ in QS:
                    for t in cell["tasks"]:
                        y = np.asarray(P["task"][t][q], float); ok = np.isfinite(y); ax.plot(xs[ok], y[ok], color=light, lw=.45, alpha=.7, zorder=2)
                for q, _, dark, light, _ in QS:
                    e = cell[q]; off = -.06 if q == "a" else .06; y = np.asarray(e["est"], float); ok = np.isfinite(y)
                    ax.plot(xs[ok], y[ok], color=dark, lw=1.1, zorder=5)
                    for j in np.where(ok)[0]:
                        if key == "e" and j == 0: continue
                        if np.isfinite(e["lo"][j]): ax.plot([xs[j] + off] * 2, [e["lo"][j], e["hi"][j]], color=dark, lw=.7, zorder=6)
                        ax.scatter([xs[j] + off], [y[j]], s=10, marker="D", facecolor=dark, edgecolor=dark, linewidth=.5, zorder=7)
                ax.set_xlim(-.3, 4.3); ax.set_xticks(xs)
                ax.set_xticklabels((["off", "128", "512", "2,048", "8,192"] if key == "e" else ["1", "2", "4", "8", "16"]) if r == len(FORDER) - 1 else [])
    # ---- column headers, axis labels, legend
    for c, (key, head) in enumerate(COLS):
        y = 1 - (TOP - 6.2) / HMM; x = (X0[c] - (13.5 if c == 0 else 6.0)) / WMM
        fig.text(x, y, key, fontsize=8, fontweight="bold", ha="left", va="baseline"); fig.text(x + 3.6 / WMM, y, head, fontsize=6, ha="left", va="baseline")
        axes[(FORDER[-1], key)].set_xlabel(["Parameters (billions)", "Cap on reasoning tokens", "Number of agents in the team"][c], fontsize=6.5, labelpad=2)
    mid = TOP + (len(FORDER) * RH + (len(FORDER) - 1) * GAP) / 2
    fig.text(3.0 / WMM, 1 - mid / HMM, "Change from the smallest model, from thinking off or from a single draft (s.d.)", rotation=90, ha="left", va="center", fontsize=6.5)
    hA = Line2D([], [], color=A, lw=1.1, marker="D", markersize=3, label="articulated score"); hT = Line2D([], [], color=T, lw=1.1, marker="D", markersize=3)
    fA = Line2D([], [], color=A_LIGHT, lw=.45); fT = Line2D([], [], color=T_LIGHT, lw=.45)
    fig.legend(handles=[hA, hT, (fA, fT)], labels=["articulated score, mean over the field's tasks", "tacit value, mean over the field's tasks", "one task (d: one task and model family)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)}, loc="lower center", bbox_to_anchor=(.5, .006), ncol=3, handlelength=2.6, columnspacing=1.6, borderaxespad=0, fontsize=5.5)
    return fig


def caption(D, FD, X):
    S, Rr, Tm = D["d"], D["e"], D["f"]
    s = lambda v: "%+.2f" % v
    last = lambda key, c, q: (c[q] if key == "d" else [c[q]["est"][-1], c[q]["lo"][-1], c[q]["hi"][-1]])
    iv = lambda v: "%s (%s to %s)" % (s(v[0]), s(v[1]), s(v[2]))
    parts = []
    for key, lab in (("d", "over the span"), ("e", "at 8,192 tokens"), ("f", "at 16 agents")):
        rows = []
        for f in FORDER:
            c = FD[f].get(key)
            if c is None: rows.append("%s no task" % f); continue
            n16 = c.get("n_at", [c["n"]])[-1]
            rows.append("%s (%d%s%s) articulated %s, tacit %s" % (f, c["n"], "" if key != "f" or n16 == c["n"] else ", %d at 16" % n16, ", prompts" if c["prompts"] else "",
                                                                  s(last(key, c, "a")[0]), iv(last(key, c, "tau"))))
        parts.append("%s, %s: %s." % (key, lab, "; ".join(rows)))
    cap = (F12C.TAU_DEF + " Each row is one field (Figure 1's order) and each column one way of scaling the generator: model size (d; Qwen 2.5 3B to 72B, Llama 3 1B to 70B "
           "and Gemma 3 4B to 27B on %d tasks), reasoning budget (e; Qwen 3 4B, 8B and 14B with reasoning capped at 128 to 8,192 tokens, the mean of the three models "
           "minus thinking off on the same prompt, %d tasks) and agents in a team (f; Qwen 2.5 14B under three protocols, the team's final text minus a single draft, "
           "averaged over the protocols run at that size, %d tasks; one agent is one draft and one rewrite). Values are changes in s.d. of each task's human reference items. "
           "Faint lines are single tasks (d: one task and one family, each model minus the family's smallest). Thick lines with diamonds are the mean over the field's "
           "tasks, blue for the articulated score and purple for the tacit value; in d the mean is the per-doubling slope (per task the mean of the three families' "
           "slopes on log2 parameters) drawn over the families' mean span of %.1f doublings (%.1fB to %.0fB), with its interval at the end. Intervals are 95%% "
           "bootstrap intervals over the field's tasks where it has three or more tasks under that scaling and over prompts (up to 50 per task) where it has one "
           "or two, as the panel titles state. The number of tasks per field, the field means at the largest setting (articulated score; tacit value with its "
           "interval), and whether the interval is over prompts: " % (len(S["tasks"]), len(Rr["tasks"]), len(Tm["tasks"]), S["span"], S["x0"], S["x1"]) + " ".join(parts))
    for bad in ("\N{EM DASH}", "metric", " cell", "criteria model", "dense", "New Yorker"): assert bad not in cap, bad
    return cap


def takeaway(FD):
    """one claim, from the numbers: the spread of the field means of tacit value at the largest setting, per scaling"""
    rng_ = {}
    for key in ("d", "e", "f"):
        v = [(FD[f][key]["tau"] if key == "d" else FD[f][key]["tau"]["est"])[-1 if key != "d" else 0] for f in FORDER if key in FD[f]]
        rng_[key] = (min(v), max(v))
    return ("Split by field, the field means of tacit value at the largest setting span %+.2f to %+.2f s.d. with model size, %+.2f to %+.2f with reasoning and "
            "%+.2f to %+.2f with team size." % (*rng_["d"], *rng_["e"], *rng_["f"])), rng_


if __name__ == "__main__":
    D, X, FD = field_data()
    fig = draw(D, FD)
    cap = caption(D, FD, X); tk, rng_ = takeaway(FD)
    save(fig, NAME, tk, cap, [F12C.SRC_SZ, F12C.SRC_SC, F12C.TEAM_JSON, CM.DATA_JSON])
    jf = os.path.join(HERE, NAME + ".json"); j = json.load(open(jf))
    ref_all = {"d": {q: D["d"]["mean"][q]["end"] for q in ("a", "tau")}, "e": {q: [D["e"]["mean"][q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")},
               "f": {q: [D["f"]["mean"][q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")}}
    largest = {f: {key: dict(n_tasks=c["n"], interval="prompts" if c["prompts"] else "tasks",
                             **{q: (c[q] if key == "d" else [c[q]["est"][-1], c[q]["lo"][-1], c[q]["hi"][-1]]) for q in ("a", "tau")}) for key, c in FD[f].items()} for f in FORDER}
    j["numbers"] = dict(units="s.d. of each task's human reference items; [estimate, 2.5%, 97.5%]", largest_setting="d: change over the families' mean span; e: 8,192 tokens; f: 16 agents",
                        by_field_largest=largest, all_tasks_largest=ref_all,
                        differ_from_all_tasks_by_0_1={key: {f: {q: round(largest[f][key][q][0] - ref_all[key][q][0], 3) for q in ("a", "tau") if abs(largest[f][key][q][0] - ref_all[key][q][0]) >= .1}
                                                           for f in FORDER if key in largest[f] and any(abs(largest[f][key][q][0] - ref_all[key][q][0]) >= .1 for q in ("a", "tau"))} for key in ("d", "e", "f")},
                        by_field_all_positions={f: {key: c for key, c in FD[f].items()} for f in FORDER})
    j["number_sources"] = {"tasks, per-task values, all-task means": "make_fig12c_scaling_every_task.py (size_data, reasoning_data, team_data); see fig12c_scaling_every_task.json",
                           "field means, fields with three or more tasks": "mean of the per-task values; 95% bootstrap over tasks here (_fig12de_common.tboot, seed 20261126, 10,000 draws)",
                           "d, fields with one or two tasks": "_fig12de_data.json size_prompt.by_field (per-prompt levels reproduce pool_plane_sizes.json; 2,000 draws over prompts)",
                           "e, fields with one or two tasks": "_fig12de_data.json reasoning.by_field_prompt_boot (the readout's boot over prompts; equals reasoning.by_field at 8,192)",
                           "f, fields with one or two tasks": "_fig12c_team_by_task.json by_field (the readout's boot over prompts)"}
    json.dump(j, open(jf, "w"), indent=1)
    print(tk); print(json.dumps(j["numbers"]["differ_from_all_tasks_by_0_1"]))
