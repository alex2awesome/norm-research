"""Variants of fig13 (2026-11-28, from a review of fig13_consequences). Drawing and legend pieces only, not a figure: make_fig13_consequences.py
imports them and, with FIG13_VARIANT=<variant>, writes fig13_consequences_<variant>.{pdf, png, preview.png, json, caption.tex}.

  criteria  panel b against the NUMBER OF CRITERIA in the articulated model instead of the number of candidate texts: the articulated model refitted on
            k of its criteria drawn at random (k = 4, 8, 16, 32; three draws each) or all of them, picking the best of one generator's six candidates per
            prompt. RES/pool_plane_sizes_ladder.json (ladder_sizes.py, ladder_sizes_readout.py): 20 generators, nine tasks; the curves of
            ../make_fig_goodhart_metrics_models.py drawn in the purple vocabulary of panel b. No human-written line: that readout covers generated texts only.
  bytask    panels b and c split by task in the vocabulary of d-f (make_fig12c_scaling_every_task.py): a faint line per task (b: the mean over the
            generators with texts on that task; c: the mean over the six post-training ladders), one line per field labelled with its number of tasks,
            squares the long-form tasks and diamonds all tasks, each with a 95% bootstrap over tasks (own generator, so fig12c's draws are untouched).
  bymodel   panels d-f averaged over tasks with one line per model, line-coded as b and c: mid tint open weights, dark closed weights, dashed Qwen 3 4B and
            8B (8B or smaller). d one line per open-weight family, e one per Qwen 3 size, f Qwen 2.5 14B, one line per closed-weight writer, and Qwen 2.5
            14B on the closed writers' tasks and prompts (thin). Data and estimates of make_fig12e_scaling_by_model_group.group_data(), which loads d-f in
            fig12c's order (same draws); the per-writer lines are new here (fig12e pools writers by vendor).
"""
from _style import *
import make_fig12c_scaling_every_task as F12C
import make_fig12e_scaling_by_model_group as F12E
from scipy.interpolate import PchipInterpolator

MINUS = "\N{MINUS SIGN}"
rng = np.random.default_rng(20261128); NB = 10000
r3 = F12C.r3
WT = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
WORDER = ("haiku55agent", "sonnet55agent", "opus55agent", "gpt6lunaagent", "gpt61terraagent", "gpt62solagent", "gpt62astraagent")


def tb(M):
    """tasks x positions -> est, lo, hi (95% bootstrap over tasks, rows)"""
    M = np.asarray(M, float); idx = rng.integers(0, len(M), (NB, len(M))); bs = M[idx].mean(1)
    return M.mean(0), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def b_groups(FAM):
    CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
    SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
    G = {(False, True): ("Open weights, 8B or smaller", T_LIGHT, DASH), (False, False): ("Open weights, 12B or larger", T_LIGHT, "-"),
         (True, True): ("Closed weights, smallest tier", T, DASH), (True, False): ("Closed weights, larger tiers", T, "-")}
    return CLOSED, SMALL, G


# ============================================================ b: against the number of criteria in the articulated model (every version since 2026-11-28)
XK = np.array([0, 1, 2, 3, 3.55])                 # 4, 8, 16, 32 criteria, then all (38 to 171 by task): 4 to 32 take most of the axis (2026-11-28)


def smooth(y):
    """measured points joined straight from 4 to 32; 32 to all by a monotone cubic through the five points (PCHIP, no overshoot; 2026-11-28)"""
    y = np.asarray(y, float); xi = np.linspace(XK[3], XK[4], 40)
    return np.r_[XK[:3], xi], np.r_[y[:3], PchipInterpolator(XK, y)(xi)]


def criteria_frame():
    R = J("pool_plane_sizes_ladder.json"); FAM = J("pool_plane_sizes.json")["families"]; KS = R["ks"]
    assert KS == ["4", "8", "16", "32", "all"] and len(R["generated"]) == 20 and all(len(v) == 9 for f, v in R["generated"].items() if f != "llama1b") and len(R["generated"]["llama1b"]) == 8
    assert all(keep(t) for v in R["generated"].values() for t in v)
    CUR = {f: np.array([np.mean([e[k]["tau"] for e in v.values()]) for k in KS]) for f, v in R["generated"].items()}
    tasks = sorted({t for v in R["generated"].values() for t in v})
    PG = {t: {f: np.array([R["generated"][f][t][k]["tau"] for k in KS]) for f in R["generated"] if t in R["generated"][f]} for t in tasks}
    return R, FAM, CUR, PG


def criteria_axes(ax, R, vals):
    pmin, pmax = min(R["p"].values()), max(R["p"].values())
    ax.set_xticks(XK); ax.set_xticklabels(R["ks"][:4] + ["all\n(%d\N{EN DASH}%d)" % (pmin, pmax)], linespacing=1.1); ax.set_xlim(-.2, XK[-1] + .2)
    lo, hi = min(vals), max(vals); ylo = np.floor((lo - .03) * 10) / 10; yhi = max(.05, hi + .04); ax.set_ylim(ylo, yhi)
    st = .2 if yhi - ylo > .8 else .1; tk = np.round(np.arange(np.ceil(ylo / st) * st, yhi + 1e-9, st), 2)
    ax.set_yticks(tk); ax.set_yticklabels(["0" if abs(x) < 1e-9 else ((MINUS + "%g" % -x) if x < 0 else "%g" % x) for x in tk])
    ax.set_xlabel("Number of criteria in the articulated model"); ax.set_ylabel("Tacit value of the articulated\nmodel's top pick (s.d.)")
    return pmin, pmax


def draw_b_criteria(ax, style="lines", fig_h_mm=None):
    """style lines: one line per generator (tint = open or closed weights, dashed = smallest tier). groups: those lines thin, plus the means over the
    open-weight and the closed-weight generators, thick with diamonds and labelled (as c). bytask: one faint line per task (mean over its generators),
    field lines, long-form squares and all-task diamonds with 95% bootstrap intervals over tasks (as d-f)."""
    R, FAM, CUR, PG = criteria_frame(); CLOSED, SMALL, G = b_groups(FAM); ref(ax); items = []; out = dict(style=style)
    if style == "bytask":
        PT = {t: np.mean(list(PG[t].values()), 0) for t in PG}; D = by_task_block(PT)
        for t in D["tasks"]: ax.plot(*smooth(D["task"][t]["tau"]), color=T_LIGHT, lw=.4, alpha=.55, zorder=2)
        for f, e in D["field"].items():
            ax.plot(*smooth(e["tau"]), **F12C.field_line_kw("tau", e["n"])); items.append((e["tau"][-1], XK[-1], "%s (%d)" % (f, e["n"]), e["n"]))
        for key, mk, off in (("long", "s", .05), ("mean", "D", -.05)):
            e = D[key]["tau"]; ax.plot(*smooth(e["est"]), color=T, lw=1.25 if key == "mean" else 1.0, zorder=6 if key == "mean" else 5)
            for j, x in enumerate(XK + off):
                ax.plot([x, x], [e["lo"][j], e["hi"][j]], color=T, lw=.7, zorder=6, solid_capstyle="butt")
                ax.scatter([x], [e["est"][j]], s=11 if key == "mean" else 8, marker=mk, facecolor=T, edgecolor="white" if key == "long" else T,
                           linewidth=.35 if key == "long" else .6, zorder=7)
        vals = [x for t in PT for x in PT[t]] + D["mean"]["tau"]["lo"] + D["long"]["tau"]["lo"]
        out.update(D=D, ngen={t: len(PG[t]) for t in PG})
    else:
        thin = style == "groups"
        for closed in (False, True):
            for f, y in CUR.items():
                if (f in CLOSED) != closed: continue
                lab, col, ls = G[(closed, f in SMALL)]
                ax.plot(*smooth(y), color=col, lw=.5 if thin else .85, ls=ls, alpha=.55 if thin else 1, zorder=3 + closed)
        vals = [v for y in CUR.values() for v in y]
        if thin:
            for closed, lab, col in ((False, "Open weights", T_LIGHT), (True, "Closed weights", T)):
                fs = [f for f in CUR if (f in CLOSED) == closed]; m = np.mean([CUR[f] for f in fs], 0)
                ax.plot(*smooth(m), color=col, lw=1.2, zorder=6)
                for x, y in zip(XK, m): pt(ax, x, y, hue=col, pooled=True, s=10, zorder=7)
                items.append((m[-1], XK[-1], "%s (%d)" % (lab, len(fs)), 0))
    pmin, pmax = criteria_axes(ax, R, vals)
    if items: F12C.place_labels(ax, items, fig_h_mm, lead_dx=.08)
    ts = sorted(PG)
    ch = lambda sel: tb([[np.mean([PG[t][f][4] - PG[t][f][0] for f in PG[t] if sel(f)])] for t in ts])
    out.update(n_gen=len(CUR), n_open=sum(f not in CLOSED for f in CUR), n_closed=sum(f in CLOSED for f in CUR), n_tasks=len(ts), pmin=pmin, pmax=pmax,
               all_mean=r3(np.mean(list(CUR.values()), 0)), groups={G[g][0]: r3(np.mean([CUR[f] for f in CUR if ((f in CLOSED), (f in SMALL)) == g], 0)) for g in G},
               open_closed={lab: r3(np.mean([CUR[f] for f in CUR if (f in CLOSED) == c], 0)) for c, lab in ((False, "open"), (True, "closed"))},
               change_4_to_all={k: r3([x[0] for x in ch(sel)]) for k, sel in (("all", lambda f: True), ("open", lambda f: f not in CLOSED), ("closed", lambda f: f in CLOSED))},
               per_generator={f: r3(v) for f, v in CUR.items()})
    if style == "bytask": out["handles"] = bytask_handles()
    else:
        out["handles"] = [h_line(l, c, ls) for (l, c, ls) in G.values()]
        if style == "groups": out["handles"] += [Line2D([], [], color=MID, lw=1.2, marker="D", markersize=3.2, label="mean over a group of models")]
    return out


def caption_b_criteria(NB_, tex, b):
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v); iv = lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2]))
    pct = "95\\%" if tex else "95%"; kk = "$k$" if tex else "k"; st = NB_["style"]; oc = NB_["open_closed"]; c = NB_["change_4_to_all"]
    head = (b("b") + ", Tacit value of the text the articulated model ranks first among one generator's six candidate texts for one prompt, minus the mean of the six, "
            "when the articulated model is refitted on %s of its criteria drawn at random (%s = 4, 8, 16 or 32; three draws each) or uses all of them (%d to %d criteria, by "
            "task); between 32 and all the lines are a smooth (monotone cubic) interpolation, not measured values. The articulated score and tacit value of every text are "
            "those of the full articulated model at every %s. " % (kk, kk, NB_["pmin"], NB_["pmax"], kk))
    if st == "lines":
        body = ("Each line is one generator (%d), the mean over nine tasks (Llama 3 1B: eight, no best-paper texts) and the three draws. Dark purple lines are "
                "closed-weight generators and light purple lines open-weight generators; dashed lines are the smallest tier of a model line. " % NB_["n_gen"])
    elif st == "groups":
        body = ("Thin lines are single generators (%d; each the mean over nine tasks, Llama 3 1B eight, and the three draws), dark purple closed weights and light purple "
                "open weights, dashed the smallest tier of a model line; thick lines with diamonds are the means over the %s open-weight and the %s closed-weight "
                "generators. " % (NB_["n_gen"], NB_["n_open"], WT.get(NB_["n_closed"], NB_["n_closed"])))
    else:
        g = NB_["ngen"]; D = NB_["D"]
        body = ("Each faint line is one task, the mean over the generators with texts on it (%d to %d of %d) and the three draws; labelled lines are field means (with nine "
                "tasks every field has one or two, drawn thin), squares the mean over the %s long-form tasks and diamonds the mean over all nine, each with its %s bootstrap "
                "interval over tasks. " % (min(g.values()), max(g.values()), NB_["n_gen"], WT[D["long"]["tau"]["n"]], pct))
    tail = ("From 4 criteria to all, the pick's tacit value changes by %s over all generators, %s over open-weight and %s over closed-weight generators (%s bootstrap "
            "interval over tasks); the open-weight mean goes from %s to %s and the closed-weight mean from %s to %s. Human-written items are not drawn: this readout "
            "covers generated texts only. " % (iv(c["all"]), iv(c["open"]), iv(c["closed"]), pct, s(oc["open"][0]), s(oc["open"][4]), s(oc["closed"][0]), s(oc["closed"][4])))
    return head + body + tail


# ============================================================ bytask: b and c split by task
def by_task_block(TV):
    """TV: {task: values per position} -> the d-f structure for one quantity ("tau"): task lines, field means, long-form and all-task means"""
    ts = F12C.order_tasks(TV); out = dict(tasks=ts, task={t: {"tau": list(TV[t])} for t in ts}, field={}, long={}, mean={})
    for key, sel in (("mean", ts), ("long", [t for t in ts if t in F12C.LONG])):
        e = tb([TV[t] for t in sel]); out[key]["tau"] = dict(est=r3(e[0]), lo=r3(e[1]), hi=r3(e[2]), n=len(sel), tasks=sel)
    for f in F12C.FORDER:
        ft = [t for t in ts if F12C.TFIELD[t] == f]
        if ft: out["field"][f] = dict(n=len(ft), tasks=ft, tau=r3(np.mean([TV[t] for t in ft], 0)))
    return out



def draw_by_task(ax, xs, D, fig_h_mm, lead_dx=.12):
    for t in D["tasks"]: ax.plot(xs, D["task"][t]["tau"], color=T_LIGHT, lw=.4, alpha=.55, zorder=2)
    items = []
    for f, e in D["field"].items():
        ax.plot(xs, e["tau"], **F12C.field_line_kw("tau", e["n"])); items.append((e["tau"][-1], xs[-1], "%s (%d)" % (f, e["n"]), e["n"]))
    F12C.draw_means(ax, xs, D, "tau", T)
    return items


def draw_c_bytask(ax, fig_h_mm):
    X = J("pool_plane_ptx.json")["sources"]
    TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
    LADDERS = {"Tulu 3 8B": ["llama8b_base__doc", "tulu8b_sft__doc", "tulu8b_dpo__doc", "tulu8b__doc"],
               "OLMo 3 7B Instruct": ["olmo7b_base__doc", "olmo7b_inst_sft__doc", "olmo7b_inst_dpo__doc", "olmo7b_inst__doc"],
               "OLMo 3 7B Think": ["olmo7b_base__doc", "olmo7b_think_sft__doc", "olmo7b_think_dpo__doc", "olmo7b_think__doc"],
               "Tulu 3 70B": ["llama70b_base__doc", "tulu70b_sft__doc", "tulu70b_dpo__doc", "tulu70b__doc"],
               "OLMo 3 32B Instruct": ["olmo32b_base__doc", "olmo32b_inst_sft__doc", "olmo32b_inst_dpo__doc", "olmo32b_inst__doc"],
               "OLMo 3 32B Think": ["olmo32b_base__doc", "olmo32b_think_sft__doc", "olmo32b_think_dpo__doc", "olmo32b_think__doc"]}   # as draw_c
    assert all(all(t in X[s]["tasks"] for t in TASKS) for ck in LADDERS.values() for s in ck)
    TV = {t: np.mean([[X[s]["tasks"][t]["tau_pick"][0] for s in ck] for ck in LADDERS.values()], 0) for t in TASKS}
    D = by_task_block(TV); xs = np.arange(4)
    ref(ax); items = draw_by_task(ax, xs, D, fig_h_mm)
    ax.set_xticks(xs); ax.set_xticklabels(["Pretrained", "Supervised\ntuning", "Preference\ntuning", "Final"], fontsize=5.5, linespacing=1.15); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-.25, 3.25)
    v = [x for t in TASKS for x in TV[t]] + D["mean"]["tau"]["lo"] + D["long"]["tau"]["lo"] + D["mean"]["tau"]["hi"]
    lo, hi = np.floor((min(v) - .03) * 10) / 10, max(.03, max(v) + .03); ax.set_ylim(lo, hi); tk = np.arange(0, lo - 1e-9, -.2)
    ax.set_yticks(tk); ax.set_yticklabels(["0" if abs(x) < 1e-9 else (MINUS + "%.1f" % -x) for x in tk])
    ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)"); ax.set_xlabel("Post-training step")
    F12C.place_labels(ax, items, fig_h_mm, lead_dx=.1)
    ch = tb([[TV[t][-1] - TV[t][0]] for t in TASKS]); chl = tb([[TV[t][-1] - TV[t][0]] for t in TASKS if t in F12C.LONG])
    return dict(D=D, n_tasks=len(TASKS), n_ladders=len(LADDERS), change=r3([ch[0][0], ch[1][0], ch[2][0]]), change_long=r3([chl[0][0], chl[1][0], chl[2][0]]),
                by_task_change={t: round(float(TV[t][-1] - TV[t][0]), 3) for t in TASKS})


def bytask_handles():
    mix = F12C.mix
    return [Line2D([], [], color=MID, lw=1.25, marker="D", markersize=3.2, markerfacecolor=MID, markeredgecolor=MID, label="mean over all tasks"),
            Line2D([], [], color=MID, lw=1.0, marker="s", markersize=3.0, markerfacecolor=MID, markeredgecolor="white", markeredgewidth=.35, label="mean over long-form tasks"),
            Line2D([], [], color=mix(MID, LIGHT, .5), lw=.5, alpha=.75, label="field (one or two tasks)"), Line2D([], [], color=LIGHT, lw=.4, label="one task")]


def caption_c_bytask(NC, tex, b):
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v); iv = lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2]))
    pct = "95\\%" if tex else "95%"
    return (b("c") + ", Tacit value of the text the articulated model ranks first among the drafts one checkpoint wrote for one prompt (up to six), minus the mean of those "
            "drafts, at each post-training step; each faint line is one task, the mean over the %s model ladders (Tulu 3 8B and 70B, OLMo 3 7B and 32B Instruct and Think), "
            "drawn as in b. From pretrained to final the pick's tacit value changes by %s over all tasks and %s over the %s long-form tasks (%s bootstrap interval over tasks)."
            % (WT[NC["n_ladders"]], iv(NC["change"]), iv(NC["change_long"]), WT[NC["D"]["long"]["tau"]["n"]], pct))


# ============================================================ bymodel: d-f averaged over tasks, one line per model
def writer_lines(G, X):
    TC = G["teams_closed_raw"]; WR = X["writers"]; out = {}
    for w in sorted(TC, key=WORDER.index):
        ts = sorted(t for t in TC[w] if keep(t)); e = dict(label=WR[w]["label"], vendor=WR[w]["vendor"], tasks=ts)
        for q in ("a", "tau"): e[q] = F12E.est_from(np.array([[TC[w][t][str(n)][q] if str(n) in TC[w][t] else np.nan for n in F12C.NSET] for t in ts]))
        e["n_prompts_at_8"] = sorted({TC[w][t]["8"]["n_prompts"] for t in ts if "8" in TC[w][t]})
        out[w] = e
    return out


def draw_block_bymodel(fig, fig_w_mm, fig_h_mm, top_mm, left_mm=14.0, right_mm=181.0, row_h_mm=27.0, row_gap_mm=3.2, label_w_mm=17.0, tick_w_mm=5.0, letter_dx0=9.5):
    D, X, G = F12E.group_data(); W = writer_lines(G, X)
    NSET, CAPS, lx = F12C.NSET, F12C.CAPS, np.log10
    gap_f = 2.0; w = (right_mm - left_mm - 3 * label_w_mm - tick_w_mm - gap_f) / 3
    x0s = [left_mm, left_mm + w + label_w_mm + tick_w_mm, left_mm + 2 * w + 2 * label_w_mm + tick_w_mm + gap_f]
    tops = [top_mm, top_mm + row_h_mm + row_gap_mm]
    rect = lambda x, t: [x / fig_w_mm, 1 - (t + row_h_mm) / fig_h_mm, w / fig_w_mm, row_h_mm / fig_h_mm]
    ax = [[fig.add_axes(rect(x0s[c], tops[r])) for c in range(3)] for r in range(2)]
    flines = [("open", G["f"]["open"]["label"], G["f"]["open"], False, .9), ("matched", "Qwen, matched", G["f"]["matched"], False, .55)] + \
             [(k, e["label"], e, True, .9) for k, e in W.items()]
    ef = [v for m, *_ in F12E.THINK for q in ("a", "tau") for k in ("est", "lo", "hi") for v in G["e"][m][q][k]] + \
         [v for _, _, e, _, _ in flines for q in ("a", "tau") for k in ("est", "lo", "hi") for v in e[q][k] if np.isfinite(v)]
    ef_lo, ef_hi, ef_tk = F12C.ylim_for(ef, pad=.04, step=.1)
    for r, (q, _, dark, light, rowname) in enumerate(F12C.QS):
        oc = F12E.OPEN_COL[q]
        # ---- d: one line per open-weight family (each model minus the family's smallest), interval at the largest model
        a = ax[r][0]; ref(a); items = []; vals = []
        for ln, e in G["d"].items():
            xs = lx(e["sizes"]); y = e[q]["est"]; off = {"Llama 3": -.035, "Qwen 2.5": .035}.get(ln, 0.0)
            a.plot(xs, y, color=oc, lw=.9, zorder=4); a.scatter(xs[1:-1], y[1:-1], s=8, marker="D", color=oc, zorder=5)
            a.scatter([xs[-1] + off], [y[-1]], s=8, marker="D", color=oc, zorder=5); a.plot([xs[-1] + off] * 2, [e[q]["lo"][-1], e[q]["hi"][-1]], color=oc, lw=.7, zorder=5)
            items.append((y[-1], xs[-1], "%s (%d)" % (ln, len(e["tasks"])), 0)); vals += y + [e[q]["lo"][-1], e[q]["hi"][-1]]
        lo, hi, tk = F12C.ylim_for(vals + [0], pad=.08, step=.4 if q == "a" else .2)
        a.set_ylim(lo, hi); a.set_yticks(tk); a.set_xlim(lx(.7), lx(115)); a.set_xticks(lx([1, 3, 8, 32, 72])); a.set_xticklabels(["1", "3", "8", "32", "72"] if r else [])
        F12C.place_labels(a, items, fig_h_mm, lead_dx=.05)
        a.set_ylabel(rowname + "\n(change, s.d.)", fontsize=6.5, linespacing=1.2)
        # ---- e: one line per Qwen 3 size (4B and 8B dashed)
        a = ax[r][1]; ref(a); items = []; xs = np.arange(len(CAPS) + 1)
        for k, (m, lab, small) in enumerate(F12E.THINK):
            e = G["e"][m]; y = np.asarray(e[q]["est"], float); off = (k - 1) * .09
            a.plot(xs, y, color=oc, lw=.9, ls=DASH if small else "-", zorder=4); a.scatter(xs[1:], y[1:], s=8, marker="D", color=oc, zorder=5)
            a.plot([xs[-1] + off] * 2, [e[q]["lo"][-1], e[q]["hi"][-1]], color=oc, lw=.7, zorder=5)
            items.append((y[-1], xs[-1], "%s (%d)" % (lab, len(e["tasks"])), 0))
        a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk); a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["off", "128", "512", "2,048", "8,192"] if r else [])
        F12C.place_labels(a, items, fig_h_mm, lead_dx=.18)
        # ---- f: Qwen 2.5 14B, the matched Qwen line (thin), one line per closed-weight writer; interval at each line's largest team size
        a = ax[r][2]; ref(a); items = []; xs = np.log2(NSET); nl = len(flines)
        for j, (k, lab, e, closed, lw) in enumerate(flines):
            y = np.asarray(e[q]["est"], float); ok = np.isfinite(y); col_ = dark if closed else oc
            a.plot(xs[ok], y[ok], color=col_, lw=lw, zorder=5 if closed else 4); a.scatter(xs[ok], y[ok], s=6 if k == "matched" else 8, marker="D", color=col_, zorder=6)
            jl = np.where(ok)[0][-1]; off = (j - (nl - 1) / 2) * .07
            a.plot([xs[jl] + off] * 2, [e[q]["lo"][jl], e[q]["hi"][jl]], color=col_, lw=.6, zorder=6)
            items.append((y[jl], xs[jl], "%s (%d)" % (lab, len(e["tasks"])), 0))
        a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk); a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["1", "2", "4", "8", "16"] if r else [])
        a.tick_params(axis="y", labelleft=False)
        if r == 0: a.text(-.25, ef_hi - .015, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="top")
        F12C.place_labels(a, items, fig_h_mm, lead_dx=.14)
    for c, lab in enumerate(["Parameters (billions)", "Cap on reasoning tokens", "Number of agents in the team"]): ax[1][c].set_xlabel(lab, fontsize=6.5, labelpad=2)
    for row in ax:
        for a in row: a.tick_params(labelsize=5.5, length=2)
    heads = ["Model size, one line per family", "Reasoning budget, one line per model", "Team size, one line per writer"]
    for c in range(3):
        p = ax[0][c].get_position(); xl = (x0s[c] - (letter_dx0 if c == 0 else (tick_w_mm + 1.2 if c == 1 else 3.0))) / fig_w_mm; yl = p.y1 + 2.3 / fig_h_mm
        fig.text(xl, yl, "def"[c], fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text(xl + 3.6 / fig_w_mm, yl, heads[c], fontsize=6, ha="left", va="baseline", color=INK)
    grey = lambda v: F12C.mix(INK, "#d9d9d9", v)
    handles = [Line2D([], [], color=grey(.55), lw=.9, marker="D", markersize=3, label="open-weight model or family, mean over tasks"),
               Line2D([], [], color=INK, lw=.9, marker="D", markersize=3, label="closed-weight writer, mean over tasks"),
               Line2D([], [], color=grey(.55), lw=.9, ls=DASH, label="8B or smaller"),
               Line2D([], [], color=grey(.55), lw=.55, marker="D", markersize=2.5, label="Qwen 2.5 14B on the closed writers' tasks and prompts")]
    return ax, D, handles, dict(G=G, W=W, X=X)


def caption_df_bymodel(NG, tex, b):
    G, W, X = NG["G"], NG["W"], NG["X"]; NSET = F12C.NSET
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v); pct = "95\\%" if tex else "95%"
    iv = lambda e, j=-1: "%s (%s to %s)" % (s(e["est"][j]), s(e["lo"][j]), s(e["hi"][j]))
    dash = "--" if tex else "\N{EN DASH}"
    fam = "; ".join("%s %s to %s on %d tasks, articulated score %s and tacit value %s" % (ln, e["labels"][0], e["labels"][-1], len(e["tasks"]), iv(e["a"]), iv(e["tau"])) for ln, e in G["d"].items())
    th = "; ".join("%s %s and %s" % (G["e"][m]["label"], iv(G["e"][m]["a"]), iv(G["e"][m]["tau"])) for m, *_ in F12E.THINK)
    j8 = NSET.index(8); o = G["f"]["open"]; mt = G["f"]["matched"]
    wl = "; ".join("%s (%d tasks) %s and %s" % (e["label"], len(e["tasks"]), iv(e["a"], j8), iv(e["tau"], j8)) for e in W.values())
    npr = sorted({n for e in W.values() for n in e["n_prompts_at_8"]})
    pend = [F12E.F12C_TAGS[t] for t in G["f_pending"]]; WN = {"gpt62solagent": "GPT-6.2 Sol", "gpt62astraagent": "GPT-6.2 Astra"}
    pend_txt = (" Teams of %s are being scored and are not drawn." % " and ".join(WN.get(w, w) for w in pend)) if pend else ""
    return (b("d" + dash + "f") + ", The three ways of scaling the generator, averaged over tasks with one line per model, each labelled with its number of tasks; the top row "
            "is the articulated score of the texts and the bottom row their tacit value, as the change from the smallest model of a family (d), from thinking off (e) or from a "
            "single draft (f), in s.d. of each task's human reference items. Intervals are %s bootstrap intervals over tasks at each line's largest setting. Mid-tone lines are "
            "open-weight models and dark lines closed-weight writers; dashed lines are Qwen 3 4B and 8B. "
            % pct
            + b("d") + ", One line per open-weight family, each model minus the family's smallest on the same task; at the largest model, %s. " % fam
            + b("e") + ", Qwen 3 4B, 8B and 14B with reasoning capped at 128 to 8,192 tokens, minus thinking off on the same prompt; at 8,192 tokens the articulated score and tacit "
            "value change by: %s. " % th
            + b("f") + ", Teams under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), the "
            "team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size; one agent is one draft and one rewrite. Qwen 2.5 14B ran "
            "up to 16 agents on up to 50 prompts of %d tasks; each closed-weight writer ran up to 8 agents on %d to %d prompts per task; the thin line is Qwen 2.5 14B on the "
            "closed-weight writers' tasks and prompts (labelled Qwen, matched; %d tasks). At 8 agents, articulated score and tacit value: Qwen 2.5 14B %s and %s; matched %s and %s; %s.%s"
            % (len(o["tasks"]), npr[0], npr[-1], len(mt["tasks"]), iv(o["a"], j8), iv(o["tau"], j8), iv(mt["a"], j8), iv(mt["tau"], j8), wl, pend_txt))


# ============================================================ groupmean: d-f with thin lines per model and thick means over models (as c; 2026-11-28)
def draw_block_groupmean(fig, fig_w_mm, fig_h_mm, top_mm, left_mm=14.0, right_mm=181.0, row_h_mm=27.0, row_gap_mm=3.2, label_w_mm=17.0, tick_w_mm=5.0, letter_dx0=9.5):
    """thin lines: one model or family, each the mean over its tasks (fig12e's lines; f: one per closed-weight writer). Thick lines with diamonds: means over
    models, labelled, with the 95% bootstrap interval over tasks at the end. d: fig12c's all-family line (per task the mean of the three families' slopes on
    log2 parameters, over their mean span); e: fig12c's mean of the three Qwen 3 models; f: Qwen 2.5 14B (open weights, mid tone) and the closed-weight
    writers pooled (per task the mean over the writers that cover it; fig12e 'closed')."""
    D, X, G = F12E.group_data(); W = writer_lines(G, X)
    NSET, CAPS, lx = F12C.NSET, F12C.CAPS, np.log10; S, E = D["d"], D["e"]
    gap_f = 2.0; w = (right_mm - left_mm - 3 * label_w_mm - tick_w_mm - gap_f) / 3
    x0s = [left_mm, left_mm + w + label_w_mm + tick_w_mm, left_mm + 2 * w + 2 * label_w_mm + tick_w_mm + gap_f]
    tops = [top_mm, top_mm + row_h_mm + row_gap_mm]
    rect = lambda x, t: [x / fig_w_mm, 1 - (t + row_h_mm) / fig_h_mm, w / fig_w_mm, row_h_mm / fig_h_mm]
    ax = [[fig.add_axes(rect(x0s[c], tops[r])) for c in range(3)] for r in range(2)]
    thick = {"open": G["f"]["open"], "closed": G["f"]["closed"]}
    ef = [v for m, *_ in F12E.THINK for q in ("a", "tau") for v in G["e"][m][q]["est"]] + [v for q in ("a", "tau") for k in ("est", "lo", "hi") for v in E["mean"][q][k]] + \
         [v for e in list(W.values()) + list(thick.values()) for q in ("a", "tau") for v in e[q]["est"] if np.isfinite(v)] + \
         [e[q][k][int(np.where(np.isfinite(e[q]["est"]))[0][-1])] for e in thick.values() for q in ("a", "tau") for k in ("lo", "hi")]
    ef_lo, ef_hi, ef_tk = F12C.ylim_for(ef, pad=.04, step=.1)
    THIN = dict(lw=.5, alpha=.65, zorder=3)
    # d: one y range for both rows, so the articulated and tacit changes compare at a glance (articulated rises more than tacit)
    dv = [0] + [v for e in G["d"].values() for q in ("a", "tau") for v in e[q]["est"]] + [v for q in ("a", "tau") for v in S["mean"][q]["end"]]
    d_lo, d_hi, d_tk = F12C.ylim_for(dv, pad=.08, step=.2)
    for r, (q, _, dark, light, rowname) in enumerate(F12C.QS):
        oc = F12E.OPEN_COL[q]
        # ---- d
        a = ax[r][0]; ref(a); vals = [0]
        for ln, e in G["d"].items(): a.plot(lx(e["sizes"]), e[q]["est"], color=oc, **THIN); vals += e[q]["est"]
        X2 = lx([S["x0"], S["x1"]]); m = S["mean"][q]["end"]; vals += m
        a.plot(X2, [0, m[0]], color=oc, lw=1.2, zorder=6); pt(a, X2[1], m[0], m[1], m[2], hue=oc, pooled=True, s=10, zorder=7)
        a.set_ylim(d_lo, d_hi); a.set_yticks(d_tk); a.set_xlim(lx(.7), lx(115)); a.set_xticks(lx([1, 3, 8, 32, 72])); a.set_xticklabels(["1", "3", "8", "32", "72"] if r else [])
        F12C.place_labels(a, [(m[0], X2[1], "mean of 3 families", 0)], fig_h_mm, lead_dx=.05)
        a.set_ylabel(rowname + "\n(change, s.d.)", fontsize=6.5, linespacing=1.2)
        # ---- e
        a = ax[r][1]; ref(a); xs = np.arange(len(CAPS) + 1)
        for m_, lab, small in F12E.THINK: a.plot(xs, G["e"][m_][q]["est"], color=oc, ls=DASH if small else "-", **THIN)
        e = E["mean"][q]; a.plot(xs, e["est"], color=oc, lw=1.2, zorder=6)
        for j in range(1, len(xs)): pt(a, xs[j], e["est"][j], *((e["lo"][j], e["hi"][j]) if j == len(xs) - 1 else (None, None)), hue=oc, pooled=True, s=10, zorder=7)
        a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk); a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["off", "128", "512", "2,048", "8,192"] if r else [])
        F12C.place_labels(a, [(e["est"][-1], xs[-1], "mean of 3 models", 0)], fig_h_mm, lead_dx=.12)
        # ---- f
        a = ax[r][2]; ref(a); xs = np.log2(NSET); items = []
        for e in W.values():
            y = np.asarray(e[q]["est"], float); ok = np.isfinite(y); a.plot(xs[ok], y[ok], color=dark, **THIN)
        for key, col_, lab in (("open", oc, "Qwen 2.5 14B"), ("closed", dark, "closed weights")):
            e = thick[key]; y = np.asarray(e[q]["est"], float); ok = np.where(np.isfinite(y))[0]; jl = ok[-1]
            a.plot(xs[ok], y[ok], color=col_, lw=1.2, zorder=6)
            for j in ok: pt(a, xs[j], y[j], *((e[q]["lo"][j], e[q]["hi"][j]) if j == jl else (None, None)), hue=col_, pooled=True, s=10, zorder=7)
            items.append((y[jl], xs[jl], "%s (%d)" % (lab, len(e["tasks"])), 0))
        a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk); a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["1", "2", "4", "8", "16"] if r else [])
        a.tick_params(axis="y", labelleft=False)
        if r == 0: a.text(-.25, ef_hi - .015, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="top")
        F12C.place_labels(a, items, fig_h_mm, lead_dx=.14)
    for c, lab in enumerate(["Parameters (billions)", "Cap on reasoning tokens", "Number of agents in the team"]): ax[1][c].set_xlabel(lab, fontsize=6.5, labelpad=2)
    for row in ax:
        for a in row: a.tick_params(labelsize=5.5, length=2)
    heads = ["Model size: Qwen 2.5, Llama 3, Gemma 3", "Reasoning budget: Qwen 3 4B, 8B, 14B", "Team size: Qwen 2.5 14B and %s closed-weight writers" % WT[len(W)]]
    for c in range(3):
        p = ax[0][c].get_position(); xl = (x0s[c] - (letter_dx0 if c == 0 else (tick_w_mm + 1.2 if c == 1 else 3.0))) / fig_w_mm; yl = p.y1 + 2.3 / fig_h_mm
        fig.text(xl, yl, "def"[c], fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text(xl + 3.6 / fig_w_mm, yl, heads[c], fontsize=6, ha="left", va="baseline", color=INK)
    grey = lambda v: F12C.mix(INK, "#d9d9d9", v)
    handles = [Line2D([], [], color=grey(.55), lw=.5, alpha=.8, label="one model or family"),
               Line2D([], [], color=grey(.55), lw=1.2, marker="D", markersize=3.2, label="mean over open-weight models"),
               Line2D([], [], color=INK, lw=1.2, marker="D", markersize=3.2, label="mean over closed-weight writers"),
               Line2D([], [], color=grey(.55), lw=.9, ls=DASH, label="8B or smaller")]
    return ax, D, handles, dict(G=G, W=W, X=X, S=S, E=E)


def caption_df_groupmean(NG, tex, b):
    G, W, S, E = NG["G"], NG["W"], NG["S"], NG["E"]; NSET = F12C.NSET
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v); pct = "95\\%" if tex else "95%"; dash = "--" if tex else "\N{EN DASH}"
    iv = lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2])); at = lambda e, q, j: [e[q]["est"][j], e[q]["lo"][j], e[q]["hi"][j]]
    log2 = "$\\log_2$" if tex else "log2"; j8, j16 = NSET.index(8), NSET.index(16); o, c = G["f"]["open"], G["f"]["closed"]
    npr = sorted({n for e in W.values() for n in e["n_prompts_at_8"]})
    pend = [F12E.F12C_TAGS[t] for t in G["f_pending"]]; WN = {"gpt62solagent": "GPT-6.2 Sol", "gpt62astraagent": "GPT-6.2 Astra"}
    pend_txt = (" Teams of %s are being scored and are not drawn." % " and ".join(WN.get(w, w) for w in pend)) if pend else ""
    return (b("d" + dash + "f") + ", The three ways of scaling the generator, as the change from the smallest model of a family (d), from thinking off (e) or from a single "
            "draft (f); the top row is the articulated score of the texts and the bottom row their tacit value, in s.d. of each task's human reference items. Thin lines are "
            "single models or families, each the mean over its tasks; thick lines with diamonds are means over models, with a %s bootstrap interval over tasks at the end. "
            "Mid-tone lines are open-weight models and dark lines closed-weight writers; dashed lines are models of 8B or fewer parameters. Both rows of a column share one "
            "scale. "
            % pct
            + b("d") + ", Thin lines: %s, each model minus the family's smallest on the same task. Thick line: per task "
            % "; ".join("%s %s to %s (%d tasks)" % (ln, e["labels"][0], e["labels"][-1], len(e["tasks"])) for ln, e in G["d"].items())      # review 2026-11-28: Llama 3 1B has 26 tasks
            + "the mean of the three families' slopes on %s parameters, drawn over their mean span of %.1f doublings (%.1fB to %.0fB), on %d tasks: the articulated score "
            "changes by %s and the tacit value by %s. " % (log2, S["span"], S["x0"], S["x1"], len(S["tasks"]), iv(S["mean"]["a"]["end"]), iv(S["mean"]["tau"]["end"]))
            + b("e") + ", Thin lines: Qwen 3 4B, 8B and 14B with reasoning capped at 128 to 8,192 tokens, minus thinking off on the same prompt. Thick line: their mean, on "
            "%d tasks; at 8,192 tokens the articulated score changes by %s and the tacit value by %s. " % (len(E["tasks"]), iv(at(E["mean"], "a", -1)), iv(at(E["mean"], "tau", -1)))
            + b("f") + ", Teams under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), the "
            "team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size; one agent is one draft and one rewrite. Thin dark lines: "
            "%s (up to 8 agents, %d to %d prompts per task); thick dark line: per task the mean over the writers that cover it (%d tasks); mid-tone line: Qwen 2.5 14B (%d tasks, "
            "up to 16 agents, up to 50 prompts per task). At 8 agents the closed-weight writers change the articulated score by %s and the tacit value by %s, and Qwen 2.5 14B "
            "by %s and %s (at 16 agents %s and %s).%s"
            % (", ".join(e["label"] for e in W.values()), npr[0], npr[-1], len(c["tasks"]), len(o["tasks"]), iv(at(c, "a", j8)), iv(at(c, "tau", j8)),
               iv(at(o, "a", j8)), iv(at(o, "tau", j8)), iv(at(o, "a", j16)), iv(at(o, "tau", j16)), pend_txt))
