"""fig12e: the three ways of scaling a generator split by model group. Top row articulated score (blue), bottom row tacit value (purple); one line
per group, labelled in ink at its end with its number of tasks; every line is a mean over tasks; intervals (95% bootstrap over tasks) at each line's
largest setting only. Vocabulary of _style.py: light (here mid) tint = open-weight, dark tint = closed-weight; dashed = 8B or smaller.

  d   model size, one line per open-weight family on real parameter counts: each model minus the family's smallest on the same task, mean over the
      tasks that have the family's smallest model (Llama 3: eight, no 1B best-paper texts), as fig12's family lines.
  d'  the three families pooled into small (8B or less) and large (12B or more): per task, the mean over families of the mean LEVEL of the family's
      models in that class (s.d. of the human reference items; 0 = the average human item), then the mean over tasks. Levels, not changes.
  e   reasoning budget, one line per Qwen 3 size (4B and 8B dashed, 14B solid): with reasoning minus thinking off, per task, then the mean over tasks.
  f   agents in a team: Qwen 2.5 14B (open weight, the fig12c line, 30 tasks), and closed-weight writer teams for every tag whose scores exist locally
      (_fig12de_data.json teams_closed): one line per vendor (Claude: Opus 5.5, Haiku 5.5, Sonnet 5.5; OpenAI: GPT-6 Luna, GPT-6.1 Terra), per task the mean
      over the vendor's writers that cover it; a pooled closed-weight line once two vendors have data; and Qwen 2.5 14B on the closed teams' tasks and
      prompts (per task the mean of its values matched to each closed writer's prompts). Pending tags are named in the caption, never drawn.
DATA (read only): as fig12c (make_fig12c_scaling_every_task.py), plus _fig12de_data.json (re-run when stale, _fig12de_common.ensure_data).
    python3 make_fig12e_scaling_by_model_group.py   -> fig12e_scaling_by_model_group.{pdf, png, preview.png, json}
"""
from _style import *
import make_fig12c_scaling_every_task as F12C
import make_fig12_scaling_triptych as F12
import _fig12de_common as CM

QS, CAPS, NSET, r3 = F12C.QS, F12C.CAPS, F12C.NSET, F12C.r3
NAME = "fig12e_scaling_by_model_group"
OPEN_COL = F12C.FIELD_COL                         # open-weight groups: the tint between light and dark; closed-weight groups: the dark hue
THINK = (("qwen3_4b", "Qwen 3 4B", True), ("qwen3_8b", "Qwen 3 8B", True), ("qwen3_14b", "Qwen 3 14B", False))
VENDORS = ("Claude", "OpenAI")
LN_ORDER = ("Llama 3", "Qwen 2.5", "Gemma 3")


def est_from(M):
    e = CM.tboot(M); return dict(est=r3(e[0]), lo=r3(e[1]), hi=r3(e[2]), n=[int(np.sum(np.isfinite(np.asarray(M, float)[:, j]))) for j in range(np.shape(M)[1])])


def group_data():
    D = dict(d=F12C.size_data(), e=F12C.reasoning_data(), f=F12C.team_data())        # fig12c's order: its draws are unchanged
    X = CM.ensure_data(F12C.SRC_SC, F12C.TEAM_JSON)
    SZ, FAM, TID = F12.SZ_ALL, F12.FAM, F12.TID_ALL                     # 2026-11-26: all 30 tasks
    fams = {ln: sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"]) for ln in LN_ORDER}
    out = dict(d={}, dp={}, e={}, f={})
    # ---- d: family lines (change from the family's smallest), slope x span per family for the report
    span = D["d"]["span"]
    for ln, fs in fams.items():
        tk = [t for t in TID if fs[0] in SZ["tasks"][t]]
        e = dict(sizes=[FAM[f]["position"] for f in fs], labels=[FAM[f]["label"] for f in fs], tasks=tk)
        for q, k, *_ in QS:
            e[q] = est_from(np.array([[SZ["tasks"][t][f][k] - SZ["tasks"][t][fs[0]][k] for f in fs] for t in tk]))
            sl = [np.polyfit(np.log2([FAM[f]["position"] for f in fs if f in SZ["tasks"][t]]), [SZ["tasks"][t][f][k] for f in fs if f in SZ["tasks"][t]], 1)[0] * span for t in TID]
            e[q + "_over_span"] = est_from(np.array(sl)[:, None]); e[q + "_over_span"]["n"] = len(TID)
        out["d"][ln] = e
    # ---- d': small (8B or less) and large (12B or more), levels pooled over families
    for q, k, *_ in QS:
        sm, lg = [], []
        for t in TID:
            sm.append(np.mean([np.mean([SZ["tasks"][t][f][k] for f in fs if f in SZ["tasks"][t] and FAM[f]["position"] <= 8]) for fs in fams.values()]))
            lg.append(np.mean([np.mean([SZ["tasks"][t][f][k] for f in fs if f in SZ["tasks"][t] and FAM[f]["position"] >= 12]) for fs in fams.values()]))
        out["dp"][q] = dict(small=est_from(np.array(sm)[:, None]), large=est_from(np.array(lg)[:, None]), large_minus_small=est_from((np.array(lg) - np.array(sm))[:, None]))
    out["dp"]["models"] = {c: {ln: [FAM[f]["label"] for f in fs if (FAM[f]["position"] <= 8) == (c == "small")] for ln, fs in fams.items()} for c in ("small", "large")}
    # ---- e: one line per Qwen 3 size
    RB = X["reasoning"]["by_task_model"]
    for m, lab, small in THINK:
        ts = sorted(t for t in RB if m in RB[t] and keep(t))
        e = dict(label=lab, small=small, tasks=ts)
        for q, *_ in QS: e[q] = est_from(np.array([[0.0] + [RB[t][m].get(f"rb{B}", {}).get(q, np.nan) for B in CAPS] for t in ts]))
        out["e"][m] = e
    # ---- f: open-weight Qwen 2.5 14B (fig12c), closed-weight vendors, pooled closed, Qwen matched
    Tm = D["f"]; out["f"]["open"] = dict(label="Qwen 2.5 14B", closed=False, tasks=Tm["tasks"], **{q: dict(est=Tm["mean"][q]["est"], lo=Tm["mean"][q]["lo"], hi=Tm["mean"][q]["hi"], n=Tm["mean"][q]["n"]) for q, *_ in QS})
    TC, QM, WR = X["teams_closed"], X["qwen_matched"], X["writers"]
    def lines(writers):
        tasks = sorted({t for w in writers for t in TC.get(w, {})})
        if not tasks: return None
        e = dict(tasks=tasks, writers=sorted(w for w in writers if w in TC))
        for q, *_ in QS:
            M = [[np.mean([TC[w][t][str(n)][q] for w in writers if t in TC.get(w, {}) and str(n) in TC[w][t]]) if any(t in TC.get(w, {}) and str(n) in TC[w][t] for w in writers) else np.nan for n in NSET] for t in tasks]
            e[q] = est_from(np.array(M))
            Mq = [[np.mean([QM[w][t][str(n)][q] for w in writers if t in QM.get(w, {}) and str(n) in QM[w][t]]) if any(t in QM.get(w, {}) and str(n) in QM[w][t] for w in writers) else np.nan for n in NSET] for t in tasks]
            e["matched_" + q] = est_from(np.array(Mq))
        return e
    for v in VENDORS:
        e = lines([w for w in TC if WR[w]["vendor"] == v])
        if e: out["f"][v] = dict(label=v, closed=True, **e)
    vend = [v for v in VENDORS if v in out["f"]]
    if len(vend) >= 2: out["f"]["closed"] = dict(label="Closed weights, pooled", closed=True, **lines(list(TC)))
    if vend:
        allc = lines(list(TC)); out["f"]["matched"] = dict(label="Qwen 2.5 14B, matched", closed=False, tasks=allc["tasks"], **{q: allc["matched_" + q] for q, *_ in QS})
    out["f_pending"] = X["closed_pending"]; out["f_present"] = X["closed_files"]; out["teams_closed_raw"] = TC
    return D, X, out


def draw(D, G):
    WMM, HMM = 183, 82
    fig = plt.figure(figsize=(WMM * MM, HMM * MM))
    L, TOP, RH, RG = 14.0, 9.0, 29.0, 3.4
    wd, wdp, we = 30.0, 11.0, 28.0
    x_d = L; x_dp = x_d + wd + 11.5 + 9.0; x_e = x_dp + wdp + 3.0 + 8.0; x_f = x_e + we + 14.5 + 2.0          # label columns: d 11.5, e 14.5, f to the edge
    rect = lambda x, w, r: [x / WMM, 1 - (TOP + r * (RH + RG) + RH) / HMM, w / WMM, RH / HMM]
    ax = [[fig.add_axes(rect(x, w, r)) for x, w in ((x_d, wd), (x_dp, wdp), (x_e, we), (x_f, we))] for r in range(2)]
    lx = np.log10
    ef = [v for key in ("e", "f") for g in G[key].values() if isinstance(g, dict) and "a" in g for q, *_ in QS for k in ("est", "lo", "hi") for v in g[q][k]]
    ef_lo, ef_hi, ef_tk = F12C.ylim_for(ef, pad=.04, step=.1)
    for r, (q, _, dark, light, rowname) in enumerate(QS):
        oc = OPEN_COL[q]
        # ---- d
        a = ax[r][0]; ref(a); items = []; vals = []
        for ln, e in G["d"].items():
            xs = lx(e["sizes"]); y = e[q]["est"]
            off = {"Llama 3": -.035, "Qwen 2.5": .035}.get(ln, 0.0)               # Llama 70B and Qwen 72B: end marker and interval set apart
            a.plot(xs, y, color=oc, lw=.9, zorder=4); a.scatter(xs[1:-1], y[1:-1], s=8, marker="D", color=oc, zorder=5)
            a.scatter([xs[-1] + off], [y[-1]], s=8, marker="D", color=oc, zorder=5)
            a.plot([xs[-1] + off] * 2, [e[q]["lo"][-1], e[q]["hi"][-1]], color=oc, lw=.7, zorder=5)
            items.append((y[-1], xs[-1], "%s (%d)" % (ln, len(e["tasks"])), 0)); vals += y + [e[q]["lo"][-1], e[q]["hi"][-1]]
        lo, hi, tk = F12C.ylim_for(vals + [0], pad=.08, step=.4 if q == "a" else .2)
        a.set_ylim(lo, hi); a.set_yticks(tk); a.set_xlim(lx(.7), lx(100)); a.set_xticks(lx([1, 3, 8, 32, 72])); a.set_xticklabels(["1", "3", "8", "32", "72"] if r else [])
        F12C.place_labels(a, items, HMM, lead_dx=.05)
        a.set_ylabel(rowname + "\n(change, s.d.)", fontsize=6.5, linespacing=1.2)
        # ---- d': small vs large, levels
        a = ax[r][1]; e = G["dp"][q]
        for j, c in enumerate(("small", "large")):
            a.plot([j, j], [e[c]["lo"][0], e[c]["hi"][0]], color=oc, lw=.7, zorder=5); a.scatter([j], [e[c]["est"][0]], s=11, marker="D", color=oc, zorder=6)
        a.plot([0, 1], [e["small"]["est"][0], e["large"]["est"][0]], color=oc, lw=.6, zorder=4)
        v = [e[c][k][0] for c in ("small", "large") for k in ("lo", "hi")]; lo, hi, tk = F12C.ylim_for(v + [0], pad=.1, step=.2)
        a.set_ylim(lo, hi); a.set_yticks(tk); a.set_xlim(-.5, 1.5); a.set_xticks([0, 1]); a.set_xticklabels(["≤8B", "≥12B"] if r else []); ref(a)
        a.set_ylabel("Level (s.d.)", fontsize=5.5, labelpad=1)
        # ---- e
        a = ax[r][2]; ref(a); items = []; xs = np.arange(len(CAPS) + 1); a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk)
        for k, (m, lab, small) in enumerate(THINK):
            e = G["e"][m]; y = np.asarray(e[q]["est"], float); off = (k - 1) * .09
            a.plot(xs, y, color=oc, lw=.9, ls=DASH if small else "-", zorder=4); a.scatter(xs[1:], y[1:], s=8, marker="D", color=oc, zorder=5)
            a.plot([xs[-1] + off] * 2, [e[q]["lo"][-1], e[q]["hi"][-1]], color=oc, lw=.7, zorder=5)
            items.append((y[-1], xs[-1], "%s (%d)" % (lab, len(e["tasks"])), 0))
        a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["off", "128", "512", "2,048", "8,192"] if r else [])
        F12C.place_labels(a, items, HMM, lead_dx=.18)
        # ---- f
        a = ax[r][3]; ref(a); items = []; xs = np.log2(NSET); a.set_ylim(ef_lo, ef_hi); a.set_yticks(ef_tk)
        order = [k for k in ("open", "matched", "Claude", "OpenAI", "closed") if k in G["f"]]
        for k in order:
            e = G["f"][k]; y = np.asarray(e[q]["est"], float); ok = np.isfinite(y); col_ = dark if e["closed"] else oc
            lw = 1.2 if k == "closed" else (.6 if k == "matched" else .9)
            a.plot(xs[ok], y[ok], color=col_, lw=lw, zorder=5 if e["closed"] else 4); a.scatter(xs[ok], y[ok], s=7 if k == "matched" else 8, marker="D", color=col_, zorder=6)
            jl = np.where(ok)[0][-1]; off = {"open": 0, "matched": -.1, "Claude": .1, "OpenAI": .2, "closed": 0}[k]
            a.plot([xs[jl] + off] * 2, [e[q]["lo"][jl], e[q]["hi"][jl]], color=col_, lw=.7, zorder=6)
            items.append((y[jl], xs[jl], "%s (%d)" % (e["label"], len(e["tasks"])), 0))
        a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["1", "2", "4", "8", "16"] if r else [])
        F12C.place_labels(a, items, HMM, lead_dx=.14)
        ax[r][3].tick_params(axis="y", labelleft=False)
        if r == 0: ax[r][3].text(-.25, ef_lo + .015, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="bottom")
    for row in ax:
        for a in row: a.tick_params(labelsize=5.5, length=2)
    for c, lab in enumerate(["Parameters (billions)", "Pooled families", "Cap on reasoning tokens", "Number of agents in the team"]): ax[1][c].set_xlabel(lab, fontsize=6.5 if c != 1 else 5.5, labelpad=2)
    heads = [("d", "Model size, by family", x_d - 11.0), ("", "Small and large", x_dp - 6.5), ("e", "Reasoning budget, by model size", x_e - 7.0), ("f", "Team size, open and closed weights", x_f - 2.5)]
    yh = 1 - (TOP - 3.0) / HMM
    for l, h, x in heads:
        if l: fig.text(x / WMM, yh, l, fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text((x + (3.6 if l else 0)) / WMM, yh, h, fontsize=6, ha="left", va="baseline")
    handles = [Line2D([], [], color=mix_grey(.55), lw=.9, marker="D", markersize=3, label="open-weight model or family, mean over tasks"),
               Line2D([], [], color=INK, lw=.9, marker="D", markersize=3, label="closed-weight teams, mean over tasks"),
               Line2D([], [], color=mix_grey(.55), lw=.9, ls=DASH, label="8B or smaller")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .008), ncol=3, handlelength=2.4, columnspacing=1.6, borderaxespad=0, fontsize=5.5)
    return fig


def mix_grey(w):
    return F12C.mix(INK, "#d9d9d9", w)


def caption(D, G):
    s = lambda v: "%+.2f" % v; iv = lambda e, j=-1: "%s (%s to %s)" % (s(e["est"][j]), s(e["lo"][j]), s(e["hi"][j]))
    d = G["d"]; dp = G["dp"]; f = G["f"]
    fam = "; ".join("%s %s to %s on %d tasks: articulated score %s, tacit value %s" % (ln, e["labels"][0], e["labels"][-1], len(e["tasks"]), iv(e["a"]), iv(e["tau"])) for ln, e in d.items())
    sizes = "small: %s; large: %s" % tuple("; ".join("%s %s" % (ln, ", ".join(dp["models"][c][ln])) for ln in d) for c in ("small", "large"))
    th = "; ".join("%s articulated score %s, tacit value %s" % (G["e"][m]["label"], iv(G["e"][m]["a"]), iv(G["e"][m]["tau"])) for m, *_ in THINK)
    fl = []
    for k in ("open", "matched", "Claude", "OpenAI", "closed"):
        if k not in f: continue
        e = f[k]; j = int(np.where(np.isfinite(e["a"]["est"]))[0][-1])
        fl.append("%s (%d tasks, %d agents) articulated score %s, tacit value %s" % (e["label"], len(e["tasks"]), NSET[j], iv(e["a"], j), iv(e["tau"], j)))
    o8 = NSET.index(8)
    WN = {"sonnet55agent": "Sonnet 5.5", "opus55agent": "Opus 5.5", "haiku55agent": "Haiku 5.5", "gpt6lunaagent": "GPT-6 Luna", "gpt61terraagent": "GPT-6.1 Terra", "gpt62solagent": "GPT-6.2 Sol", "gpt62astraagent": "GPT-6.2 Astra"}
    present = "; ".join("%s (tag %s, %d tasks)" % (WN[w], t, len(G["f_present"][t])) for t, w in [(t, F12C_TAGS[t]) for t in G["f_present"]])
    pending = ", ".join("%s (tag %s)" % (WN[w], t) for t, w in G["f_pending"].items())
    npc = sorted({e["n_prompts"] for w in X_TC(G) for t in X_TC(G)[w] for e in X_TC(G)[w][t].values()}); ncl = max([int(n) for w in X_TC(G) for t in X_TC(G)[w] for n in X_TC(G)[w][t]] or [0])
    cap = (F12C.TAU_DEF + " Three ways of scaling a generator split by model group; top row articulated score, bottom row tacit value, in s.d. of each task's human "
           "reference items. Each line is a mean over tasks, labelled with its number of tasks; its interval, at the line's largest setting only, is a 95%% bootstrap "
           "interval over tasks. Mid-tone lines are open-weight models, dark lines closed-weight teams; dashed lines are models of 8B or fewer parameters. "
           "d, One line per open-weight family, each model minus the family's smallest on the same task (Llama 3 1B on %d tasks); at the "
           "largest model, %s. "
           "Second view: the three families pooled into small and large models (%s), the level of their texts (0 is the average human reference item), per task the "
           "mean over families, then over the %d tasks: small articulated score %s, tacit value %s; large %s and %s; large minus small %s and %s. "
           "e, Qwen 3 4B, 8B and 14B, each with reasoning capped at 128 to 8,192 tokens minus thinking off on the same prompt; at 8,192 tokens, %s. "
           "f, Teams under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), "
           "the team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size; one agent is one draft and one rewrite. "
           "Qwen 2.5 14B ran up to 16 agents on up to 50 prompts per task, the closed-weight writers up to %d agents on %s prompts per task; the matched line is Qwen 2.5 14B "
           "on the closed-weight teams' tasks and prompts. Closed-weight teams with scores: %s. Pending, without scores yet: %s. At the largest team size "
           "of each line: %s. At 8 agents Qwen 2.5 14B on all its tasks: articulated score %s, tacit value %s."
           % (len([t for t in F12.TID_ALL if "llama1b" in F12.SZ_ALL["tasks"][t]]), fam, sizes, len(F12.TID_ALL), iv(dp["a"]["small"], 0), iv(dp["tau"]["small"], 0), iv(dp["a"]["large"], 0), iv(dp["tau"]["large"], 0),
              iv(dp["a"]["large_minus_small"], 0), iv(dp["tau"]["large_minus_small"], 0), th, ncl, " or ".join(str(v) for v in npc) or "no", present or "none", pending or "none", "; ".join(fl),
              iv(f["open"]["a"], o8), iv(f["open"]["tau"], o8)))
    for bad in ("\N{EM DASH}", "metric", " cell", "criteria model", "dense", "New Yorker"): assert bad not in cap, bad
    return cap


X_TC = lambda G: G["teams_closed_raw"]
F12C_TAGS = {"ag3": "sonnet55agent", "ag4o": "opus55agent", "ag4h": "haiku55agent", "ag4s": "sonnet55agent", "ag4l": "gpt6lunaagent", "ag4t": "gpt61terraagent", "ag4p": "gpt62solagent", "ag4a": "gpt62astraagent"}


def report(D, G):
    """per-group numbers at the largest setting and the groups 0.1 s.d. or more from the all-task mean"""
    rows = {}; diff = {}
    allm = {"d": {q: D["d"]["mean"][q]["end"] for q in ("a", "tau")}, "e": {q: [D["e"]["mean"][q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")},
            "f": {q: [D["f"]["mean"][q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")}}
    for ln, e in G["d"].items():
        rows[f"d {ln}, smallest to largest"] = {q: [e[q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")} | dict(n_tasks=len(e["tasks"]))
        rows[f"d {ln}, slope over the mean span"] = {q: [e[q + "_over_span"][k][0] for k in ("est", "lo", "hi")] for q in ("a", "tau")} | dict(n_tasks=len(F12.TID_ALL))
        dd = {q: round(e[q + "_over_span"]["est"][0] - allm["d"][q][0], 3) for q in ("a", "tau") if abs(e[q + "_over_span"]["est"][0] - allm["d"][q][0]) >= .1}
        if dd: diff[f"d {ln} (slope over span vs the all-family mean)"] = dd
    for c in ("small", "large", "large_minus_small"): rows[f"d' {c} (level)"] = {q: [G["dp"][q][c][k][0] for k in ("est", "lo", "hi")] for q in ("a", "tau")}
    for m, lab, _ in THINK:
        e = G["e"][m]; rows[f"e {lab}, 8,192"] = {q: [e[q][k][-1] for k in ("est", "lo", "hi")] for q in ("a", "tau")} | dict(n_tasks=len(e["tasks"]))
        dd = {q: round(e[q]["est"][-1] - allm["e"][q][0], 3) for q in ("a", "tau") if abs(e[q]["est"][-1] - allm["e"][q][0]) >= .1}
        if dd: diff[f"e {lab} vs the three-model mean"] = dd
    for k, e in G["f"].items():
        j = int(np.where(np.isfinite(e["a"]["est"]))[0][-1])
        rows[f"f {e['label']}, {NSET[j]} agents"] = {q: [e[q][kk][j] for kk in ("est", "lo", "hi")] for q in ("a", "tau")} | dict(n_tasks=len(e["tasks"]))
        if k != "open":
            ref_ = {q: e and G["f"]["open"][q]["est"][j] for q in ("a", "tau")}
            dd = {q: round(e[q]["est"][j] - ref_[q], 3) for q in ("a", "tau") if abs(e[q]["est"][j] - ref_[q]) >= .1}
            if dd: diff[f"f {e['label']} vs Qwen 2.5 14B on all tasks at {NSET[j]} agents"] = dd
            if k in VENDORS and "matched" in G["f"]:
                dm = {q: round(e[q]["est"][j] - G["f"]["matched"][q]["est"][j], 3) for q in ("a", "tau") if abs(e[q]["est"][j] - G["f"]["matched"][q]["est"][j]) >= .1}
                if dm: diff[f"f {e['label']} vs Qwen 2.5 14B matched at {NSET[j]} agents"] = dm
    return rows, diff, allm


if __name__ == "__main__":
    D, X, G = group_data()
    fig = draw(D, G)
    cap = caption(D, G); rows, diff, allm = report(D, G)
    tau_end = lambda e: e["tau"]["est"][int(np.where(np.isfinite(e["tau"]["est"]))[0][-1])]
    fams = [G["d"][ln]["tau"]["est"][-1] for ln in G["d"]]; th = [G["e"][m]["tau"]["est"][-1] for m, *_ in THINK]
    closed = [k for k in ("Claude", "OpenAI", "closed") if k in G["f"]]
    tk = ("Split by model group, tacit value changes by %+.2f to %+.2f s.d. across the three families at each family's largest model and by %+.2f to %+.2f "
          "across the Qwen 3 sizes at 8,192 reasoning tokens" % (min(fams), max(fams), min(th), max(th)))
    if closed:
        jm = int(np.where(np.isfinite(G["f"]["matched"]["tau"]["est"]))[0][-1])
        tk += ("; at %d agents on the same %d tasks and prompts, by %s and by %+.2f for Qwen 2.5 14B teams."
               % (NSET[jm], len(G["f"]["matched"]["tasks"]), " and ".join("%+.2f for %s teams" % (G["f"][k]["tau"]["est"][jm], G["f"][k]["label"]) for k in closed), G["f"]["matched"]["tau"]["est"][jm]))
    else: tk += "; team size: Qwen 2.5 14B only (closed-weight teams pending)."
    save(fig, NAME, tk, cap, [F12C.SRC_SZ, F12C.SRC_SC, F12C.TEAM_JSON, CM.DATA_JSON])
    jf = os.path.join(HERE, NAME + ".json"); j = json.load(open(jf))
    j["numbers"] = dict(units="s.d. of each task's human reference items; [estimate, 2.5%, 97.5%]; d' are levels (0 = the average human item), all else changes",
                        largest_setting=rows, all_tasks_largest=allm, differ_by_0_1=diff, groups=G)
    j["number_sources"] = {"d families": "RES/pool_plane_sizes.json level_a / level_tau (as fig12 family lines); 95% bootstrap over tasks here (_fig12de_common.tboot)",
                           "d' small, large": "RES/pool_plane_sizes.json levels; per task the mean over families of the class mean; bootstrap over tasks",
                           "e models": "_fig12de_data.json reasoning.by_task_model (readout per_group per task and model; mean over tasks equals reasoning.by_model)",
                           "f Qwen 2.5 14B": "fig12c f (make_fig12c_scaling_every_task.team_data; bootstrap over tasks there)",
                           "f closed, matched": "_fig12de_data.json teams_closed and qwen_matched (readout pooled() per task and size, min 14 prompts; Sonnet ag3 checked against scaling_agents_sonnet_teams_20261124.json)"}
    j["closed_pending"] = G["f_pending"]
    json.dump(j, open(jf, "w"), indent=1, default=float)
    print(tk)
    for k, v in rows.items(): print("  %-55s a %s  tau %s  %s" % (k, F12C.f2(v["a"]), F12C.f2(v["tau"]), v.get("n_tasks", "")))
    print(json.dumps(diff, indent=0))
