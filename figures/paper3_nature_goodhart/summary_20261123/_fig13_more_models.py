"""fig13 d-f with more models (2026-11-28: d-f, especially d and e, were sparse, so every available model result is added). Drawing and
legend pieces only, not a figure: make_fig13_consequences.py imports them with FIG13_VARIANT=groupmean_more and writes
fig13_consequences_groupmean_more.{pdf, png, preview.png, json, caption.tex}. The version of 2026-11-28 morning (FIG13_VARIANT=groupmean) is unchanged.

Style of the group-mean version: thin lines = one model or family (mean over its tasks), thick lines with diamonds = means over models with a 95%
bootstrap interval over tasks at the end; mid tone = open weights, dark = closed weights, dashed = 8B or smaller. Data: _fig13_more_models_data.json
(_fig13_more_models_data.py; all 35 tasks; checked there against the stored readouts), re-run here when a score file is newer.

  d   model size: Llama 3, Qwen 2.5, Gemma 3 (as before), Qwen 3 with thinking off, gpt-oss at low effort, OLMo 3 Instruct once scored. Thick: per task
      the mean of the families' slopes on log2 parameters, over their mean span.
  e   left, reasoning cap: change from the 128-token cap (gpt-oss and OLMo 3 Think have no thinking-off mode), Qwen 3 4B/8B/14B and gpt-oss 20B/120B;
      the Qwen 3 lines extend left to thinking off. Thick: mean over the models. right, reasoning effort: change from low effort, gpt-oss 20B/120B
      (low to high) and GPT-6.2 Sol and Astra (low to max). Thick: open-weight mean and closed-weight mean.
  f   team size: Qwen 2.5 14B, gpt-oss 20B/120B (open weights), the closed-weight writers. Thick: open-weight mean and closed-weight mean.
Gemma 4 (the judge's family) is computed by the helper and never drawn or averaged here.
"""
from _style import *
import glob, subprocess
import make_fig12c_scaling_every_task as F12C
import make_fig12e_scaling_by_model_group as F12E
import _fig12de_common as CM

DATA_JSON = os.path.join(HERE, "_fig13_more_models_data.json"); DATA_PY = os.path.join(HERE, "_fig13_more_models_data.py")
TAGS = ("rb1", "rb2", "rb3", "rb5", "ag1", "ag2", "ag5", "osall", "osf5", "osf5q14", "rb6oss", "ag6oss", "cs8", "ca4", "rb6olmo", "ag6olmo", "rb6g4", "ag6g4") + tuple(CM.CLOSED_TAGS)
EFF_TICK = {"low": "low", "medium": "", "high": "high", "xhigh": "", "max": "max"}
nan = lambda v: np.array([np.nan if x is None else x for x in v], float)


def ensure_more():
    CM.ensure_data(F12C.SRC_SC, F12C.TEAM_JSON)                       # _fig12de_data.json first: the helper is checked against it
    deps = [DATA_PY, CM.DATA_JSON] + [f for t in TAGS for k in ("select", "dense") for f in glob.glob(os.path.join(CM.PE, f"{k}_scores_*__{t}.csv"))]
    if not os.path.exists(DATA_JSON) or any(os.path.getmtime(f) > os.path.getmtime(DATA_JSON) for f in deps):
        print("fig13 more-models data stale: running", DATA_PY, flush=True); subprocess.run([sys.executable, DATA_PY], check=True, cwd=HERE)
    return json.load(open(DATA_JSON))


def end_of(e, q):
    y = nan(e[q]["est"]); j = int(np.where(np.isfinite(y))[0][-1]); return j, [e[q]["est"][j], e[q]["lo"][j], e[q]["hi"][j]]


def draw_block(fig, fig_w_mm, fig_h_mm, top_mm, left_mm=14.0, right_mm=181.0, row_h_mm=27.0, row_gap_mm=3.2, letter_dx0=9.5):
    J = ensure_more(); D = F12E.group_data()[0]                         # D: fig12c's d-f data, for the script's unchanged checks
    lx = np.log10; CAPS, NSET, EFF = J["e_caps"]["positions_from_128"], [int(n) for n in J["f"]["positions"]], J["e_effort"]["positions"]
    labw, gaps, share = [11.5, 11.0, 9.5, 9.5], [0.0, 5.0, 2.0, 2.0], (.285, .27, .175, .27)
    wtot = right_mm - left_mm - sum(labw) - sum(gaps); ws = [wtot * s for s in share]; x0s = []; x = left_mm
    for c in range(4): x += gaps[c]; x0s.append(x); x += ws[c] + labw[c]
    tops = [top_mm, top_mm + row_h_mm + row_gap_mm]
    rect = lambda c, r: [x0s[c] / fig_w_mm, 1 - (tops[r] + row_h_mm) / fig_h_mm, ws[c] / fig_w_mm, row_h_mm / fig_h_mm]
    ax = [[fig.add_axes(rect(c, r)) for c in range(4)] for r in range(2)]
    FAM = {ln: e for ln, e in J["d"]["families"].items() if e["group"] == "open"}; SM = J["d"]["mean"]["open"]
    C128 = {m: e for m, e in J["e_caps"]["from_128"].items() if e["group"] == "open"}; COFF = J["e_caps"]["from_off"]; CM_ = J["e_caps"]["mean"]["open_from_128"]
    EM = J["e_effort"]["models"]; EG = {k: v for k, v in J["e_effort"]["mean"].items() if v}
    TW = {m: e for m, e in J["f"]["writers"].items() if e["group"] in ("open", "closed")}; TG = {k: J["f"]["mean"][k] for k in ("open", "closed") if J["f"]["mean"].get(k)}
    # Qwen 3 at thinking off, as the change from the 128 cap on the same prompt: minus (128 cap minus off)
    off_pt = lambda m, q: -COFF[m][q]["est"][1] if m in COFF else None
    THIN = dict(lw=.5, alpha=.65, zorder=3)
    dv = [0] + [v for e in FAM.values() for q in ("a", "tau") for v in nan(e[q]["est"]) if np.isfinite(v)] + [v for q in ("a", "tau") for v in SM[q]["end"]]
    d_lo, d_hi, d_tk = F12C.ylim_for(dv, pad=.08, step=.2)
    ev = [0]
    for q in ("a", "tau"):
        ev += [v for e in C128.values() for v in nan(e[q]["est"]) if np.isfinite(v)] + [off_pt(m, q) for m in C128 if off_pt(m, q) is not None] + end_of(CM_, q)[1]
        ev += [v for e in list(EM.values()) + list(TW.values()) for v in nan(e[q]["est"]) if np.isfinite(v)] + [v for g in list(EG.values()) + list(TG.values()) for v in end_of(g, q)[1]]
    e_lo, e_hi, e_tk = F12C.ylim_for(ev, pad=.03, step=.1)
    for r, (q, _, dark, light, rowname) in enumerate(F12C.QS):
        oc = F12E.OPEN_COL[q]; col_of = {"open": oc, "closed": dark}
        # ---- d: one thin line per open-weight family; thick: mean slope over the mean span
        a = ax[r][0]; ref(a)
        for e in FAM.values(): a.plot(lx(e["sizes"]), nan(e[q]["est"]), color=oc, **THIN)
        X2 = lx([SM["x0"], SM["x1"]]); m = SM[q]["end"]
        a.plot(X2, [0, m[0]], color=oc, lw=1.2, zorder=6); pt(a, X2[1], m[0], m[1], m[2], hue=oc, pooled=True, s=10, zorder=7)
        a.set_ylim(d_lo, d_hi); a.set_yticks(d_tk); a.set_xlim(lx(.7), lx(170)); a.set_xticks(lx([1, 3, 8, 32, 120])); a.set_xticklabels(["1", "3", "8", "32", "120"] if r else [])
        F12C.place_labels(a, [(m[0], X2[1], "%d families" % len(FAM), 0)], fig_h_mm, lead_dx=.05)
        a.set_ylabel(rowname + "\n(change, s.d.)", fontsize=6.5, linespacing=1.2)
        # ---- e, left: reasoning cap, change from the 128-token cap (x: off, 128, 512, 2,048, 8,192)
        a = ax[r][1]; ref(a); xs = np.arange(1, len(CAPS) + 1)
        for m_, e in C128.items():
            y = nan(e[q]["est"]); o = off_pt(m_, q); kw = dict(color=oc, ls=DASH if e.get("small") else "-", **THIN)
            a.plot(xs if o is None else np.r_[0, xs], y if o is None else np.r_[o, y], **kw)
        y = nan(CM_[q]["est"]); a.plot(xs, y, color=oc, lw=1.2, zorder=6)
        for j in range(1, len(xs)): pt(a, xs[j], y[j], *((CM_[q]["lo"][j], CM_[q]["hi"][j]) if j == len(xs) - 1 else (None, None)), hue=oc, pooled=True, s=10, zorder=7)
        a.set_ylim(e_lo, e_hi); a.set_yticks(e_tk); a.set_xlim(-.3, 4.3); a.set_xticks(range(5)); a.set_xticklabels(["off", "128", "512", "2,048", "8,192"] if r else [])
        F12C.place_labels(a, [(y[-1], xs[-1], "%d models" % len(C128), 0)], fig_h_mm, lead_dx=.12)
        # ---- e, right: reasoning effort, change from low effort
        a = ax[r][2]; ref(a); items = []
        for e in EM.values():
            y = nan(e[q]["est"]); ok = np.isfinite(y); a.plot(np.arange(len(y))[ok], y[ok], color=col_of[e["group"]], **THIN)
        for key, g in EG.items():
            y = nan(g[q]["est"]); ok = np.where(np.isfinite(y))[0]; jl = ok[-1]; c_ = col_of[key]
            a.plot(ok, y[ok], color=c_, lw=1.2, zorder=6)
            for j in ok[1:]: pt(a, j, y[j], *((g[q]["lo"][j], g[q]["hi"][j]) if j == jl else (None, None)), hue=c_, pooled=True, s=10, zorder=7)
            items.append((y[jl], jl, key, 0))
        a.set_ylim(e_lo, e_hi); a.set_yticks(e_tk); a.set_xlim(-.4, len(EFF) - 1 + .4); a.set_xticks(range(len(EFF))); a.set_xticklabels([EFF_TICK[k] for k in EFF] if r else [])
        a.tick_params(axis="y", labelleft=False); F12C.place_labels(a, items, fig_h_mm, lead_dx=.16)
        # ---- f: team size
        a = ax[r][3]; ref(a); xs = np.log2(NSET); items = []
        for e in TW.values():
            y = nan(e[q]["est"]); ok = np.isfinite(y); a.plot(xs[ok], y[ok], color=col_of[e["group"]], **THIN)
        for key, g in TG.items():
            y = nan(g[q]["est"]); ok = np.where(np.isfinite(y))[0]; jl = ok[-1]; c_ = col_of[key]
            a.plot(xs[ok], y[ok], color=c_, lw=1.2, zorder=6)
            for j in ok: pt(a, xs[j], y[j], *((g[q]["lo"][j], g[q]["hi"][j]) if j == jl else (None, None)), hue=c_, pooled=True, s=10, zorder=7)
            items.append((y[jl], xs[jl], key, 0))
        a.set_ylim(e_lo, e_hi); a.set_yticks(e_tk); a.set_xlim(-.3, 4.3); a.set_xticks(xs); a.set_xticklabels(["1", "2", "4", "8", "16"] if r else [])
        a.tick_params(axis="y", labelleft=False)
        if r == 0: a.text(-.25, e_hi - .012, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="top")
        F12C.place_labels(a, items, fig_h_mm, lead_dx=.14)
    for c, lab in enumerate(["Parameters (billions)", "Cap on reasoning tokens", "Reasoning effort", "Number of agents in the team"]): ax[1][c].set_xlabel(lab, fontsize=6.5, labelpad=2)
    for row in ax:
        for a in row: a.tick_params(labelsize=5.5, length=2)
    no = sum(e["group"] == "open" for e in TW.values()); nc = sum(e["group"] == "closed" for e in TW.values())
    heads = [("d", "Model size: %d open-weight families" % len(FAM), letter_dx0), ("e", "Reasoning cap: %d open-weight models" % len(C128), 6.2), ("", "Reasoning effort: %d models" % len(EM), 0.0),
             ("f", "Team size: %d writers" % (no + nc), 3.0)]
    for c, (l, h, dx) in enumerate(heads):
        p = ax[0][c].get_position(); xl = (x0s[c] - dx) / fig_w_mm; yl = p.y1 + 2.3 / fig_h_mm
        if l: fig.text(xl, yl, l, fontsize=8, fontweight="bold", ha="left", va="baseline")
        fig.text(xl + (3.6 if l else 0) / fig_w_mm, yl, h, fontsize=6, ha="left", va="baseline", color=INK)
    grey = lambda v: F12C.mix(INK, "#d9d9d9", v)
    handles = [Line2D([], [], color=grey(.55), lw=.5, alpha=.8, label="one open-weight model or family"),
               Line2D([], [], color=INK, lw=.5, alpha=.8, label="one closed-weight model"),
               Line2D([], [], color=grey(.55), lw=1.2, marker="D", markersize=3.2, label="mean over open-weight models"),
               Line2D([], [], color=INK, lw=1.2, marker="D", markersize=3.2, label="mean over closed-weight models"),
               Line2D([], [], color=grey(.55), lw=.9, ls=DASH, label="8B or smaller")]
    return ax, D, handles, dict(J=J, FAM=FAM, SM=SM, C128=C128, CM=CM_, EM=EM, EG=EG, TW=TW, TG=TG)


def caption(NG, tex, b):
    J, FAM, SM, C128, CMn, EM, EG, TW, TG = (NG[k] for k in ("J", "FAM", "SM", "C128", "CM", "EM", "EG", "TW", "TG"))
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v); pct = "95\\%" if tex else "95%"; dash = "--" if tex else "\N{EN DASH}"
    log2 = "$\\log_2$" if tex else "log2"; iv = lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2])); at = lambda e, q, j: [e[q]["est"][j], e[q]["lo"][j], e[q]["hi"][j]]
    end = lambda e, q: end_of(e, q)[1]; join = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]
    note = lambda e: (" (" + e["note"].split(";")[0] + ")") if e.get("note") else ""
    fam = "; ".join("%s%s %s to %s (%d tasks)" % (ln, note(e), e["labels"][0], e["labels"][-1], len(e["tasks"])) for ln, e in FAM.items())
    q3 = J["e_caps"]["mean"]["qwen3_from_off"]; NSET = [int(n) for n in J["f"]["positions"]]; j8 = NSET.index(8)
    no_off = [e["label"] for m, e in C128.items() if m not in J["e_caps"]["from_off"]]; with_off = [e["label"] for m, e in C128.items() if m in J["e_caps"]["from_off"]]
    eo, ec = EG.get("open"), EG.get("closed"); EFFL = J["e_effort"]["positions"]
    eff_models = join(["%s (%d prompts per task)" % (e["label"], e["n_prompts"][1]) for e in EM.values()])
    op = [e for e in TW.values() if e["group"] == "open"]; cl = [TW[w] for w in J["f"]["order_closed"]]
    npc = [min(e["n_prompts"][0] for e in cl), max(e["n_prompts"][1] for e in cl)]
    pend = [n for n, ok in (("OLMo 3", "OLMo 3" in FAM), ("teams of GPT-6.2 Sol", "gpt62solagent" in TW), ("teams of GPT-6.2 Astra", "gpt62astraagent" in TW)) if not ok]
    pend_txt = (" Not drawn because their scoring is unfinished: %s." % join(pend)) if pend else ""
    return (b("d" + dash + "f") + ", Three ways of scaling the generator on %d tasks, as the change from the smallest model of a family (d), from the 128-token reasoning cap or from low "
            "reasoning effort (e) or from a single draft (f); the top row is the articulated score of the texts and the bottom row their tacit value, in s.d. of each task's human "
            "reference items. Thin lines are single models or families, each the mean over its tasks; thick lines with diamonds are means over models (per task the mean over the "
            "models that cover it), with a %s bootstrap interval over tasks at the end. Mid-tone lines are open-weight models and dark lines closed-weight models; dashed lines are "
            "models of 8B or fewer parameters. Both rows of a column share one scale. " % (len(J["tasks"]), pct)
            + b("d") + ", Thin lines: %s, each model minus the family's smallest on the same task. Thick line: per task the mean of the families' slopes on %s parameters, drawn over "
            "their mean span of %.1f doublings (%.1fB to %.0fB), on %d tasks: the articulated score changes by %s and the tacit value by %s. "
            % (fam, log2, SM["span"], SM["x0"], SM["x1"], len(SM["tasks"]), iv(SM["a"]["end"]), iv(SM["tau"]["end"]))
            + b("e") + ", Left: reasoning capped at 128 to 8,192 tokens, minus the 128-token cap on the same prompt, for %s; the lines of %s extend to thinking off, a mode that %s "
            "%s not have (%s). Thick line: the mean of the %d models on %d tasks; at 8,192 tokens the articulated score changes by %s and "
            "the tacit value by %s. Against thinking off, the mean of the three Qwen 3 models at 8,192 tokens changes by %s and %s. "
            % (join([e["label"] for e in C128.values()]), join(with_off), join(no_off), "does" if len(no_off) == 1 else "do",
               "at high reasoning effort, 16 prompts per task" if not any(l.startswith("OLMo 3") for l in no_off) else "gpt-oss at high reasoning effort; gpt-oss and OLMo 3 Think on 16 prompts per task", len(C128), len(CMn["tasks"]),
               iv(end(CMn, "a")), iv(end(CMn, "tau")), iv(at(q3, "a", -1)), iv(at(q3, "tau", -1)))
            + "Right: reasoning effort (%s), minus low effort on the same prompt, for %s. At the highest effort each group ran, the open-weight mean changes by %s and %s and the "
            "closed-weight mean by %s and %s. " % (", ".join(EFFL), eff_models, iv(end(eo, "a")), iv(end(eo, "tau")), iv(end(ec, "a")), iv(end(ec, "tau")))
            + b("f") + ", Teams under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), the "
            "team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size; one agent is one draft and one rewrite. Thin mid-tone lines: "
            "%s; thin dark lines: %s (up to 8 agents, %d to %d prompts per task). Thick lines: per task the mean over the writers that cover it (open weights %d tasks, closed weights "
            "%d). At 8 agents the closed-weight writers change the articulated score by %s and the tacit value by %s, and the open-weight writers by %s and %s (at 16 agents %s and %s).%s"
            % (join(["%s (up to %d prompts per task)" % (e["label"], e["n_prompts"][1]) for e in op]), join([e["label"] for e in cl]), npc[0], npc[1], len(TG["open"]["tasks"]),
               len(TG["closed"]["tasks"]), iv(at(TG["closed"], "a", j8)), iv(at(TG["closed"], "tau", j8)), iv(at(TG["open"], "a", j8)), iv(at(TG["open"], "tau", j8)),
               iv(at(TG["open"], "a", -1)), iv(at(TG["open"], "tau", -1)), pend_txt))
