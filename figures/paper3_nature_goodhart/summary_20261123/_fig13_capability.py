"""fig13 with panel d on a LATENT CAPABILITY axis (2026-11-28 evening). Drawing and legend pieces only, not a figure: make_fig13_consequences.py imports
them with FIG13_VARIANT=capability and writes fig13_consequences_capability.{pdf, png, preview.png, json, caption.tex}. Panels a-c, e and f are the
oneaxis version's (_fig13_oneaxis.py); no other version is changed.

2026-11-28: panel d uses a latent capability score on the x axis (in the spirit of observational scaling laws), optionally with model parameters
in a strip below, and includes every model that was run, not only the first five.

  d   one point per generator (every released model with scored single drafts, open and closed weights): its task-adjusted mean articulated score
      (blue) and tacit value (purple) (_fig13_capability_data.py) against its capability (_fig13_capability_fit.py: the Epoch Capabilities Index where
      the index lists the model, filled; predicted from public benchmark tables where it does not, open point). LEVELS, not changes: zero is the mean
      of each task's human reference items. Thin lines join one family or release line in order of size (dashed as everywhere: the smallest tier).
      Thick: the least-squares line over all generators with its 95% band.
      Strip underneath: parameter counts of the open-weight generators at their capability.
"""
import subprocess, sys
from _style import *
import make_fig12c_scaling_every_task as F12C
import _fig13_oneaxis as VO

HERE_ = os.path.dirname(os.path.abspath(__file__))
CAP_JSON = os.path.join(HERE_, "_fig13_capability.json"); LEV_JSON = os.path.join(HERE_, "_fig13_capability_data.json")
DATA_PY = os.path.join(HERE_, "_fig13_capability_data.py"); FIT_PY = os.path.join(HERE_, "_fig13_capability_fit.py")
SHARE, GAPS = (.375, .335, .29), (0.0, 13.0, 3.5)                      # d is wider than in the oneaxis version; e carries its own y label
STRIP_MM, STRIP_GAP_MM = 8.0, 1.8
QS, COL, THIN, THICK, DARK, LIGHTQ = VO.QS, VO.COL, VO.THIN, VO.THICK, VO.DARK, VO.LIGHTQ
FITC = {q: F12C.mix(DARK[q], LIGHTQ[q], .62) for q in QS}             # the line over all generators: between the open-weight and the closed-weight tone
mt = os.path.getmtime


def ensure():
    """levels and capability scores, refreshed when a score file or a script is newer"""
    VO.VM.ensure_more()
    if not os.path.exists(LEV_JSON) or mt(LEV_JSON) < max(mt(VO.VM.DATA_JSON), mt(DATA_PY)):
        print("fig13 capability levels stale: running", DATA_PY, flush=True); subprocess.run([sys.executable, DATA_PY], check=True, cwd=HERE_, stdout=subprocess.DEVNULL)
    if not os.path.exists(CAP_JSON) or mt(CAP_JSON) < max(mt(LEV_JSON), mt(FIT_PY)):
        print("fig13 capability fit stale: running", FIT_PY, flush=True); subprocess.run([sys.executable, FIT_PY], check=True, cwd=HERE_, stdout=subprocess.DEVNULL)
    return json.load(open(CAP_JSON)), json.load(open(LEV_JSON))


def draw_d(fig, a, fig_w_mm, fig_h_mm):
    K, LV = ensure(); R = K["readout"]; C = K["capability"]; M = LV["models"]; ms = R["models"]; X = {m: C[m]["x"] for m in ms}; ADJ = R["adjusted"]
    p = a.get_position(); sh = STRIP_MM / fig_h_mm; gp = STRIP_GAP_MM / fig_h_mm
    a.set_position([p.x0, p.y0 + sh + gp, p.width, p.height - sh - gp]); s = fig.add_axes([p.x0, p.y0, p.width, sh])
    lines = {}
    for m in ms: lines.setdefault(M[m]["line"], []).append(m)
    lines = {ln: sorted(ks, key=lambda m: M[m]["rank"]) for ln, ks in lines.items()}
    dashed = lambda u, v: (M[v]["params_b"] <= 8) if M[u]["group"] == "open" else M[u]["small"]        # up to 8B; from a vendor's smallest model
    ref(a); f = R["fit"]["all"]; gx = np.array(f["grid"])
    for qi, q in enumerate(QS):
        for ks in lines.values():
            g = M[ks[0]]["group"]
            for u, v in zip(ks[:-1], ks[1:]): a.plot([X[u], X[v]], [ADJ[u][qi], ADJ[v][qi]], color=COL(q, g), ls=DASH if dashed(u, v) else "-", zorder=3, **THIN)
        L = f["line_" + q]; a.fill_between(gx, L["lo"], L["hi"], color=LIGHTQ[q], alpha=.45, lw=0, zorder=1); a.plot(gx, L["est"], color=FITC[q], lw=THICK, zorder=5)
        for m in ms:
            c = COL(q, M[m]["group"]); a.scatter([X[m]], [ADJ[m][qi]], s=6.5, marker="o", facecolor=c if C[m]["listed"] else "white", edgecolor=c, linewidth=.55, zorder=7)
    AP = R.get("apart", {}); apk = sorted(AP, key=lambda m: M[m]["rank"]); SQ = dict(s=6.0, marker="s", linewidth=.55, zorder=7)
    for qi, q in enumerate(QS):
        c = COL(q, "open")
        for u, v in zip(apk[:-1], apk[1:]): a.plot([AP[u]["x"], AP[v]["x"]], [AP[u]["level"][qi], AP[v]["level"][qi]], color=c, ls=DASH if M[v]["params_b"] <= 8 else "-", zorder=3, **THIN)
        for m in apk: a.scatter([AP[m]["x"]], [AP[m]["level"][qi]], facecolor=c if C[m]["listed"] else "white", edgecolor=c, **SQ)
    VO.yticks(a, -.9, 1.0, .4); xl = (94, 177); loo = [K["leave_one_out"][r]["rmse"] for r in sorted({C[m]["route"] for m in ms if not C[m]["listed"]})]
    a.set_xlim(*xl); a.set_xticks([100, 120, 140, 160]); a.tick_params(axis="x", labelbottom=False)
    a.set_ylabel("Score (s.d.)" if VO.STYLE["short"] else VO.YSIMPLE + " (s.d.)" if VO.STYLE["simple_ylabel"] else "Articulated score\nor tacit value (s.d.)", fontsize=6.5, linespacing=1.2)
    key = [Line2D([], [], marker="o", ls="", color=MID, markersize=2.4, label="the index lists the model"),
           Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MID, markeredgewidth=.55, markersize=2.4, label="inferred capability" if VO.STYLE["short"] else "capability predicted (error about %.0f points)" % np.mean(loo))]
    # 2026-11-29: the key no longer names the Gemma 4 squares or the least-squares line (both are in the legend text)
    a.legend(handles=key, loc="lower right" if apk else "upper left", fontsize=4.8, handlelength=1.5, handletextpad=.4, borderaxespad=.15 if not apk else .35, labelspacing=.22, frameon=False)
    # ---- strip: parameters of the open-weight generators at their capability
    lp = np.log10
    for ks in lines.values():
        ks = [m for m in ks if M[m]["params_b"]]
        if len(ks) > 1: s.plot([X[m] for m in ks], [lp(M[m]["params_b"]) for m in ks], color=MID, lw=.45, alpha=.55, zorder=2)
    for m in ms:
        if not M[m]["params_b"]: continue
        y = lp(M[m]["params_b"])
        s.scatter([X[m]], [y], s=5, marker="o", facecolor=MID if C[m]["listed"] else "white", edgecolor=MID, linewidth=.5, zorder=4)
    if len(apk) > 1: s.plot([AP[m]["x"] for m in apk], [lp(M[m]["params_b"]) for m in apk], color=MID, lw=.45, alpha=.55, zorder=2)
    for m in apk: s.scatter([AP[m]["x"]], [lp(M[m]["params_b"])], s=4.6, marker="s", facecolor=MID if C[m]["listed"] else "white", edgecolor=MID, linewidth=.5, zorder=4)
    s.set_xlim(*xl); s.set_xticks([100, 120, 140, 160]); s.set_ylim(lp(.6), lp(230)); s.set_yticks(lp([1, 10, 100])); s.set_yticklabels(["1", "10", "100"])
    s.tick_params(labelsize=5.5, length=2); s.set_ylabel("Parameters\n(billions)", fontsize=5.5, linespacing=1.1)
    s.set_xlabel("Latent capability (Epoch Capabilities Index)", fontsize=6.5, labelpad=2)
    # 2026-11-29: no "closed weights: not published" note in the strip (the legend text says it)
    a.yaxis.set_label_coords(-9.2 / (p.width * fig_w_mm), .5); s.yaxis.set_label_coords(-(7.7 if VO.STYLE["short"] else 9.2) / (p.width * fig_w_mm), .5)     # short style: "Parameters" lines up with "Score" above it
    return dict(head="Capability: %d models" % (len(ms) + len(apk)), K=K, LV=LV, strip=s)


def after(ax):
    """e carries its own y label: d shows levels, e and f changes"""
    for a_ in (ax[1:] if VO.STYLE["short"] else ax[1:2]): a_.set_ylabel(VO.ylab("", "change, s.d."), fontsize=6.5, linespacing=1.2)


# ============================================================ legend text
def caption_df(NG, tex, b):
    s, iv, pct, dash = VO._fmt(tex); D = NG["DCAP"]; K, LV = D["K"], D["LV"]; R = K["readout"]; C = K["capability"]; M = LV["models"]; ms = R["models"]
    f = R["fit"]; no = f["open"]["n"]; nc = f["closed"]["n"]; nl = sum(C[m]["listed"] for m in ms); pred = [m for m in ms if not C[m]["listed"]]
    assert all(M[m]["group"] == "open" for m in pred) and nl + len(pred) == len(ms) == no + nc
    nt = [M[m]["n_tasks"] for m in ms]; loo = [K["leave_one_out"][r]["rmse"] for r in sorted({C[m]["route"] for m in pred})]
    AR = K["sensitivity"]["arena"]["fit"]["all"]; WT = VO.WT; AP = R.get("apart", {}); apn = [AP[m]["n_tasks"] for m in AP]
    apart = "" if not AP else ("Squares: the %s Gemma 4 models (%s). The judge model whose ratings enter the articulated score is Gemma 4 31B, so its family is shown and enters "
                               "no line and no slope. " % (WT.get(len(AP), len(AP)), ("%d tasks each" % apn[0]) if min(apn) == max(apn) else "%d to %d tasks" % (min(apn), max(apn))))
    intro = (b("d" + dash + "f") + ", Three ways of scaling the generator on %d tasks: across generators placed on a latent capability scale (d, levels), and within a model as the "
             "change from %s (e) or from a single draft (f). In e and f thin lines are single models, each the mean over its tasks; thick lines with "
             "diamonds are means over models (per task the mean over the models that cover it), with a %s bootstrap interval over tasks at the end. e and f share one scale. "
             % (len(LV["tasks"]), "128 reasoning tokens" if NG.get("RC") else "its lowest reasoning level", pct))
    d_text = (b("d") + ", One point per generator (%d: %d open-weight and %d closed-weight): the mean articulated score (blue) and tacit value (purple) of the single drafts it wrote "
              "under the standard instruction, over the tasks it covers (%d to %d of %d; adjusted for which tasks those are by a least-squares fit of task plus generator), "
              "against its latent capability. The capability scale is the Epoch Capabilities Index, a published score fitted across benchmarks with an item-response model "
              "(read on 28 November 2026). Filled points: the index lists the model (%d). Open points: it does not (%s open-weight models), and the value is predicted from the "
              "model's Open LLM Leaderboard average, from its GPQA Diamond and LiveCodeBench scores at Artificial Analysis, or from both, through reference models that have "
              "an index value (leave-one-out error of the prediction %.1f to %.1f index points). Thin lines join the models of one family or release line in order of size "
              "(dashed up to 8B parameters and from a vendor's smallest model). Thick lines: least-squares lines over all generators with a %s band for the slope (bootstrap over tasks, "
              "each capability value redrawn within its uncertainty). Per 10 index points the articulated score changes by %s and the tacit value by %s (difference %s); among the "
              "open-weight generators alone by %s and %s, and among the closed-weight generators alone by %s and %s. With the LMArena text rating as the capability axis "
              "instead (%d generators, none predicted), per 100 rating points: %s and %s. %sThe strip underneath gives the parameter counts of the open-weight generators "
              "(billions) at the same capability values; parameter counts of closed-weight models are not published. "
              % (len(ms), no, nc, min(nt), max(nt), len(LV["tasks"]), nl, WT.get(len(pred), len(pred)), min(loo), max(loo), pct, iv(f["all"]["a"]), iv(f["all"]["tau"]),
                 iv(f["all"]["a_minus_tau"]), iv(f["open"]["a"]), iv(f["open"]["tau"]), iv(f["closed"]["a"]), iv(f["closed"]["tau"]), AR["n"], iv(AR["a"]), iv(AR["tau"]), apart))
    return VO.caption_df(NG, tex, b, intro=intro, d_text=d_text)


def caption_tail(tex, c_levels=False, c_kind=None):
    """c_levels: panel c shows levels (every draft, the full model's pick or a random draft), so its zero line is that of d.
    c_kind 'change': c shows changes from the pretrained checkpoint (zero as in e, f); 'half': the upper half of the drafts minus the lower half"""
    s, iv, pct, dash = VO._fmt(tex); t = VO.caption_tail(tex); old = " or that nothing changes (d" + dash + "f)"; assert t.count(old) == 1 and t.count("(b, c)") == 1
    t = t.replace(old, ", that %s texts score at the mean of the human reference items (%s) or that nothing changes (%s)"
                  % (("the" if c_levels else "a generator's"), "c, d" if c_levels else "d", "c, e, f" if c_kind == "change" else "e, f"))
    if c_kind == "half": t = t.replace("(b, c)", "(b), that the two halves of the drafts do not differ (c)")
    return t.replace("(b, c)", "(b)") if (c_levels or c_kind == "change") else t
