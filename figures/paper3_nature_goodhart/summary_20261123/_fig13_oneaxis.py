"""fig13 with ONE y axis per panel in b-f (2026-11-28 afternoon). Drawing and legend pieces only, not a figure: make_fig13_consequences.py imports them
with FIG13_VARIANT=oneaxis and writes fig13_consequences_oneaxis.{pdf, png, preview.png, json, caption.tex}. No other version is changed.

2026-11-28: the articulated and tacit scores share one scale, so each panel has a single y axis with the two colours named in the legend, and the
model tiers underneath are standardized (open weights, smallest tier / open weights, larger tiers / closed weights, smallest / closed weights, larger
tiers). For e, the reasoning levels are combined on one axis by counting the reasoning tokens the models produce at each level (the alternative
was to discretize the cap into five categories).

  HUE     blue = articulated score, purple = tacit value (one y axis per panel).
  TONE    light = open-weight models, dark = closed-weight models.
  DASH    the smallest tier (open weights: 8B parameters or fewer; closed weights: a vendor's smallest model). In d a family line is dashed up to 8B.
  THICK   with diamonds: the mean over a group of models, 95% bootstrap interval over tasks at its end (d-f).
  b   criteria ladder (pool_plane_sizes_ladder.json): tacit value as in every version, plus the articulated score of the same pick (key "a").
  c   post-training ladders (pool_plane_ptx.json): tau_pick as before, plus a_pick (articulated score of the pick minus the mean of its drafts).
  d   as the groupmean_more version (five open-weight families), both quantities on one axis.
  e   ONE panel: every reasoning ladder at the mean number of reasoning tokens its texts used (_fig13_more_models_data.json, e_tokens): the four caps
      (Qwen 3 4B/8B/14B, gpt-oss 20B/120B at high effort) and the effort levels (gpt-oss 20B/120B, GPT-6.2 Sol and Astra), each as the change from the
      ladder's lowest level. Thick: per task the mean of the models' slopes per doubling of reasoning tokens, over the mean span (as d).
  f   as the groupmean_more version (ten writers), both quantities on one axis.
"""
from _style import *
import make_fig12c_scaling_every_task as F12C
import make_fig12e_scaling_by_model_group as F12E
import _fig13_variants as V
import _fig13_more_models as VM

MINUS = "\N{MINUS SIGN}"
QS = ("a", "tau"); DARK = {"a": A, "tau": T}; LIGHTQ = {"a": A_LIGHT, "tau": T_LIGHT}
OPEN = {q: F12C.mix(DARK[q], LIGHTQ[q], .22) for q in QS}             # open weights: close to the light tint, strong enough for a 0.5 pt line
COL = lambda q, group: DARK[q] if group == "closed" else OPEN[q]
THIN = dict(lw=.5, alpha=.62); THICK = 1.25
SMALL_WRITERS = ("haiku55agent", "gpt6lunaagent")                      # the smallest tier of each closed-weight line among the team writers
YLAB = "Articulated score or tacit value"
nan = VM.nan; WT = V.WT
rng = np.random.default_rng(20261128 + 11)
C_TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
C_LADDERS = {                                                         # make_fig13_consequences.draw_c (fig7): name -> (checkpoints, smallest tier)
    "Tulu 3 8B": (["llama8b_base__doc", "tulu8b_sft__doc", "tulu8b_dpo__doc", "tulu8b__doc"], True),
    "OLMo 3 7B Instruct": (["olmo7b_base__doc", "olmo7b_inst_sft__doc", "olmo7b_inst_dpo__doc", "olmo7b_inst__doc"], True),
    "OLMo 3 7B Think": (["olmo7b_base__doc", "olmo7b_think_sft__doc", "olmo7b_think_dpo__doc", "olmo7b_think__doc"], True),
    "Tulu 3 70B": (["llama70b_base__doc", "tulu70b_sft__doc", "tulu70b_dpo__doc", "tulu70b__doc"], False),
    "OLMo 3 32B Instruct": (["olmo32b_base__doc", "olmo32b_inst_sft__doc", "olmo32b_inst_dpo__doc", "olmo32b_inst__doc"], False),
    "OLMo 3 32B Think": (["olmo32b_base__doc", "olmo32b_think_sft__doc", "olmo32b_think_dpo__doc", "olmo32b_think__doc"], False)}
C_STEPS = ["Pretrained", "Supervised\ntuning", "Preference\ntuning", "Final"]


def yticks(ax, lo, hi, step):
    tk = np.round(np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step), 2); ax.set_ylim(lo, hi); ax.set_yticks(tk)
    ax.set_yticklabels(["0" if abs(x) < 1e-9 else ((MINUS + "%g" % -x) if x < 0 else "%g" % x) for x in tk])


def end_pt(ax, x, e, hue, dx=0.0):
    """the diamond at the end of a group mean with its 95% interval; dx separates two intervals that end at one x"""
    pt(ax, x + dx, e[0], e[1], e[2], hue=hue, pooled=True, s=10, zorder=7)


# ============================================================ b and c: the pick against its candidates, both quantities, one shared scale
# 2026-11-29 (alternatives to scoring only the articulated model's pick: every generation scored, the dense model's pick scored, a subsample of generations
# scored, or the y axis relabelled 'Articulated score (blue), tacit value (purple)'; and for c a broken y axis or similar, so that the lines are not
# compressed by the scale): draw_bc takes the
# scoring of c (c_basis), a broken y axis for c (c_break) and a column for the full model's pick in b (b_full). Its defaults draw the oneaxis version as before.
STYLE = dict(simple_ylabel=False, e_pooled=False, short=False, e_left=None, scaling_heads=False, b_break=False, sft=False)   # simple_ylabel: one plain y label in b-f; e_pooled: e with ONE mean curve over all models (2026-11-30)
# short (2026-11-30: "Articulated score or tacit value" was too long, so the label is "Score" and "tacit value" is renamed "tacit score" to avoid
# confusion; the first "open (13)" in b becomes "open\nmodels(13)"; d-f carry no model counts; f is headed "multi-agent collaboration"): the y label
# of b-f is "Score", the legend names the tacit score, and the heads of d-f carry no counts.
# scaling_heads, b_break (2026-11-30 evening, for the version that is in the paper): the heads of d-f read "Scaling ..." (to make the scaling laws clear), and b
# has a break in the x axis between 32 and all, with corresponding breaks in the lines.
# sft (2026-11-30 night): c's second step reads "Supervised fine-tuning". The heads of d-f under scaling_heads now read "Effects of Scaling ..." (more informative
# titles); the titles of a-c are drawn in make_fig13_consequences.py.
# e_left (the thick lines are extended back towards the first x-axis tick instead of starting at the midpoint): 'extend' continues the
# mean lines left of 128 tokens over the models that have levels there (two; thinner line, open diamonds); 'crop' starts the x axis at 128 tokens.
YSIMPLE = "Articulated score (blue),\ntacit value (purple)"
_HERE = os.path.dirname(os.path.abspath(__file__))
BASES_JSON = os.path.join(_HERE, "_fig13_bases_data.json"); BASES_PY = os.path.join(_HERE, "_fig13_bases_data.py")
C_WHAT = {"pick": "of the articulated model's pick", "all": "of every draft", "full": "of the full model's pick", "rand": "of one draft drawn at random",
          "change": "of every draft", "half": "of the drafts, upper minus lower half"}
# 2026-11-30 (in the allgen version the direction of c appeared reversed, so alternatives including a return to the articulated model's pick are explored;
# e was hard to read, so the average lines are interpolated, and the darker articulated score no longer drops below zero): c_basis 'change' = every draft as the change from the pretrained
# checkpoint, 'half' = the upper half of a prompt's drafts by articulated score minus the lower half (_fig13_c_tradeoff_data.json); STYLE['e_pooled'] = e
# with every ladder re-referenced to 128 reasoning tokens and one mean curve over all models at common token counts (_fig13_reasoning_curve_data.json).
TRADE_JSON = os.path.join(_HERE, "_fig13_c_tradeoff_data.json"); TRADE_PY = os.path.join(_HERE, "_fig13_c_tradeoff_data.py")
CURVE_JSON = os.path.join(_HERE, "_fig13_reasoning_curve_data.json"); CURVE_PY = os.path.join(_HERE, "_fig13_reasoning_curve_data.py")
POOLC = {q: F12C.mix(DARK[q], LIGHTQ[q], .62) for q in QS}             # a mean over open-weight and closed-weight models together (the tone of d's lines in the capability version)


def _fresh(out, script, srcs):
    import subprocess, sys
    if not os.path.exists(out) or os.path.getmtime(out) < max(os.path.getmtime(f) for f in [script] + srcs):
        print("stale: running", script, flush=True); subprocess.run([sys.executable, script], check=True, cwd=_HERE, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def tradeoff_data():
    """_fig13_c_tradeoff_data.json: the drafts of one checkpoint for one prompt (levels, upper half minus lower half, slope of tacit value on articulated score)"""
    return _fresh(TRADE_JSON, TRADE_PY, [BASES_PY, BASES_JSON, os.path.join(RES, "pool_plane_ptx.json")])


def reasoning_curve():
    """_fig13_reasoning_curve_data.json: every reasoning ladder re-referenced to 128 tokens, and the mean over models at common token counts"""
    return _fresh(CURVE_JSON, CURVE_PY, [VM.DATA_JSON])


def ylab(what, unit="s.d."):
    """the y label of a panel in b-f: the two quantities, what is scored, the unit"""
    if STYLE["short"]: return "Score " + (what + " " if what else "") + "(%s)" % unit
    return YSIMPLE + " (%s)" % unit if STYLE["simple_ylabel"] else YLAB + "\n" + (what + " " if what else "") + "(%s)" % unit


def bases_data():
    """_fig13_bases_data.json (levels of every text, of the articulated pick, of the full model's pick and of one text drawn at random), refreshed when stale"""
    import subprocess, sys
    src = [BASES_PY, os.path.join(RES, "pool_plane_ptx.json"), os.path.join(RES, "pool_plane_sizes_ladder.json")]
    if not os.path.exists(BASES_JSON) or os.path.getmtime(BASES_JSON) < max(os.path.getmtime(f) for f in src):
        print("fig13 scoring bases stale: running", BASES_PY, flush=True); subprocess.run([sys.executable, BASES_PY], check=True, cwd=_HERE, stdout=subprocess.DEVNULL)
    return json.load(open(BASES_JSON))


def bands_for(ya, yt, step=.1, pad=.02, min_gap=.3):
    """y ranges of the two quantities -> one band, or two (lower first) when they lie at least min_gap apart; a band within 0.25 of zero takes in the zero line"""
    r = lambda v: [float(np.floor((min(v) - pad) / step + 1e-9) * step), float(np.ceil((max(v) + pad) / step - 1e-9) * step)]

    def zero(b):
        if 0 < b[0] <= .25 + 1e-9: b[0] = -.03
        if -.25 - 1e-9 <= b[1] < 0: b[1] = .03
        return b
    b1, b2 = sorted([r(ya), r(yt)])
    if b2[0] - b1[1] < min_gap - 1e-9: return [zero([min(b1[0], b2[0]), max(b1[1], b2[1])])]
    return [zero(b1), zero(b2)]


def split_axis(ax, bands, fig_h_mm, gap_mm=1.8):
    """ax -> one axes per band in its place (lower first), with ONE scale (the same s.d. per mm in every part) and break marks on the y axis"""
    if len(bands) == 1: return [ax]
    fig = ax.figure; p = ax.get_position(); g = gap_mm / fig_h_mm; tot = sum(hi - lo for lo, hi in bands); H = p.height - g * (len(bands) - 1); axs = []; y0 = p.y0
    for lo, hi in bands:
        h = H * (hi - lo) / tot; axs.append(fig.add_axes([p.x0, y0, p.width, h])); y0 += h + g
    ax.remove(); dx = .9 / (p.width * fig.get_figwidth() * 25.4)
    for a in axs[1:]: a.spines["bottom"].set_visible(False); a.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for k, a in enumerate(axs):
        dy = .55 / (a.get_position().height * fig_h_mm); kw = dict(transform=a.transAxes, color=INK, lw=.5, clip_on=False, zorder=10, solid_capstyle="butt")
        if k < len(axs) - 1: a.plot([-dx, dx], [1 - dy, 1 + dy], **kw)
        if k > 0: a.plot([-dx, dx], [-dy, dy], **kw)
    return axs


def draw_b(ax_b, b_full=False):
    """number of criteria in the articulated model. b_full: one more column, the pick of the FULL model among the same six texts (_fig13_bases_data.json)"""
    R, FAM, CUR, PG = V.criteria_frame(); CLOSED, SMALL, _ = V.b_groups(FAM); KS = R["ks"]; XK = V.XK
    PT = {"tau": PG, "a": {t: {f: np.array([R["generated"][f][t][k]["a"] for k in KS]) for f in R["generated"] if t in R["generated"][f]} for t in PG}}
    C = {q: {f: np.mean([PT[q][t][f] for t in PT[q] if f in PT[q][t]], 0) for f in CUR} for q in QS}
    assert all(np.allclose(C["tau"][f], CUR[f]) for f in CUR)
    grp = lambda f: "closed" if f in CLOSED else "open"; ts = sorted(PG); vals = []; items = []; M = {}
    # with the broken x axis every line is straight between measured values (2026-11-30: with an x-axis break the
    # values between the breaks are not interpolated; each line is straight and breaks with the axis): a curve between 32 and all would draw a shape that was not measured
    path = (lambda y: (XK, np.asarray(y, float))) if (STYLE["b_break"] and not b_full) else V.smooth
    ref(ax_b)
    for q in QS:
        for g in ("open", "closed"):
            fs = [f for f in CUR if grp(f) == g]
            for f in fs: ax_b.plot(*path(C[q][f]), color=COL(q, g), ls=DASH if f in SMALL else "-", zorder=3 + (g == "closed"), **THIN)
            m = np.mean([C[q][f] for f in fs], 0); M[(q, g)] = m; ax_b.plot(*path(m), color=COL(q, g), lw=THICK, zorder=6)
            for x, y in zip(XK, m): pt(ax_b, x, y, hue=COL(q, g), pooled=True, s=10, zorder=7)
            items.append((m[-1], XK[-1], ("open\nmodels (%d)" % len(fs)) if (STYLE["short"] and (q, g) == ("a", "open")) else "%s (%d)" % (g, len(fs)), 0)); vals += [v for f in fs for v in C[q][f]]
    sel = (("all", lambda f: True), ("open", lambda f: f not in CLOSED), ("closed", lambda f: f in CLOSED))
    ch = lambda q, s_: V.tb([[np.mean([PT[q][t][f][4] - PT[q][t][f][0] for f in PT[q][t] if s_(f)])] for t in ts])
    CH = {q: {k: V.r3([x[0] for x in ch(q, s_)]) for k, s_ in sel} for q in ("tau", "a")}        # tau first: the draws of V.draw_b_criteria, so its numbers
    pmin, pmax = min(R["p"].values()), max(R["p"].values()); xt = list(XK); xl = KS[:4] + ["all\n(%d\N{EN DASH}%d)" % (pmin, pmax)]; FULL = None
    if b_full:                                                           # not a criteria count: set apart by a dotted line; labels move to this column
        BJ = bases_data()["b"]; assert set(BJ["generators"]) == set(CUR); XF = XK[-1] + .95; items = []; FULL = {}
        ax_b.axvline(XK[-1] + .5, color=LIGHT, lw=.5, ls=(0, (1, 1.6)), zorder=1)
        for qi, q in enumerate(QS):
            for g, off in (("open", -.11), ("closed", .11)):
                fs = [f for f in CUR if grp(f) == g]; G_ = BJ["generators"]
                pg = [float(np.mean([G_[f]["full"][t][qi] - G_[f]["all"][t][qi] for t in G_[f]["tasks"]])) for f in fs]; e = BJ["group"][g]["full"][q]["gain"]
                faint(ax_b, [XF + off] * len(pg), pg, hue=COL(q, g), s=4); pt(ax_b, XF + off, e[0], e[1], e[2], hue=COL(q, g), pooled=True, s=10, zorder=7)
                items.append((e[0], XF + off, "%s (%d)" % (g, len(fs)), 0)); vals += pg + list(e); FULL[(q, g)] = e
        xt.append(XF); xl.append("full\nmodel")
    ax_b.set_xticks(xt); ax_b.set_xticklabels(xl, linespacing=1.1); ax_b.set_xlim(-.2, xt[-1] + (.3 if b_full else .2))
    ax_b.set_xlabel("Number of criteria in the articulated model"); ax_b.set_ylabel(ylab("of the articulated model's top pick"))
    if STYLE["b_break"] and not b_full:                                  # the x axis is broken between 32 and all, and every line with it (the zero line too)
        from matplotlib.patches import Rectangle
        xb = (XK[3] + XK[4]) / 2; h = .042; tr = ax_b.get_xaxis_transform(); sp = ax_b.spines["bottom"]
        ax_b.add_patch(Rectangle((xb - h, -.012), 2 * h, 1.012, transform=tr, facecolor="white", edgecolor="none", zorder=6.6, clip_on=False))
        for x_ in (xb - h, xb + h): ax_b.plot([x_ - .017, x_ + .017], [-.017, .017], transform=tr, color=sp.get_edgecolor(), lw=sp.get_linewidth(), solid_capstyle="butt", clip_on=False, zorder=9)
    NB_ = dict(n_gen=len(CUR), n_open=sum(f not in CLOSED for f in CUR), n_closed=sum(f in CLOSED for f in CUR), n_tasks=len(ts), pmin=pmin, pmax=pmax, change_4_to_all=CH,
               group_means={"%s %s" % (q, g): V.r3(m) for (q, g), m in M.items()}, per_generator={q: {f: V.r3(v) for f, v in C[q].items()} for q in QS})
    if FULL: NB_["full"] = {"%s %s" % k: v for k, v in FULL.items()}
    return NB_, vals, items


def draw_c(ax_c, fig_h_mm, basis="pick", brk=False):
    """post-training steps (make_fig13_consequences.draw_c, with the articulated score of the same pick). basis 'pick': the articulated model's pick minus
    the mean of its drafts; 'all', 'full', 'rand': LEVELS of every draft, of the full model's pick, of one draft drawn at random (_fig13_bases_data.json).
    brk: the y axis is broken where the two quantities lie apart. Returns NC, the values drawn, and whether c can share b's scale."""
    X = J("pool_plane_ptx.json")["sources"]
    assert all(all(t in X[s]["tasks"] for t in C_TASKS) for ck, _ in C_LADDERS.values() for s in ck) and all(keep(t) for t in C_TASKS)
    get = {"tau": lambda e: e["tau_pick"][0], "a": lambda e: e["a_pick"]}
    VAL = {q: {n: np.array([[get[q](X[s]["tasks"][t]) for t in C_TASKS] for s in ck]) for n, (ck, _) in C_LADDERS.items()} for q in QS}
    GROUPS = {True: [n for n in C_LADDERS if C_LADDERS[n][1]], False: [n for n in C_LADDERS if not C_LADDERS[n][1]]}

    def change_since_pretrained(q, names, r):
        D = np.mean([VAL[q][n] - VAL[q][n][0] for n in names], 0)
        bs = np.array([D[:, r.integers(0, len(C_TASKS), len(C_TASKS))].mean(1) for _ in range(5000)])
        return D.mean(1), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    r7 = np.random.default_rng(20261123)                                 # draw_c's generator and order: the tacit-value numbers equal fig7's
    CHC = {"tau": {small: change_since_pretrained("tau", GROUPS[small], r7) for small in (True, False)}}
    CHC["a"] = {small: change_since_pretrained("a", GROUPS[small], rng) for small in (True, False)}
    YV = {q: {n: VAL[q][n].mean(1) for n in C_LADDERS} for q in QS}; MV = {(q, small): np.mean([YV[q][n] for n in names], 0) for q in QS for small, names in GROUPS.items()}; BG = None
    if basis in ("all", "full", "rand"):
        BJ = bases_data()["c"]; BG = BJ["group"][basis]; gk = {True: "small", False: "large"}
        assert BJ["tasks"] == C_TASKS and {n: v["sources"] for n, v in BJ["ladders"].items()} == {n: ck for n, (ck, _) in C_LADDERS.items()}
        assert all(np.allclose(np.array(BJ["values"]["art_gain"][n][q]), VAL[q][n], atol=2e-4) for q in QS for n in C_LADDERS)      # the helper's pick is this panel's pick
        YV = {q: {n: np.array(BJ["values"][basis][n][q]).mean(1) for n in C_LADDERS} for q in QS}
        MV = {(q, small): np.array(BG[gk[small]][q]["level"]["est"]) for q in QS for small in GROUPS}
        assert all(np.allclose(MV[(q, small)], np.mean([YV[q][n] for n in GROUPS[small]], 0), atol=5e-4) for q in QS for small in GROUPS)
    ENDS = None; TG = None
    if basis in ("change", "half"):
        TJ = tradeoff_data(); TG = TJ["group"]; gk = {True: "small", False: "large"}; key = {"change": "all_", "half": "half_"}[basis]; kind = "change" if basis == "change" else "level"
        assert TJ["tasks"] == C_TASKS and {n: v["sources"] for n, v in TJ["ladders"].items()} == {n: ck for n, (ck, _) in C_LADDERS.items()}
        assert all(np.allclose(np.array(TJ["values"][n]["pick_" + q]), VAL[q][n], atol=2e-4) for q in QS for n in C_LADDERS)      # the helper's pick is this panel's pick
        raw = {q: {n: np.array(TJ["values"][n][key + q]) for n in C_LADDERS} for q in QS}                                           # steps x tasks
        YV = {q: {n: (raw[q][n] - (raw[q][n][0] if basis == "change" else 0)).mean(1) for n in C_LADDERS} for q in QS}
        MV = {(q, small): np.array(TG[gk[small]][key + q][kind]["est"]) for q in QS for small in GROUPS}
        assert all(np.allclose(MV[(q, small)], np.mean([YV[q][n] for n in GROUPS[small]], 0), atol=5e-4) for q in QS for small in GROUPS)
        if basis == "change":
            BGc = bases_data()["c"]["group"]["all"]; ENDS = {(q, small): [BGc[gk[small]][q]["change"][k][-1] for k in ("est", "lo", "hi")] for q in QS for small in GROUPS}
            assert all(abs(ENDS[(q, small)][0] - MV[(q, small)][-1]) < 5e-4 for q in QS for small in GROUPS)
    ext = {q: ([v for (q_, _), e in ENDS.items() if q_ == q for v in e] if ENDS else []) for q in QS}                    # the intervals drawn at the final step
    bands = bands_for(*[[v for n in C_LADDERS for v in YV[q][n]] + ext[q] for q in QS]) if (brk or basis != "pick") else None
    axs = split_axis(ax_c, bands, fig_h_mm) if (brk and bands and len(bands) == 2) else [ax_c]
    xs = np.arange(4); LEV = {}; vals = []
    for k, a_ in enumerate(axs):
        if len(axs) == 1 or bands[k][0] <= 0 <= bands[k][1]: ref(a_)
        for q in QS:
            for n, (ck, small) in C_LADDERS.items():
                y = YV[q][n]; a_.plot(xs, y, color=OPEN[q], ls=DASH if small else "-", zorder=2, **THIN)
                if k == 0: vals += list(y)
            for small, names in GROUPS.items():
                m = MV[(q, small)]; LEV[(q, small)] = m
                a_.plot(xs, m, color=OPEN[q], lw=THICK, ls=DASH if small else "-", zorder=3)
                for x, y in zip(xs if not ENDS else xs[:-1], m): pt(a_, x, y, hue=OPEN[q], pooled=True, s=10)
                if ENDS: end_pt(a_, xs[-1], ENDS[(q, small)], OPEN[q], {("a", True): -.105, ("a", False): -.035, ("tau", True): +.035, ("tau", False): +.105}[(q, small)])
        a_.set_xlim(-.25, 3.25)
    a0 = axs[0]; a0.set_xticks(xs); a0.set_xticklabels([x.replace("Supervised\ntuning", "Supervised\nfine-tuning") for x in C_STEPS] if STYLE["sft"] else C_STEPS, fontsize=5.5, linespacing=1.15); a0.tick_params(axis="x", length=0, pad=3)
    a0.set_xlabel("Post-training step"); a0.set_ylabel(ylab(C_WHAT[basis], "change, s.d." if basis == "change" else "s.d."))
    if len(axs) == 2:
        st = .1 if sum(hi - lo for lo, hi in bands) <= 1.0 + 1e-9 else .2
        for a_, (lo, hi) in zip(axs, bands): yticks(a_, lo, hi, st)
        p0, p1 = axs[0].get_position(), axs[1].get_position(); a0.yaxis.set_label_coords(-10.6 / (p0.width * a0.figure.get_figwidth() * 25.4), ((p0.y0 + p1.y1) / 2 - p0.y0) / p0.height)
    elif bands: yticks(a0, bands[0][0], bands[0][1], .2)
    NC = dict(S7=CHC["tau"][True], L7=CHC["tau"][False], SA=CHC["a"][True], LA=CHC["a"][False], n_tasks=len(C_TASKS), n_ladders=len(C_LADDERS), basis=basis,
              levels={"%s %s" % (q, "7B and 8B" if small else "32B and 70B"): V.r3(m) for (q, small), m in LEV.items()})
    if len(axs) == 2: NC["bands"] = [[round(float(x), 2) for x in b_] for b_ in bands]
    if BG: NC["group"] = BG; NC["rand_sd"] = bases_data()["c"]["rand_sd"]
    if TG: NC["trade"] = TG
    if ENDS: NC["ends"] = {"%s %s" % (q, "small" if small else "large"): e for (q, small), e in ENDS.items()}
    draw_c.axes = axs                                                    # for a caller that restyles the panel (the comparison sheet)
    return NC, vals, (basis == "pick" and not brk)


def draw_bc(ax_b, ax_c, fig_h_mm, c_basis="pick", c_break=False, b_full=False):
    NB_, vals, items = draw_b(ax_b, b_full)
    NC, vals_c, shared = draw_c(ax_c, fig_h_mm, c_basis, c_break)
    # ---- one scale for b and c (the oneaxis version); b alone when c is broken or shows levels
    if shared: vals = vals + vals_c
    lo = np.floor((min(vals) - .03) * 10) / 10; hi = np.ceil((max(vals) + .03) * 10) / 10
    for a in ((ax_b, ax_c) if shared else (ax_b,)): yticks(a, lo, hi, .2)
    F12C.place_labels(ax_b, items, fig_h_mm, lead_dx=.08)
    return NB_, NC


def legends(fig, x_frac, y1_frac, y2_frac):
    """two legend rows for b-f: the two quantities (hue), and underneath the model tiers (tone and dash) with the group mean"""
    grey = lambda v: F12C.mix(INK, "#d9d9d9", v)
    h1 = [Line2D([], [], color=A, lw=1.6, label="Articulated score"), Line2D([], [], color=T, lw=1.6, label="Tacit score" if STYLE["short"] else "Tacit value")]
    h2 = [Line2D([], [], color=grey(.35), lw=.9, ls=DASH, label="Open weights, smallest tier"), Line2D([], [], color=grey(.35), lw=.9, label="Open weights, larger tiers"),
          Line2D([], [], color=INK, lw=.9, ls=DASH, label="Closed weights, smallest tier"), Line2D([], [], color=INK, lw=.9, label="Closed weights, larger tiers"),
          Line2D([], [], color=MID, lw=THICK, marker="D", markersize=3.2, label="mean over a group of models")]
    kw = dict(loc="lower center", handlelength=2.2, columnspacing=1.5, borderaxespad=0, fontsize=5.5)
    fig.legend(handles=h1, bbox_to_anchor=(x_frac, y1_frac), ncol=2, **kw); fig.legend(handles=h2, bbox_to_anchor=(x_frac, y2_frac), ncol=5, **kw)


# ============================================================ d-f: one row, both quantities on one axis
def draw_block(fig, fig_w_mm, fig_h_mm, top_mm, left_mm=14.5, right_mm=180.5, row_h_mm=36.0, letter_dx0=13.3, share=(.30, .385, .315), gaps=(0.0, 10.0, 3.5), d_drawer=None):
    """d_drawer (capability version, _fig13_capability.py): draws panel d itself on ax[0] and returns dict(head=...); share and gaps: panel widths"""
    J_ = VM.ensure_more(); D = F12E.group_data()[0]                    # D: fig12c's d-f data, for the script's unchanged checks
    lx = np.log10; NSET = [int(n) for n in J_["f"]["positions"]]
    gaps = list(gaps)
    wtot = right_mm - left_mm - sum(gaps); ws = [wtot * s for s in share]; x0s = []; x = left_mm
    for c in range(3): x += gaps[c]; x0s.append(x); x += ws[c]
    ax = [fig.add_axes([x0s[c] / fig_w_mm, 1 - (top_mm + row_h_mm) / fig_h_mm, ws[c] / fig_w_mm, row_h_mm / fig_h_mm]) for c in range(3)]
    FAM = {ln: e for ln, e in J_["d"]["families"].items() if e["group"] == "open"}; SM = J_["d"]["mean"]["open"]
    ET = J_["e_tokens"]; LAD = {k: v for k, v in ET["ladders"].items() if v["group"] in ("open", "closed")}; EG = {g: ET["mean"][g] for g in ("open", "closed") if ET["mean"].get(g)}
    TW = {m: e for m, e in J_["f"]["writers"].items() if e["group"] in ("open", "closed")}; TG = {k: J_["f"]["mean"][k] for k in ("open", "closed") if J_["f"]["mean"].get(k)}
    # ---- d: one thin line per open-weight family (dashed up to 8B); thick: mean slope over the mean span
    DCAP = None
    if d_drawer is not None: DCAP = d_drawer(fig, ax[0], fig_w_mm, fig_h_mm)
    else:
        a = ax[0]; ref(a); dv = [0.0]
        for q in QS:
            for e in FAM.values():
                xs = lx(e["sizes"]); y = nan(e[q]["est"]); dv += [v for v in y if np.isfinite(v)]
                for i in range(len(xs) - 1):
                    if np.isfinite(y[i]) and np.isfinite(y[i + 1]): a.plot(xs[i:i + 2], y[i:i + 2], color=OPEN[q], ls=DASH if e["sizes"][i + 1] <= 8 else "-", zorder=3, **THIN)
            X2 = lx([SM["x0"], SM["x1"]]); m = SM[q]["end"]; dv += list(m)
            a.plot(X2, [0, m[0]], color=OPEN[q], lw=THICK, zorder=6); end_pt(a, X2[1], m, OPEN[q])
        lo, hi, _ = F12C.ylim_for(dv, pad=.06, step=.2); yticks(a, lo, hi, .2)
        a.set_xlim(lx(.7), lx(170)); a.set_xticks(lx([1, 3, 8, 32, 120])); a.set_xticklabels(["1", "3", "8", "32", "120"])
        a.set_ylabel(ylab("", "change, s.d."), fontsize=6.5, linespacing=1.2); a.set_xlabel("Parameters (billions)", fontsize=6.5, labelpad=2)
    # ---- e: every reasoning ladder at the reasoning tokens its texts used; thick: mean slope per doubling of tokens over the mean span
    a = ax[1]; ref(a); ev = [0.0]; OFF = {"a": -.011, "tau": +.011}; RC = reasoning_curve() if STYLE["e_pooled"] else None
    if RC:                                                               # every ladder from 128 reasoning tokens; ONE mean over all models at common token counts
        assert set(RC["ladders"]) == set(LAD) and all(RC["ladders"][k]["tokens"] == LAD[k]["tokens"] for k in LAD); mm = RC["mean"]["all"]; gx = lx(mm["grid"]); EL = STYLE["e_left"]
        for q in QS:
            for k, v in RC["ladders"].items():
                tk = np.array(v["tokens"], float); y = nan(v[q])
                if EL == "crop" and tk[0] < 127: on = tk >= 128; tk = np.r_[128.0, tk[on]]; y = np.r_[0.0, y[on]]       # drawn from 128 tokens, where the line is zero
                ev += list(y); a.plot(lx(tk), y, color=COL(q, v["group"]), ls=DASH if v["small"] else "-", zorder=3 + (v["group"] == "closed"), lw=.45, alpha=.5)
            y = np.array(mm[q]["est"]); e_ = [mm[q][k][-1] for k in ("est", "lo", "hi")]; ev += list(y) + e_
            a.plot(gx, y, color=POOLC[q], lw=THICK, zorder=6); end_pt(a, gx[-1], e_, POOLC[q], OFF[q])
            for x_, y_ in zip(gx[:-1], y[:-1]): pt(a, x_, y_, hue=POOLC[q], pooled=True, s=10, zorder=7)
            if EL == "extend":                                           # left of 128 tokens: the mean over the models with levels there (thinner, open diamonds)
                ml = mm["left"]; xl_ = lx(ml["grid"] + [128]); yl_ = np.r_[ml[q]["est"], 0.0]; ev += list(yl_)
                a.plot(xl_, yl_, color=POOLC[q], lw=.8, zorder=6)
                a.scatter(xl_[:-1], yl_[:-1], s=7.5, marker="D", facecolor="white", edgecolor=POOLC[q], linewidth=.65, zorder=8)
    for q in QS if not RC else ():
        for v in LAD.values():
            y = nan(v[q]["est"]); ev += list(y); a.plot(lx(v["tokens"]), y, color=COL(q, v["group"]), ls=DASH if v["small"] else "-", zorder=3 + (v["group"] == "closed"), **THIN)
        for g, m in EG.items():
            X2 = lx([m["x0"], m["x1"]]); e_ = m[q]["end"]; ev += list(e_)
            a.plot(X2, [0, e_[0]], color=COL(q, g), lw=THICK, zorder=6); end_pt(a, X2[1], e_, COL(q, g), OFF[q])
    # ---- f: team size
    b_ = ax[2]; ref(b_); xs = np.log2(NSET); OFFF = {"a": -.035, "tau": +.035}
    for q in QS:
        for w, e in TW.items():
            y = nan(e[q]["est"]); ok = np.isfinite(y); ev += list(y[ok])
            b_.plot(xs[ok], y[ok], color=COL(q, e["group"]), ls=DASH if w in SMALL_WRITERS else "-", zorder=3 + (e["group"] == "closed"), **THIN)
        for g, m in TG.items():
            y = nan(m[q]["est"]); ok = np.where(np.isfinite(y))[0]; jl = ok[-1]; c_ = COL(q, g)
            b_.plot(xs[ok], y[ok], color=c_, lw=THICK, zorder=6)
            for j in ok[:-1]: pt(b_, xs[j], y[j], hue=c_, pooled=True, s=10, zorder=7)
            e_ = [m[q][k][jl] for k in ("est", "lo", "hi")]; ev += e_; end_pt(b_, xs[jl], e_, c_, OFFF[q])
    lo, hi, _ = F12C.ylim_for(ev, pad=.012, step=.1)
    for a_ in (a, b_): yticks(a_, lo, hi, .05)
    TOK = [8, 32, 128, 512, 2048, 8192]
    if RC and STYLE["e_left"] == "crop": TOK = [128, 512, 2048, 8192]
    a.set_xlim(lx(96 if TOK[0] == 128 else 5.5), lx(11000)); a.set_xticks(lx(TOK)); a.set_xticklabels(["{:,}".format(t) for t in TOK]); a.set_xlabel("Reasoning tokens produced per text", fontsize=6.5, labelpad=2)
    if RC and STYLE["e_left"] == "extend":
        ml = RC["mean"]["all"]["left"]; a.text(lx(45), lo + .012, "%s models" % WT[len(ml["models"])], fontsize=4.8, color=MID, ha="center", va="bottom")
        a.text(lx(512), lo + .012, "%s models" % WT[len(RC["mean"]["all"]["models"])], fontsize=4.8, color=MID, ha="center", va="bottom")
        a.plot([lx(128)] * 2, [lo, lo + .03], color=LIGHT, lw=.5, zorder=1)
    b_.set_xlim(-.3, 4.3); b_.set_xticks(xs); b_.set_xticklabels([str(n) for n in NSET]); b_.tick_params(axis="y", labelleft=bool(STYLE["short"]))     # short style (2026-11-30): f has its own y axis label and no note
    b_.set_xlabel("Number of agents in the team", fontsize=6.5, labelpad=2)
    if not STYLE["short"]: b_.text(-.25, hi - .004, "1 agent: one draft, one rewrite", fontsize=5, color=MID, ha="left", va="top")
    for a_ in ax: a_.tick_params(labelsize=5.5, length=2)
    nm = len({v["model"] for v in LAD.values()}); no = sum(e["group"] == "open" for e in TW.values()); nc = sum(e["group"] == "closed" for e in TW.values())
    heads = [("d", DCAP["head"] if DCAP else "Model size: %d open-weight families" % len(FAM), letter_dx0), ("e", "Reasoning: %d models" % nm, 8.0), ("f", "Team size: %d writers" % (no + nc), 2.6)]
    if STYLE["short"]: heads = [("d", "Model-Size Capability" if DCAP else "Model size", letter_dx0), ("e", "Reasoning", 8.0), ("f", "Multi-agent collaboration", 8.0)]
    if STYLE["scaling_heads"]: heads = [("d", "Effects of Scaling Model-Size Capability", letter_dx0), ("e", "Effects of Scaling Reasoning Tokens", 8.0), ("f", "Effects of Scaling Multi-Agent Collaboration", 8.0)]
    for c, (l, h, dx) in enumerate(heads):
        p = ax[c].get_position(); xl = (x0s[c] - dx) / fig_w_mm; yl = p.y1 + 2.3 / fig_h_mm
        fig.text(xl, yl, l, fontsize=8, fontweight="bold", ha="left", va="baseline"); fig.text(xl + 3.6 / fig_w_mm, yl, h, fontsize=6, ha="left", va="baseline", color=INK)
    return ax, D, None, dict(J=J_, FAM=FAM, SM=SM, LAD=LAD, EG=EG, TW=TW, TG=TG, DCAP=DCAP, RC=RC)


# ============================================================ legend text
def _fmt(tex):
    s = (lambda v: "$%+.2f$" % v) if tex else (lambda v: "%+.2f" % v)
    return s, (lambda e: "%s (%s to %s)" % (s(e[0]), s(e[1]), s(e[2]))), ("95\\%" if tex else "95%"), ("--" if tex else "\N{EN DASH}")


def caption_b(NB_, tex, b):
    s, iv, pct, dash = _fmt(tex); kk = "$k$" if tex else "k"; c = NB_["change_4_to_all"]
    return (b("b") + ", Articulated score (blue) and tacit value (purple) of the text the articulated model ranks first among one generator's six candidate texts for one prompt, "
            "each minus the mean of the six, when the articulated model is refitted on %s of its criteria drawn at random (%s = 4, 8, 16 or 32; three draws each) or uses all of "
            "them (%d to %d criteria, by task); between 32 and all the lines are a smooth (monotone cubic) interpolation, not measured values. Both quantities of every text "
            "are those of the full articulated model at every %s. Thin lines are single generators (%d; each the mean over nine tasks, Llama 3 1B eight, and the three draws); "
            "thick lines with diamonds are the means over the %d open-weight and the %s closed-weight generators. From 4 criteria to all, the pick's articulated score changes "
            "by %s over open-weight and by %s over closed-weight generators, and its tacit value by %s and %s (%s bootstrap interval over tasks). Human-written items are not "
            "drawn: this readout covers generated texts only. "
            % (kk, kk, NB_["pmin"], NB_["pmax"], kk, NB_["n_gen"], NB_["n_open"], WT.get(NB_["n_closed"], NB_["n_closed"]), iv(c["a"]["open"]), iv(c["a"]["closed"]),
               iv(c["tau"]["open"]), iv(c["tau"]["closed"]), pct)
            + ("" if not NB_.get("full") else
               "The last column, set apart by a dotted line, is the text the full model ranks first among the same six texts, minus their mean (faint dots: single generators; "
               "diamonds: group means with a %s interval over tasks): its tacit value is %s over open-weight and %s over closed-weight generators, and its articulated score "
               "%s and %s. " % (pct, iv(NB_["full"]["tau open"]), iv(NB_["full"]["tau closed"]), iv(NB_["full"]["a open"]), iv(NB_["full"]["a closed"]))))


def caption_c(NC, tex, b):
    s, iv, pct, dash = _fmt(tex); last = lambda e: [e[0][-1], e[1][-1], e[2][-1]]; basis = NC.get("basis", "pick"); bands = NC.get("bands")
    lad = ("at each post-training step of %s model ladders writing under one shared document prompt: Tulu 3 8B and 70B (pretrained: Llama 3.1), OLMo 3 7B and 32B, Instruct and "
           "Think. Final is the released model. Thin lines are single ladders; diamonds are the mean of the three 7B and 8B ladders (dashed) and of the three 32B and 70B ladders "
           "(solid). " % WT[NC["n_ladders"]])
    brk = "b and c share one scale." if not bands else ("The y axis is broken between %s and %s; both parts have one scale, which is not that of b." % (s(bands[0][1]), s(bands[1][0])))
    if basis == "pick":
        return (b("c") + ", The same two quantities for the text the articulated model ranks first among the drafts one checkpoint wrote for one prompt (up to six), each minus the "
                "mean of those drafts, averaged over %s tasks, %sFrom pretrained to final, the pick's tacit value changes by %s in the 7B and 8B ladders and "
                "by %s in the 32B and 70B ladders, and its articulated score by %s and %s (%s bootstrap interval over tasks). %s"
                % (WT[NC["n_tasks"]], lad, iv(last(NC["S7"])), iv(last(NC["L7"])), iv(last(NC["SA"])), iv(last(NC["LA"])), pct, brk))
    if basis in ("change", "half"):
        T_ = NC["trade"]; g3 = lambda g, k, kind="change", j=-1: [T_[g][k][kind][x][j] for x in ("est", "lo", "hi")]; lv = lambda k, j: s(T_["all"][k]["level"]["est"][j])
        slope = ("one s.d. more articulated score goes with %s s.d. of tacit value at the pretrained checkpoints and with %s at the final ones (change %s; six ladders)"
                 % (lv("slope", 0), lv("slope", -1), iv(g3("all", "slope"))))
        if basis == "change":
            return (b("c") + ", Articulated score (blue) and tacit value (purple) of every draft one checkpoint wrote for one prompt (up to six), as the change from the ladder's "
                    "pretrained checkpoint, averaged over %s tasks, %sThe %s bootstrap interval over tasks is drawn at the final step. From pretrained to final, the articulated "
                    "score changes by %s in the 7B and 8B ladders and by %s in the 32B and 70B ladders, and the tacit value by %s and %s; over the six ladders the articulated score "
                    "changes by %s, the tacit value by %s and their difference by %s. As levels against the task's human reference items, the mean draft of the six ladders goes from "
                    "%s to %s in articulated score and from %s to %s in tacit value. Among the drafts one checkpoint wrote for one prompt, %s; the draft the articulated model ranks "
                    "first, minus the mean of its drafts, changes its tacit value by %s and %s. "
                    % (WT[NC["n_tasks"]], lad, pct, iv(NC["ends"]["a small"]), iv(NC["ends"]["a large"]), iv(NC["ends"]["tau small"]), iv(NC["ends"]["tau large"]), iv(g3("all", "all_a")),
                       iv(g3("all", "all_tau")), iv(g3("all", "all_a_minus_tau")), lv("all_a", 0), lv("all_a", -1), lv("all_tau", 0), lv("all_tau", -1), slope, iv(last(NC["S7"])), iv(last(NC["L7"]))))
        return (b("c") + ", The drafts one checkpoint wrote for one prompt (up to six), ordered by the score of the articulated model: articulated score (blue) and tacit value "
                "(purple) of the upper half minus the lower half (of five drafts, the first two minus the other three), averaged over %s tasks, %sFrom pretrained to final, the "
                "tacit value of the upper half relative to the lower half changes by %s in the 7B and 8B ladders and by %s in the 32B and 70B ladders (six ladders: %s), and the "
                "articulated score by %s and %s (%s bootstrap interval over tasks). Over every draft, %s. The mean draft itself changes its articulated score by %s and its tacit "
                "value by %s from pretrained to final (six ladders). %s"
                % (WT[NC["n_tasks"]], lad, iv(g3("small", "half_tau")), iv(g3("large", "half_tau")), iv(g3("all", "half_tau")), iv(g3("small", "half_a")), iv(g3("large", "half_a")), pct,
                   slope, iv(g3("all", "all_a")), iv(g3("all", "all_tau")), brk if bands else ""))
    what = {"all": "every draft one checkpoint wrote for one prompt (up to six)", "full": "the draft the full model ranks first among those one checkpoint wrote for one prompt (up to six)",
            "rand": "one draft drawn at random from those one checkpoint wrote for one prompt (up to six)"}[basis]
    G_ = NC["group"]; ch = lambda g, q: [G_[g][q]["change"][k][-1] for k in ("est", "lo", "hi")]
    rnd = "" if basis != "rand" else " Over 200 such draws the group means vary with an s.d. of at most %.2f." % max(v for g in NC["rand_sd"].values() for q in g.values() for v in q)
    return (b("c") + ", Articulated score (blue) and tacit value (purple) of %s, as levels (zero is the mean of the task's human reference items), averaged over %s tasks, %s"
            "From pretrained to final, the articulated score changes by %s in the 7B and 8B ladders and by %s in the 32B and 70B ladders, and the tacit value by %s and %s "
            "(%s bootstrap interval over tasks).%s The text the articulated model ranks first among the same drafts, minus their mean, changes its tacit value by %s and %s.%s"
            % (what, WT[NC["n_tasks"]], lad, iv(ch("small", "a")), iv(ch("large", "a")), iv(ch("small", "tau")), iv(ch("large", "tau")), pct, rnd, iv(last(NC["S7"])), iv(last(NC["L7"])),
               (" " + brk) if bands else ""))


def caption_df(NG, tex, b, intro=None, d_text=None):
    J_, FAM, SM, LAD, EG, TW, TG = (NG[k] for k in ("J", "FAM", "SM", "LAD", "EG", "TW", "TG"))
    s, iv, pct, dash = _fmt(tex); log2 = "$\\log_2$" if tex else "log2"; pc = "\\%" if tex else "%"
    at = lambda e, q, j: [e[q]["est"][j], e[q]["lo"][j], e[q]["hi"][j]]; join = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]
    note = lambda e: (" (" + e["note"].split(";")[0] + ")") if e.get("note") else ""
    fam = "; ".join("%s%s %s to %s (%d tasks)" % (ln, note(e), e["labels"][0], e["labels"][-1], len(e["tasks"])) for ln, e in FAM.items())
    NSET = [int(n) for n in J_["f"]["positions"]]; j8 = NSET.index(8)
    caps = [v for v in LAD.values() if v["kind"] == "cap"]; effs = [v for v in LAD.values() if v["kind"] == "effort"]
    q3 = [v for v in caps if v["label"].startswith("Qwen 3")]; go = [v for v in caps if v["label"].startswith("gpt-oss")]
    hit = lambda vs: (100 * min(v["hit_limit"][-1] for v in vs), 100 * max(v["hit_limit"][-1] for v in vs))
    ol = [v for v in caps if v["label"].startswith("OLMo 3")]; assert len(q3) + len(go) + len(ol) == len(caps)
    hitp = lambda vs, nm: "%.0f%s to %.0f%s of the %s texts" % (hit(vs)[0], pc, hit(vs)[1], pc, nm)
    cap_note = ("gpt-oss at high effort, %d prompts per task" % go[0]["n_prompts"][1]) if not ol else \
        ("gpt-oss at high effort; gpt-oss and OLMo 3 Think on %d prompts per task" % go[0]["n_prompts"][1])
    assert all(v["n_prompts"][1] == go[0]["n_prompts"][1] for v in ol)
    hit_txt = (hitp(q3, "Qwen 3") + " and " + hitp(go, "gpt-oss")) if not ol else (hitp(q3, "Qwen 3") + ", " + hitp(go, "gpt-oss") + " and " + hitp(ol, "OLMo 3 Think"))
    tokr = lambda vs, j: (min(v["tokens"][j] for v in vs), max(v["tokens"][j] for v in vs))
    assert all(sum(v["empty_answers"]) == 0 for v in LAD.values())
    eff_txt = join(["%s (%s to %s, %d prompts per task)" % (v["label"], v["levels"][0], v["levels"][-1], v["n_prompts"][1]) for v in effs])
    eo, ec = EG["open"], EG["closed"]; q3o = J_["e_caps"]["mean"]["qwen3_from_off"]
    op = [e for e in TW.values() if e["group"] == "open"]; cl = [TW[w] for w in J_["f"]["order_closed"]]
    npc = [min(e["n_prompts"][0] for e in cl), max(e["n_prompts"][1] for e in cl)]
    RC = NG.get("RC"); s3 = (lambda v: "$%+.3f$" % v) if tex else (lambda v: "%+.3f" % v); iv3 = lambda e: "%s (%s to %s)" % (s3(e[0]), s3(e[1]), s3(e[2]))
    if RC:
        ma = RC["mean"]["all"]; mo = RC["mean"]["open"]; mc = RC["mean"]["closed"]; g3 = lambda e, q: [e[q][k][-1] for k in ("est", "lo", "hi")]; nm_ = len(ma["models"]); PM = RC["per_model"]
        assert ma["grid"] == [128, 256, 512, 1024, 2048] and ma["n_models_at"][:4] == [nm_] * 4 and len(mc["models"]) == 2
        assert all(x.startswith("Qwen 3") for x in RC["not_reaching_2048"]) and len(RC["not_reaching_2048"]) == 3 and ma["n_models_at"][4] == nm_ - 3
        ts = sorted(v["per_doubling"]["tau"] for v in PM.values()); assert ts[-1] < .0005              # the source stores the slopes to three places
        left_txt = ""
        if STYLE["e_left"]:
            ml = ma["left"]; gl = lambda q, j: [ml[q][k][j] for k in ("est", "lo", "hi")]; fl = ml["from_lowest_to_128"]; assert ml["grid"] == [32, 64] and len(ml["models"]) == 2
            who = join(ml["labels"]); rng_ = "%.0f to %.0f" % (min(x for v in ml["levels_below_128"] for x in v), max(x for v in ml["levels_below_128"] for x in v))
            left_txt = ("Below 128 tokens only %s have levels (low and medium effort, %s tokens). " % (who, rng_)) + (
                ("The thin continuation of the thick lines with open diamonds is the mean of these two models at 32 and 64 tokens (articulated score %s and %s, tacit value %s and "
                 "%s, against their value at 128 tokens). " % (iv(gl("a", 0)), iv(gl("a", 1)), iv(gl("tau", 0)), iv(gl("tau", 1)))) if STYLE["e_left"] == "extend" else
                ("These levels lie left of the x axis and only place the two lines at 128 tokens; from their lowest level to 128 tokens the two models change the articulated "
                 "score by %s and the tacit value by %s. " % (iv(gl("a", 0) if False else [fl["a"][k][0] for k in ("est", "lo", "hi")]), iv([fl["tau"][k][0] for k in ("est", "lo", "hi")]))))
        e_thick = ("Thick lines: the mean over all %s models (thin light lines: open weights; thin dark lines: the two closed-weight models) at 128, 256, 512, 1,024 and 2,048 "
                   "tokens, every model read off its line at that count (gpt-oss: the mean of its two lines). The three Qwen 3 models stop below 2,048 tokens; there the mean "
                   "adds to its value at 1,024 tokens the mean change of the other %s models. At 2,048 tokens the articulated score has changed by %s and the tacit value by %s "
                   "(difference %s). Per doubling of reasoning tokens, fitted over all levels of a model, the %s models change the articulated score by %s and the tacit value by "
                   "%s: the %s open-weight models by %s and %s, the two closed-weight models by %s and %s. The articulated slope is above zero in %s of the %s models; the tacit "
                   "slope of every model lies between %s and %s per doubling. %s"
                   % (WT[nm_], WT[ma["n_models_at"][4]], iv(g3(ma, "a")), iv(g3(ma, "tau")), iv(g3(ma, "a_minus_tau")), WT[nm_], iv3(ma["per_doubling"]["a"]), iv3(ma["per_doubling"]["tau"]),
                      WT[len(mo["models"])], iv3(mo["per_doubling"]["a"]), iv3(mo["per_doubling"]["tau"]), iv3(mc["per_doubling"]["a"]), iv3(mc["per_doubling"]["tau"]),
                      WT[RC["n_models_slope_positive"]["a"]], WT[nm_], s3(ts[0]), s3(ts[-1]) if abs(ts[-1]) >= .0005 else "0.000", left_txt))
    else:
        e_thick = ("Thick lines: per task the mean of the models' slopes per doubling of reasoning tokens (gpt-oss: the mean of its two lines), drawn over the models' mean span. "
                   "Over %.1f doublings (%.0f to %s tokens) the %s open-weight models change the articulated score by %s and the tacit value by %s; over %.1f doublings (%.0f to %s "
                   "tokens) the two closed-weight models change them by %s and %s. "
                   % (eo["span"], eo["x0"], "{:,.0f}".format(eo["x1"]), WT[len(eo["models"])], iv(eo["a"]["end"]), iv(eo["tau"]["end"]), ec["span"], ec["x0"], "{:,.0f}".format(ec["x1"]),
                      iv(ec["a"]["end"]), iv(ec["tau"]["end"])))
    pend = [n for n, ok in (("OLMo 3", "OLMo 3" in FAM),) if not ok]
    pend_txt = (" Not drawn because their scoring is unfinished: %s." % join(pend)) if pend else ""
    return ((intro if intro is not None else
             b("d" + dash + "f") + ", Three ways of scaling the generator on %d tasks, as the change from the smallest model of a family (d), from a model's lowest reasoning level "
            "(e) or from a single draft (f). Thin lines are single models or families, each the mean over its tasks; thick lines with diamonds are means over models (per task "
            "the mean over the models that cover it), with a %s bootstrap interval over tasks at the end. e and f share one scale. " % (len(J_["tasks"]), pct))
            + (d_text if d_text is not None else
               b("d") + ", Thin lines: %s, each model minus the family's smallest on the same task. Thick lines: per task the mean of the families' slopes on %s parameters, drawn "
            "over their mean span of %.1f doublings (%.1fB to %.0fB), on %d tasks: the articulated score changes by %s and the tacit value by %s. "
            % (fam, log2, SM["span"], SM["x0"], SM["x1"], len(SM["tasks"]), iv(SM["a"]["end"]), iv(SM["tau"]["end"])))
            + b("e") + ", Every reasoning level of a model, placed at the mean number of reasoning tokens its texts used and drawn as the change from %s on "
            "the same prompt%s. %s reasoned under caps of 128, 512, 2,048 and 8,192 tokens (%s): reasoning that reached the cap was closed there and the "
            "answer was then written under the task's usual length limit, so no answer was cut by a cap; %s "
            "reached the 8,192 cap. %s were set to effort levels with no cap (Sol and Astra through Codex). %sWith thinking switched off as the reference, the three Qwen 3 "
            "models at the 8,192 cap change by %s and %s. "
            % ("128 reasoning tokens" if RC else "the model's lowest level", (" (a line without a level at 128 tokens is read off there, linear in %s tokens)" % log2) if RC else "",
               join([v["label"] for v in caps]), cap_note, hit_txt, eff_txt, e_thick, iv(at(q3o, "a", -1)), iv(at(q3o, "tau", -1)))
            + b("f") + ", Teams under three protocols (independent drafts then aggregation; drafts revised against each other then aggregation; orchestrator and workers), the "
            "team's final text minus a single draft, paired by prompt and averaged over the protocols run at that size; one agent is one draft and one rewrite. Open-weight "
            "writers: %s; closed-weight writers: %s (up to 8 agents, %d to %d prompts per task). Thick lines: per task the mean over the writers that cover it (open weights %d "
            "tasks, closed weights %d). At 8 agents the closed-weight writers change the articulated score by %s and the tacit value by %s, and the open-weight writers by %s "
            "and %s (at 16 agents %s and %s).%s"
            % (join(["%s (up to %d prompts per task)" % (e["label"], e["n_prompts"][1]) for e in op]), join([e["label"] for e in cl]), npc[0], npc[1], len(TG["open"]["tasks"]),
               len(TG["closed"]["tasks"]), iv(at(TG["closed"], "a", j8)), iv(at(TG["closed"], "tau", j8)), iv(at(TG["open"], "a", j8)), iv(at(TG["open"], "tau", j8)),
               iv(at(TG["open"], "a", -1)), iv(at(TG["open"], "tau", -1)), pend_txt))


def caption_tail(tex):
    s, iv, pct, dash = _fmt(tex)
    return ("All values are in s.d. of each task's human reference items. In b" + dash + "f blue lines are the articulated score and purple lines the tacit value; light lines are "
            "open-weight models and dark lines closed-weight models, and dashed lines the smallest tier (open weights: 8B parameters or fewer; closed weights: a vendor's "
            "smallest model). The ink line at zero means that the pick gives up no tacit value (a), that the pick equals the mean of the texts it was picked from (b, c) or "
            "that nothing changes (d" + dash + "f). Intervals are %s bootstrap intervals over tasks." % pct)
