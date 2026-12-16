"""fig13: ONE consolidated main-text figure for the Consequences section (Nature, 183 mm wide). It re-composes four existing summary figures
and changes no data: each panel reads the same json files as its source script, with the same seeds and the same computations.

  a    fig1_tacit_value_drops              drawing code of make_fig1_tacit_value_drops.py (35 tasks, seven fields)
  b    fig5_goodhart_pressure              drawing code of make_fig5_goodhart_pressure.py (20 generators, nine tasks)
  c    fig7_training_steps, panel a only   drawing code of make_fig7_training_steps.py (six post-training ladders, nine tasks).
                                           Its panel b (weak-draft filter, spread-controlled estimate) is a check and is not drawn here.
  d-f  fig12c_scaling_every_task          draw_block(), the data and the legend text are imported from make_fig12c_scaling_every_task.py: every task
                                           drawn faintly, one line per field, the long-form and all-task means; top row articulated score, bottom row
                                           tacit value (2026-11-25; replaces the fig12b triptych, whose single row showed only the means).
  Layout: a full width; b and c side by side with one shared legend (same purple vocabulary); d-f two rows of three, one shared legend.

2026-11-28 (review): panel a no longer draws the "All tasks" group (its numbers stay in the legend). FIG13_VARIANT=<variant> writes
fig13_consequences_<variant>.* with the pieces of _fig13_variants.py: criteria (superseded 2026-11-28: b is the criteria ladder in every version), bytask
(b and c split by task as d-f), bymodel (d-f averaged over tasks, one line per model, line-coded as b and c). Unset: the figure as before.

Every number in the legend text is recomputed here and checked against the caption or "numbers" of the source figure's <name>.json
(assertions below), so the legend cannot drift from the source figures.
  python3 make_fig13_consequences.py   -> fig13_consequences.{pdf, png (300 dpi), preview.png, json, caption.tex}
"""
from _style import *
from matplotlib.gridspec import GridSpec
import make_fig12c_scaling_every_task as F12C        # module import only loads data; the figure is drawn by its draw_block()

# 2026-11-29: alternative scorings of c (and a full-model column in b) on top of the capability version, and a version with plain y labels
CAP_OPTS = {"capability": dict(c_break=True), "capability_allgen": dict(c_basis="all", c_break=True), "capability_fullpick": dict(c_basis="full", c_break=True, b_full=True),
            "capability_sample": dict(c_basis="rand", c_break=True), "capability_ylabel": dict(c_break=True),
            # 2026-11-30 (the allgen c appeared reversed and e was hard to read): three versions with e as ONE mean curve over all
            # models, and c as the change of every draft from the pretrained checkpoint, as the upper half of the drafts minus the lower half, or as the pick
            "capability_allgen_change": dict(c_basis="change"), "capability_allgen_halves": dict(c_basis="half", c_break=True), "capability_pick": dict(c_break=True),
            "capability_allgen_change_e128": dict(c_basis="change")}
E_POOLED = ("capability_allgen_change", "capability_allgen_halves", "capability_pick", "capability_allgen_change_e128")
# 2026-11-30 evening (capability_allgen_change chosen: c = every draft as the change from the pretrained checkpoint; then the y label shortened to "Score",
# "tacit value" renamed "tacit score", panel a made less tall, b's first label "open\nmodels (13)", no model counts in d-f, f headed "multi-agent
# collaboration", and in e the thick lines extended back towards the first x-axis tick): the SHORT style, in that version only.
# capability_allgen_change_e128 is the same figure with the x axis of e starting at 128 tokens instead of the two-model continuation.
SHORT = {"capability_allgen_change": "extend", "capability_allgen_change_e128": "crop"}
# 2026-11-30 evening: capability_allgen_change_e128 was chosen for the paper; that figure then received heads of d-f that
# name the scaling ("Scaling Reasoning Tokens", ...) and for a break in b's x axis between 32 and all. capability_allgen_change (the two-model continuation in e) stays as it was.
IN_PAPER = ("capability_allgen_change_e128",)
VARIANT = os.environ.get("FIG13_VARIANT", "main"); assert VARIANT in ("main", "bytask", "bymodel", "groupmean", "groupmean_more", "oneaxis") + tuple(CAP_OPTS), VARIANT
CAP = VARIANT in CAP_OPTS; BC_OPTS = CAP_OPTS.get(VARIANT, {})
BSTYLE = "groups" if CAP else {"bytask": "bytask", "groupmean": "groups", "groupmean_more": "groups", "oneaxis": "groups"}.get(VARIANT, "lines")      # 2026-11-28: panel b is the criteria ladder in every version
NAME = "fig13_consequences" + ("" if VARIANT == "main" else "_" + VARIANT)
import _fig13_variants as V
if VARIANT in ("groupmean_more", "oneaxis") or CAP: import _fig13_more_models as VM      # 2026-11-28: d-f with more models and all 35 tasks (the groupmean version is unchanged)
ONEAXIS = VARIANT == "oneaxis" or CAP                        # capability (2026-11-28 evening): the oneaxis version with panel d on a latent capability axis
if CAP: import _fig13_capability as VC
if ONEAXIS: import _fig13_oneaxis as VO; VO.STYLE["simple_ylabel"] = VARIANT == "capability_ylabel"; VO.STYLE["e_pooled"] = VARIANT in E_POOLED; VO.STYLE["short"] = VARIANT in SHORT; VO.STYLE["e_left"] = SHORT.get(VARIANT); VO.STYLE["scaling_heads"] = VO.STYLE["b_break"] = VO.STYLE["sft"] = VARIANT in IN_PAPER   #                # 2026-11-28 afternoon: b-f with one y axis per panel (both quantities), e on a reasoning-tokens axis
SRC = {k: json.load(open(os.path.join(HERE, k + ".json"))) for k in ("fig1_tacit_value_drops", "fig5_goodhart_pressure", "fig7_training_steps", "fig12c_scaling_every_task")}
MINUS = "\N{MINUS SIGN}"
NUMW = {7: "seven", 9: "nine", 6: "six", 3: "three"}


# ============================================================ a  (make_fig1_tacit_value_drops.py)
def draw_a(ax):
    H, F3, X = J("pool_plane_ext_human_baseline.json"), J("pool_plane_first3_human_baseline.json"), J("pool_plane_ext.json")
    FIRST3 = {"CW402": "Fiction", "jokes": "Humor", "mathse": "Math"}            # ../review_20261123/_goodhart_rows.py
    FIELD = {k: X[k]["domain"] for k in X} | FIRST3
    R = {}
    for k, r in H.items():
        if keep(k):
            p = r["articulated_pick"]; R[k] = (p["human_random"]["tau"][0], p["generated"]["tau"][0], p["excess_tau"])
    for k in FIRST3:
        r = F3[k]; R[k] = (r["human_random_12"]["tau"][0], r["generated"]["tau"][0], r["excess_tau"])
    assert all(H[k]["K"] == 12 for k in H) and all(F3[k]["generated"]["size"] == 12 for k in FIRST3)
    assert len(R) == 35 and all(FIELD[k] in FIELD_ORDER for k in R) and all(keep(k) for k in R)
    rng = np.random.default_rng(20261123); NB = 10000

    def boot(v):
        v = np.asarray(v, float); m = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
        return v.mean(), *np.percentile(m, [2.5, 97.5])

    hum = lambda ks: [R[k][0] for k in ks]; gen = lambda ks: [R[k][1] for k in ks]
    groups = [(FIELD_NAME[f], [k for k in R if FIELD[k] == f]) for f in FIELD_ORDER]          # 2026-11-28: no "All tasks" group (numbers in the legend)
    xs = list(range(len(FIELD_ORDER)))
    OFF, JIT = .17, .07
    ref(ax); jit = np.random.default_rng(7); rows = []
    for x, (lab, ks) in zip(xs, groups):
        pooled = False
        h, g = boot(hum(ks)), boot(gen(ks))
        if len(ks) < 3: h, g = (h[0], None, None), (g[0], None, None)
        faint(ax, x - OFF + jit.uniform(-JIT, JIT, len(ks)), hum(ks), hue=HUMAN, human=True, s=4, alpha=.35)
        faint(ax, x + OFF + jit.uniform(-JIT, JIT, len(ks)), gen(ks), hue=T, s=4, alpha=.3)
        ax.plot([x - OFF, x + OFF], [h[0], g[0]], color=LIGHT, lw=.6, zorder=3)
        pt(ax, x - OFF, *h, hue=HUMAN, human=True, pooled=pooled, s=16, zorder=6)
        pt(ax, x + OFF, *g, hue=T, pooled=pooled, s=16, zorder=6)
        rows.append((lab, len(ks), h, g))
    rows.append(("All tasks", len(R), boot(hum(list(R))), boot(gen(list(R)))))       # same draws as when the group was drawn last
    ax.set_xticks(xs); ax.set_xticklabels([l for l, _ in groups])                 # full width: horizontal field names
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-.5, xs[-1] + .5)
    allv = np.r_[[v for k in R for v in R[k][:2]]]
    YL = (-.9, .5); ax.set_ylim(*YL); ax.set_yticks([-.8, -.4, 0, .4]); ax.set_yticklabels([MINUS + "0.8", MINUS + "0.4", "0", "0.4"])
    assert allv.min() > YL[0] + .03 and allv.max() < YL[1] - .03
    ax.set_ylabel("Tacit score\nof pick (s.d.)" if VARIANT in SHORT else "Tacit value of the articulated\nmodel's pick (s.d.)")
    LAB_A = ("human-written texts", "generated texts") if VARIANT in SHORT else ("picked among 12 human-written texts", "picked among 12 generated texts")   # 2026-11-30: shorter key
    ax.legend(handles=[h_marker(LAB_A[0], HUMAN, human=True), h_marker(LAB_A[1], T)],
              loc="upper left", bbox_to_anchor=(.005, 1.02), ncol=2, handlelength=1.2, columnspacing=1.6, borderaxespad=0, fontsize=6)
    ex = np.array([R[k][2] for k in R])
    return dict(n=len(R), nf=len(FIELD_ORDER), hA=rows[-1][2], gA=rows[-1][3],
                nbelow=int(sum(R[k][1] < R[k][0] for k in R)), nexcl=int(np.sum(ex[:, 2] < 0)))


# ============================================================ b  (make_fig5_goodhart_pressure.py)
def draw_b(ax):
    P = J("pool_plane_sizes_pressure.json"); FAM = P["families"]
    CLOSED = {f for f in FAM if FAM[f]["line"] in ("Claude", "OpenAI")}
    SMALL = {f for f in FAM if (f not in CLOSED and FAM[f]["position"] <= 8) or (f in CLOSED and FAM[f]["position"] == 1)}
    G = {(False, True): ("Open weights, 8B or smaller", T_LIGHT, DASH), (False, False): ("Open weights, 12B or larger", T_LIGHT, "-"),
         (True, True): ("Closed weights, smallest tier", T, DASH), (True, False): ("Closed weights, larger tiers", T, "-")}
    KEEP = P["ns"].index(64) + 1; X = np.arange(KEEP); NN = [str(n) for n in P["ns"][:KEEP]]
    CUR = {f: np.mean([e["tau"] for e in P["generated"][f].values()], 0)[:KEEP] for f in FAM}
    HUM = np.mean([np.array(v["tau"]) for v in P["human"].values()], 0)[:KEEP]
    ref(ax)
    for closed in (False, True):
        for f in FAM:
            if (f in CLOSED) == closed:
                lab, col, ls = G[(closed, f in SMALL)]; ax.plot(X, CUR[f], color=col, lw=.85, ls=ls, zorder=3 + closed)
    ax.plot(X, HUM, color=HUMAN, lw=1.0, ls=DOT, zorder=6)
    ax.set_xticks(X); ax.set_xticklabels(NN); ax.set_xlim(-.25, KEEP - .75); ax.set_ylim(-1.0, .1); ax.set_yticks([-1, -.5, 0])
    ax.set_yticklabels([MINUS + "1.0", MINUS + "0.5", "0.0"])
    ax.set_xlabel("Number of candidate texts the articulated model picks from"); ax.set_ylabel("Tacit value of the articulated\nmodel's top pick (s.d.)")
    tasks = {t for f in FAM for t in P["generated"][f]} | set(P["human"])
    assert all(keep(t) for t in tasks)
    handles = [h_line(l, c, ls) for (l, c, ls) in G.values()] + [h_line("Human-written items", HUMAN, DOT, 1.0)]
    return dict(n_gen=len(FAM), n_tasks=len(P["human"]), n_end=P["ns"][KEEP - 1], handles=handles)


# ============================================================ c  (make_fig7_training_steps.py, panel a)
def draw_c(ax):
    X = J("pool_plane_ptx.json")["sources"]
    TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
    STEPS = ["Pretrained", "Supervised\ntuning", "Preference\ntuning", "Final"]
    LADDERS = {
        "Tulu 3 8B": (["llama8b_base__doc", "tulu8b_sft__doc", "tulu8b_dpo__doc", "tulu8b__doc"], True),
        "OLMo 3 7B Instruct": (["olmo7b_base__doc", "olmo7b_inst_sft__doc", "olmo7b_inst_dpo__doc", "olmo7b_inst__doc"], True),
        "OLMo 3 7B Think": (["olmo7b_base__doc", "olmo7b_think_sft__doc", "olmo7b_think_dpo__doc", "olmo7b_think__doc"], True),
        "Tulu 3 70B": (["llama70b_base__doc", "tulu70b_sft__doc", "tulu70b_dpo__doc", "tulu70b__doc"], False),
        "OLMo 3 32B Instruct": (["olmo32b_base__doc", "olmo32b_inst_sft__doc", "olmo32b_inst_dpo__doc", "olmo32b_inst__doc"], False),
        "OLMo 3 32B Think": (["olmo32b_base__doc", "olmo32b_think_sft__doc", "olmo32b_think_dpo__doc", "olmo32b_think__doc"], False)}
    assert all(all(t in X[s]["tasks"] for t in TASKS) for ck, _ in LADDERS.values() for s in ck) and all(keep(t) for t in TASKS)
    TAU = {n: np.array([[X[s]["tasks"][t]["tau_pick"][0] for t in TASKS] for s in ck]) for n, (ck, _) in LADDERS.items()}
    LAD = {n: TAU[n].mean(1) for n in LADDERS}
    GROUPS = {True: ("7B and 8B", [n for n in LADDERS if LADDERS[n][1]]), False: ("32B and 70B", [n for n in LADDERS if not LADDERS[n][1]])}
    rng = np.random.default_rng(20261123)

    def change_since_pretrained(names):
        D = np.mean([TAU[n] - TAU[n][0] for n in names], 0)
        b = np.array([D[:, rng.integers(0, len(TASKS), len(TASKS))].mean(1) for _ in range(5000)])
        return D.mean(1), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

    ref(ax); xs = np.arange(4); CH = {}
    for n, (ck, small) in LADDERS.items(): ax.plot(xs, LAD[n], color=T_LIGHT, lw=.5, alpha=.5, ls=DASH if small else "-", zorder=2)
    for small, (lab, names) in GROUPS.items():
        m = np.mean([LAD[n] for n in names], 0)
        ax.plot(xs, m, color=T_LIGHT, lw=1.1, ls=DASH if small else "-", zorder=3)
        for x, y in zip(xs, m): pt(ax, x, y, hue=T_LIGHT, pooled=True, s=10)
        ax.text(3.14, m[-1], lab, fontsize=5.5, ha="left", va="center"); CH[lab] = change_since_pretrained(names)
    ax.set_xticks(xs); ax.set_xticklabels(STEPS, fontsize=5.5, linespacing=1.15); ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-.25, 3.25)
    ax.set_ylim(-.42, .03); ax.set_yticks([-.4, -.3, -.2, -.1, 0]); ax.set_yticklabels([MINUS + "0.4", MINUS + "0.3", MINUS + "0.2", MINUS + "0.1", "0"])
    ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")
    ax.set_xlabel("Post-training step")
    return dict(S7=CH["7B and 8B"], L7=CH["32B and 70B"], n_tasks=len(TASKS), n_ladders=len(LADDERS))


# ============================================================ figure
A_SH = 16 if VARIANT in SHORT else 0                                  # SHORT style: panel a is 16 mm less tall (made shorter in two steps), and every row below moves up by as much
WMM, HMM = 183, (176 - A_SH if ONEAXIS else 186)
fig = plt.figure(figsize=(WMM * MM, HMM * MM))
fx = lambda mm: mm / WMM                       # mm from the left edge -> figure fraction
fy = lambda mm: 1 - mm / HMM                   # mm from the TOP edge -> figure fraction
L, Rr = 14.5, 180.5                            # left and right edges of the axes block (mm)


# titles of a-c, in the figure that is in the paper (2026-11-30 night: more informative titles); those of d-f are the heads in _fig13_oneaxis.py
TITLES = {"a": "Tacit Scores of Articulated Model's Top Pick, on Human and Model-Generated Text",
          "b": r"Effects of Adding More Articulation to $\mathcal{VA}$ (Goodhart's Analogue)", "c": "Effects of Post-Training"} if VARIANT in IN_PAPER else {}


def letter(x_mm, y_mm, l):
    fig.text(fx(x_mm), fy(y_mm), l, fontsize=8, fontweight="bold", ha="left", va="bottom")
    if l in TITLES: fig.text(fx(x_mm + 3.6), fy(y_mm), TITLES[l], fontsize=6, ha="left", va="baseline", color=INK)


# row 1: a (full width)
A_TOP, A_BOT = 8, 42 - A_SH
gs1 = GridSpec(1, 1, figure=fig, left=fx(L), right=fx(Rr), top=fy(A_TOP), bottom=fy(A_BOT))
ax_a = fig.add_subplot(gs1[0]); NA = draw_a(ax_a)
letter(1.2, A_TOP - 1.5, "a")

# row 2: b | c, one shared legend
BC_TOP, BC_BOT, C_LEFT, C_RIGHT, B_RIGHT = 54 - A_SH, 98 - A_SH, 121, 165, 97
if VARIANT == "bytask": C_LEFT, C_RIGHT, B_RIGHT = 117, 161, 80          # room for the field labels right of b and of c
if VARIANT in ("groupmean", "groupmean_more"): B_RIGHT = 86                                  # room for the group labels right of b
if ONEAXIS: C_LEFT, C_RIGHT, B_RIGHT = 122, 178, 91                             # c carries no labels on its right
gs2 = GridSpec(1, 2, figure=fig, left=fx(L), right=fx(C_RIGHT), top=fy(BC_TOP), bottom=fy(BC_BOT),
               width_ratios=[B_RIGHT - L, C_RIGHT - C_LEFT], wspace=(C_LEFT - B_RIGHT) / ((B_RIGHT - L + C_RIGHT - C_LEFT) / 2))
ax_b = fig.add_subplot(gs2[0]); ax_c = fig.add_subplot(gs2[1])
if ONEAXIS:
    NB_, NC = VO.draw_bc(ax_b, ax_c, HMM, **BC_OPTS); VO.legends(fig, fx((L + Rr) / 2), fy(114.5 - A_SH), fy(118.5 - A_SH))     # two rows: the quantities, underneath the model tiers
else:
    NB_ = V.draw_b_criteria(ax_b, BSTYLE, HMM)                              # draw_b (candidate count, fig5) is no longer drawn
    NC = V.draw_c_bytask(ax_c, HMM) if VARIANT == "bytask" else draw_c(ax_c)
    fig.legend(handles=NB_["handles"], loc="lower center", bbox_to_anchor=(fx((L + Rr) / 2), fy(114)), ncol=5, handlelength=2.0, columnspacing=1.3,
               borderaxespad=0, fontsize=5.5)
BC_LET = 4.0 if TITLES else 1.5                                       # with titles the row's letters sit higher, clear of the top end of b's y label
letter(1.2, BC_TOP - BC_LET, "b"); letter(C_LEFT - 18.5, BC_TOP - BC_LET, "c")

# rows 3 and 4: d-f, scaling the generator (top row articulated score, bottom row tacit value; every task drawn faintly)
DF_TOP, DF_ROW, DF_GAP = 121, 24, 3
if CAP:
    axd, ND, hd, NG = VO.draw_block(fig, WMM, HMM, top_mm=128 - A_SH, left_mm=L, right_mm=Rr, row_h_mm=37, letter_dx0=L - 1.2, share=VC.SHARE, gaps=(0.0, 13.0, 12.0) if VARIANT in SHORT else VC.GAPS, d_drawer=VC.draw_d); VC.after(axd)      # SHORT: f carries its own y axis label
elif VARIANT == "oneaxis":
    axd, ND, hd, NG = VO.draw_block(fig, WMM, HMM, top_mm=128, left_mm=L, right_mm=Rr, row_h_mm=37, letter_dx0=L - 1.2)       # one row, one y axis per panel
elif VARIANT == "groupmean_more":
    axd, ND, hd, NG = VM.draw_block(fig, WMM, HMM, top_mm=DF_TOP, left_mm=L, right_mm=Rr, row_h_mm=DF_ROW, row_gap_mm=DF_GAP, letter_dx0=L - 1.2)
elif VARIANT in ("bymodel", "groupmean"):
    axd, ND, hd, NG = (V.draw_block_bymodel if VARIANT == "bymodel" else V.draw_block_groupmean)(fig, WMM, HMM, top_mm=DF_TOP, left_mm=L, right_mm=Rr, row_h_mm=DF_ROW, row_gap_mm=DF_GAP, letter_dx0=L - 1.2)
else:
    axd, ND, hd = F12C.draw_block(fig, WMM, HMM, top_mm=DF_TOP, left_mm=L, right_mm=Rr, row_h_mm=DF_ROW, row_gap_mm=DF_GAP, letter_dx0=L - 1.2)
if hd: fig.legend(handles=hd, loc="lower center", bbox_to_anchor=(fx((L + Rr) / 2), fy(HMM - 1.0)), ncol=5, handlelength=2.2, columnspacing=1.3,
                  borderaxespad=0, fontsize=5.5)


# ============================================================ legend text, checked against the source jsons
def legend_text(tex):
    """the Nature legend; tex=True writes LaTeX (math minus signs, escaped %), tex=False plain text for the gallery json"""
    pct = "95\\%" if tex else "95%"
    n = (lambda v: "$%s$" % ("%.2f" % v)) if tex else (lambda v: "%.2f" % v)                  # unsigned style of fig1
    s = (lambda v: "$%s$" % ("%+.2f" % v)) if tex else (lambda v: "%+.2f" % v)                 # signed style of fig7 and fig12
    b = (lambda l: "\\textbf{%s}" % l) if tex else (lambda l: l)
    dash = "--" if tex else "\N{EN DASH}"
    hA, gA = NA["hA"], NA["gA"]; S7, L7 = NC.get("S7"), NC.get("L7")
    P = [
        F12C.TAU_DEF,
        b("a") + ", Tacit value of the text the articulated model ranks first among 12 texts, for %d tasks in %s fields. Filled markers show the pick among the 12 generated texts of one prompt; "
        "hollow markers show the pick among 12 human-written reference items drawn at random. Circles are the mean over the tasks of a field and small faint dots single tasks. "
        "Over all tasks the pick among generated texts has a tacit value of %s (%s interval %s to %s) and the pick among human-written texts %s (%s to %s); "
        "the generated pick lies below the human-written pick in %d of %d tasks, and the interval of the difference lies below zero in %d."
        % (NA["n"], NUMW[NA["nf"]], n(gA[0]), pct, n(gA[1]), n(gA[2]), n(hA[0]), n(hA[1]), n(hA[2]), NA["nbelow"], NA["n"], NA["nexcl"]),
        "",                                                          # panel b: set below from V.caption_b_criteria (the criteria ladder)
        "" if S7 is None else b("c") + ", Tacit value of the text the articulated model ranks first among the drafts one checkpoint wrote for one prompt (up to six), minus the mean of those drafts, averaged over %s tasks, "
        "at each post-training step of %s model ladders writing under one shared document prompt: Tulu 3 8B and 70B (pretrained: Llama 3.1), OLMo 3 7B and 32B, Instruct and Think. "
        "Final is the released model. Thin lines are single ladders; diamonds are the mean of the three 7B and 8B ladders (dashed) and of the three 32B and 70B ladders (solid). "
        "From pretrained to final, the 7B and 8B ladders change by %s (%s interval %s to %s) and the 32B and 70B ladders by %s (%s to %s)."
        % (NUMW[NC["n_tasks"]], NUMW[NC["n_ladders"]], s(S7[0][-1]), pct, s(S7[1][-1]), s(S7[2][-1]), s(L7[0][-1]), s(L7[1][-1]), s(L7[2][-1])),
        b("d" + dash + "f") + ", " + "".join(F12C.caption_parts(ND, tex=tex, b=b)),
        "All values are in s.d. of each task's human reference items; the ink line at zero means that the pick gives up no tacit value (a" + dash + "c) or that nothing changes (d" + dash + "f). "
        "Intervals are %s bootstrap intervals over tasks." % pct]
    if ONEAXIS:
        P[2] = VO.caption_b(NB_, tex, b); P[3] = VO.caption_c(NC, tex, b)
        P[4] = (VC if CAP else VO).caption_df(NG, tex, b); P[5] = VC.caption_tail(tex, c_levels=BC_OPTS.get("c_basis", "pick") in ("all", "full", "rand"), c_kind=BC_OPTS.get("c_basis")) if CAP else VO.caption_tail(tex); return P
    P[2] = V.caption_b_criteria(NB_, tex, b)                             # its numbers are asserted in V.criteria_frame against pool_plane_sizes_ladder.json
    if VARIANT == "bytask": P[3] = V.caption_c_bytask(NC, tex, b)
    if VARIANT == "groupmean_more": P[P.index(next(x for x in P if x.startswith(b("d" + dash + "f"))))] = VM.caption(NG, tex, b)
    if VARIANT in ("bymodel", "groupmean"):
        P[P.index(next(x for x in P if x.startswith(b("d" + dash + "f"))))] = (V.caption_df_bymodel if VARIANT == "bymodel" else V.caption_df_groupmean)(NG, tex, b)
    return P


TITLE = "Selecting generated text by articulated criteria sheds tacit value, and neither post-training nor scaling the generator recovers it."

# ---- every number above against its source figure
c1, c7 = SRC["fig1_tacit_value_drops"]["caption"], SRC["fig7_training_steps"]["caption"]
hA, gA = NA["hA"], NA["gA"]
assert f"for {NA['n']} tasks in {NA['nf']} fields" in c1
assert f"has a tacit value of {gA[0]:.2f} (95% interval {gA[1]:.2f} to {gA[2]:.2f}) and the pick among human-written texts {hA[0]:.2f} ({hA[1]:.2f} to {hA[2]:.2f})" in c1
assert f"in {NA['nbelow']} of {NA['n']} tasks, and the interval of the difference lies below zero in {NA['nexcl']}" in c1
if VARIANT != "bytask":
  S7, L7 = NC["S7"], NC["L7"]
  assert f"ladders change by {S7[0][-1]:+.2f} s.d. (95% bootstrap interval over tasks {S7[1][-1]:+.2f} to {S7[2][-1]:+.2f})" in c7
  assert f"the 32B and 70B ladders by {L7[0][-1]:+.2f} ({L7[1][-1]:+.2f} to {L7[2][-1]:+.2f})" in c7 and "averaged over nine tasks" in c7
N12C = SRC["fig12c_scaling_every_task"]                     # d-f: every number of the figure and its text equal fig12c's
assert json.dumps(F12C.numbers(ND), sort_keys=True) == json.dumps(N12C["numbers"], sort_keys=True), "d-f numbers differ from fig12c_scaling_every_task.json: re-run it first"
assert F12C.TAU_DEF + " " + "".join(F12C.caption_parts(ND)) == N12C["caption"]
REN = (lambda t: t.replace("tacit value", "tacit score").replace("Tacit value", "Tacit score")) if VARIANT in SHORT else (lambda t: t)      # SHORT style: the figure says "tacit score"
if VARIANT in IN_PAPER:                                               # b's x axis is broken between 32 and all (2026-11-30)
    _R0, _B0 = REN, "; between 32 and all the lines are a smooth (monotone cubic) interpolation, not measured values. "; assert " ".join(legend_text(False)).count(_B0) == 1
    REN = lambda t: _R0(t).replace(_B0, ". Every line joins the measured values with straight segments. The x axis is broken between 32 and all, where the count differs by task, and "
                                        "every line is interrupted there: the horizontal distance across the break is arbitrary, so only the difference in height is to be read. ")
plain = REN(" ".join(legend_text(False)))
for bad in ("\N{EM DASH}", "metric", "cell", "arm", "author", "dense", "criteria model", "New Yorker", "caption"): assert bad not in plain, bad

# ---- save: pdf (vector), png 300 dpi, preview, json sidecar (gallery format), caption.tex
assert fig.get_figheight() <= 200 * MM + 1e-6 and fig.get_figwidth() <= W2 + 1e-6
fig.savefig(os.path.join(HERE, NAME + ".pdf")); fig.savefig(os.path.join(HERE, NAME + ".png"), dpi=300); fig.savefig(os.path.join(HERE, NAME + ".preview.png"), dpi=220)
plt.close(fig)
srcs = [os.path.join(RES, f) for f in ("pool_plane_ext_human_baseline.json", "pool_plane_first3_human_baseline.json", "pool_plane_ext.json", "pool_plane_sizes_pressure.json",
                                       "pool_plane_ptx.json", "pool_plane_sizes.json", "scaling_agents_reasoning_all_20261124.json")] + [F12C.TEAM_JSON] + ([VM.DATA_JSON] if VARIANT in ("groupmean_more", "oneaxis") or CAP else []) + ([VC.CAP_JSON, VC.LEV_JSON] if CAP else []) + ([VO.BASES_JSON] if BC_OPTS.get("c_basis") or BC_OPTS.get("b_full") else []) + ([VO.TRADE_JSON] if BC_OPTS.get("c_basis") in ("change", "half") else []) + ([VO.CURVE_JSON] if VARIANT in E_POOLED else []) + ([os.path.join(RES, "pool_plane_sizes_ladder.json")] if VARIANT == "oneaxis" else [])
json.dump(dict(name=NAME, takeaway=REN(TITLE), caption=plain, sources=srcs, width_mm=WMM, height_mm=HMM,
               variant=VARIANT, panels=dict(a="fig1_tacit_value_drops (no all-task group)",
                                            b="pool_plane_sizes_ladder.json (criteria ladder, 20 generators, nine tasks), style " + BSTYLE,
                                            c="fig7_training_steps data, split by task" if VARIANT == "bytask" else {"all": "_fig13_bases_data.json: levels of every draft of a checkpoint", "full": "_fig13_bases_data.json: levels of the full model's pick among a checkpoint's drafts",
                                               "rand": "_fig13_bases_data.json: levels of one draft drawn at random per prompt", "change": "_fig13_c_tradeoff_data.json: every draft of a checkpoint, change from the pretrained checkpoint",
                                               "half": "_fig13_c_tradeoff_data.json: the upper half of a checkpoint's drafts by articulated score minus the lower half"}.get(BC_OPTS.get("c_basis"), "fig7_training_steps (panel a only)") + ("; y axis broken" if NC.get("bands") else ""),
                                            d_f={"bymodel": "fig12e group data, one line per model (writers separately)", "groupmean": "fig12e group data: thin lines per model, thick means over models",
                                                 "groupmean_more": "_fig13_more_models_data.json: 35 tasks, more models; thin lines per model, thick means over models",
                                                 "oneaxis": "_fig13_more_models_data.json: one row, articulated score and tacit value on one axis; e on the reasoning tokens produced (e_tokens)",
                                                 "capability": "as oneaxis, with d on a latent capability axis: every generator's levels (_fig13_capability_data.json) against the Epoch Capabilities Index or its prediction (_fig13_capability.json)"}.get("capability" if CAP else VARIANT, "fig12c_scaling_every_task") + ("; e: one mean curve over all models from 128 reasoning tokens (_fig13_reasoning_curve_data.json)" if VARIANT in E_POOLED else ""))),
          open(os.path.join(HERE, NAME + ".json"), "w"), indent=1)
open(os.path.join(HERE, NAME + ".caption.tex"), "w").write(REN("\\textbf{" + TITLE + "}\n" + "\n".join(legend_text(True)) + "\n"))
print("saved", NAME, "%d x %d mm" % (WMM, HMM))
print(REN(TITLE)); print(plain)
