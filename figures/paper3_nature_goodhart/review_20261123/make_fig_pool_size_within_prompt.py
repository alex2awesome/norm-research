#!/usr/bin/env python3
"""For author review (not in the paper): shortfall of the criteria model's pick within one prompt, by pool size, generated against human.

Shortfall = tacit value of the item with the highest criteria score minus the pool mean (s.d. of the task's human reference items).
pool_plane_poolsize_within_prompt.json (poolsize_within_prompt_20261120.py): [task].k[pool size][pool kind] = {shortfall, lo, hi, n_pools,
n_clusters}; intervals: bootstrap over prompts (generated) or context groups (human), 1,000 draws.
Pool kinds used, with the priority of poolsize_summary_20261120.py and poolsize_matched_tasks_check_20261120.py:
  generated  "generated, open models, same prompt"; for the nine tasks with stage data "post-trained open (chat), mixed sources, same prompt"
  human      "human, same context (all held-out rows)" where it exists (Stack Overflow accepted, Math.SE bounty, Reedsy), else
             "human, same context (reference rows)"
  a  per pool size, every task that has both kinds (the matched comparison of the overnight report's review); one line per task
  b  Reedsy shortlist, every held-out story on the plane: human contest pools beside generated pools of each training stage
     ("<stage>, mixed sources, same prompt")
  c  every task and pool size
"""
import os
from matplotlib.lines import Line2D
import matplotlib.transforms as mtrans
from _common import *

NAME = "fig_pool_size_within_prompt"
F = "pool_plane_poolsize_within_prompt.json"; F_EXT = "pool_plane_ext.json"
R = J(F); FIELD = {t: J(F_EXT)[t]["domain"] for t in R}
GEN = ["generated, open models, same prompt", "post-trained open (chat), mixed sources, same prompt"]
HUMK = ["human, same context (all held-out rows)", "human, same context (reference rows)"]
KS = ["2", "4", "6", "12"]
# task names: summarize_ext.py NAME with abbreviations spelled out (the same table as _goodhart_rows.py in this folder)
TNAME = {"peer_verdict": "ICLR accept/reject", "press_verdict": "Editorial pickup (press releases)", "hashtagwars_verdict": "#HashtagWars staff picks",
         "aops_curation": "AoPS editorial approach", "nc_responded": "Notice and comment: received a response", "nc_outcome": "Notice and comment: rule change made",
         "nc_agree": "Notice and comment: agency agreed", "peer_curation": "Spotlight/oral pick", "peer_revealed": "Citation percentile",
         "so_accepted": "Stack Overflow accepted answer", "so_votes": "Stack Overflow answer votes", "so_bounty": "Stack Overflow bounty award",
         "mathse_accepted_verdict": "Math.SE accepted answer", "bbc_mostread": "BBC most-read", "journalism_tweets": "Tweet engagement",
         "homepage_curation_storygrouped": "Homepage placement", "cw_wigleaf_curation": "Wigleaf Top 50", "kindle_scout": "Kindle Scout publisher accept",
         "rr_community": "RoyalRoad follower count", "chandra_cw_v2": "Macro-norm removals (4 long-form subreddits)", "jokes_removal_v2": "r/Jokes moderator removal",
         "chandra_humor_v2": "Macro-norm removals (5 humor subreddits)", "si_v2": "Style Invitational tiers",
         "nc_cosign": "Notice and comment: comment co-signing", "mathse_bounty": "Math.SE bounty award", "peer_bestpaper": "Best-paper award",
         "code_v3": "GitHub pull request merged", "law_se": "Law.SE accepted answer", "reedsy_contest": "Reedsy contest shortlist",
         "compet_editorial": "Competition editorial approach", "wp_award": "WritingPrompts awards", "patent_outcome": "Patent granted"}
assert set(R) <= set(TNAME) and set(FIELD.values()) <= set(FIELD_ORDER)


def pick(t, k, kinds):
    r = R[t]["k"].get(k, {}); x = next((n for n in kinds if n in r), None); return (x, r[x]) if x else (None, None)


fig = plt.figure(figsize=(W2, 232 * MM))
top = fig.add_gridspec(1, 2, left=.085, right=.8, top=.965, bottom=.745, wspace=.3, width_ratios=[1.25, 1])
bot = fig.add_gridspec(1, 4, left=.3, right=.985, top=.625, bottom=.045, wspace=.1)

# ---------------------------------------------------------------- a: matched tasks, one line per task
ax = fig.add_subplot(top[0]); ax.axhline(0, color=INK, lw=.5, zorder=1)
stats = {}
for i, k in enumerate(KS):
    g, h = [], []
    for t in R:
        _, G = pick(t, k, GEN); _, H = pick(t, k, HUMK)
        if G and H: g.append(G["shortfall"]); h.append(H["shortfall"])
    g, h = np.array(g), np.array(h); stats[k] = (len(g), g.mean(), h.mean(), int((g < h).sum()))
    for gv, hv in zip(g, h): ax.plot([i - .17, i + .17], [gv, hv], color=RULE, lw=.6, zorder=2)
    ax.scatter(np.full(len(g), i - .17), g, s=6, facecolor=INK, edgecolor="none", zorder=3)
    ax.scatter(np.full(len(h), i + .17), h, s=6, facecolor="white", edgecolor=HUM, lw=.6, zorder=3)
    ax.plot([i - .3, i - .04], [g.mean()] * 2, color=INK, lw=1.6, zorder=4); ax.plot([i + .04, i + .3], [h.mean()] * 2, color=HUM, lw=1.6, zorder=4)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{k}\n{stats[k][0]} tasks\n{stats[k][3]} lower" for k in KS], fontsize=6, linespacing=1.25)
note(ax, "Lines join the two pools of one task. 'Lower': tasks in which\nthe generated pool falls further short than the human pool.", x=.015, y=.1); ax.set_xlim(-.5, 3.5); ax.tick_params(axis="x", length=0)
ax.set_ylim(-1.2, .8); ax.set_yticks([-1, -.5, 0, .5]); ax.set_yticklabels(["−1", "−0.5", "0", "0.5"])
ax.set_xlabel("Pool size (texts the criteria model picks from)"); ax.set_ylabel("Tacit value of the criteria pick\nminus the pool mean (s.d.)")
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.6, mfc=INK, mec="none", label="Generated, same prompt"), Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=HUM, mew=.6, label="Human, same context"),
                   Line2D([], [], color=INK, lw=1.6, label="Mean, generated"), Line2D([], [], color=HUM, lw=1.6, label="Mean, human")],
          loc="upper left", ncol=2, fontsize=5.5, handlelength=1.4, columnspacing=1.0, borderaxespad=.1, labelspacing=.3)
ax.set_title("Tasks with both kinds of pool at that size", fontsize=7, loc="left", pad=4); panel(ax, "a", dx=-.2, dy=1.03)

# ---------------------------------------------------------------- b: Reedsy, every held-out story on the plane, by training stage
ax = fig.add_subplot(top[1]); ax.axhline(0, color=INK, lw=.5, zorder=1); t = "reedsy_contest"
STG = [("pretrained (document prompt)", "Pretrained (document)", INK, "^", False, (0, (3, 1.6))),
       ("post-trained (document prompt)", "Post-trained (document)", INK, "s", True, "-"),
       ("post-trained open (chat)", "Post-trained (chat)", INK, "o", True, "-"),
       ("closed-weight (chat, examples)", "Closed-weight (chat, examples)", MID, "D", True, "-"),
       ("human", "Human, same contest", HUM, "o", False, (0, (1, 1.2)))]
ends = []
for j, (key, lab, col, mk, fill, ls) in enumerate(STG):
    kind = "human, same context (all held-out rows)" if key == "human" else f"{key}, mixed sources, same prompt"
    v = np.array([[R[t]["k"][k][kind][q] for q in ("shortfall", "lo", "hi")] for k in KS]); x = np.arange(4) + (j - 2) * .06
    ax.plot(x, v[:, 0], color=col, lw=.8, ls=ls, zorder=3); ax.vlines(x, v[:, 1], v[:, 2], color=col, lw=.6, zorder=3)
    ax.scatter(x, v[:, 0], s=11, marker=mk, facecolor=col if fill else "white", edgecolor=col, lw=.7, zorder=4); ends.append((lab, v[-1, 0], col))
yl = np.array([e[1] for e in ends]); order = np.argsort(yl); lab_y = yl.copy()
for a_, b_ in zip(order[:-1], order[1:]):
    if lab_y[b_] - lab_y[a_] < .11: lab_y[b_] = lab_y[a_] + .11
for (lab, yv, col), ly in zip(ends, lab_y):
    ax.plot([3.18, 3.32], [yv, ly], color=col, lw=.5, clip_on=False); ax.text(3.36, ly, lab, fontsize=5.5, va="center", ha="left")
ax.set_xticks(range(4)); ax.set_xticklabels(KS); ax.set_xlim(-.4, 3.15); ax.tick_params(axis="x", length=0)
ax.set_ylim(-1.2, .8); ax.set_yticks([-1, -.5, 0, .5]); ax.set_yticklabels(["−1", "−0.5", "0", "0.5"])
ax.set_xlabel("Pool size"); HO = R[t]["held_out_human"]
ax.set_title(f"Reedsy: {HO['n_rows']:,} held-out stories in {HO['n_groups']} contests", fontsize=7, loc="left", pad=4); panel(ax, "b", dx=-.2, dy=1.03)

# ---------------------------------------------------------------- c: every task and pool size
rows = []
for f in FIELD_ORDER:
    rows += [(f, t) for t in sorted([t for t in R if FIELD[t] == f], key=lambda t: TNAME[t])]
YC, y, groups = {}, 0., []
for i, (f, t) in enumerate(rows):
    if i == 0 or rows[i - 1][0] != f: y += (.5 if i else 0) + 1.0          # room for the field header
    YC[t] = -y; y += 1
for f in FIELD_ORDER:
    ys = [YC[t] for ff, t in rows if ff == f]
    if ys: groups.append((f, max(ys) + 1.0, min(ys)))
nmin = min(H["n_clusters"] for t in R for k in KS for _, H in [pick(t, k, HUMK)] if H)
C = [fig.add_subplot(bot[j]) for j in range(4)]
for j, (ax, k) in enumerate(zip(C, KS)):
    for gi, (f, y0, y1) in enumerate(groups):
        if gi % 2 == 0: ax.axhspan(y1 - .5, y0 + .5, color="#f4f4f4", lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=.5, zorder=1)
    for t, y0 in YC.items():
        _, G = pick(t, k, GEN); hk, H = pick(t, k, HUMK)
        if G: forest(ax, [y0 + .16], [G["shortfall"]], [G["lo"]], [G["hi"]], color=INK, ms=6, lw=.55)
        if H: forest(ax, [y0 - .16], [H["shortfall"]], [H["lo"]], [H["hi"]], color=HUM, ms=7 if "held" in hk else 6, fill=False, lw=.55, marker="D" if "held" in hk else "o")
    ax.set_ylim(min(YC.values()) - .7, max(g[1] for g in groups) + .6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.45, 1.3); ax.set_xticks([-1, -.5, 0, .5, 1]); ax.set_xticklabels(["−1", "", "0", "", "1"])
    ax.set_title(f"Pool size {k}", fontsize=6.5, loc="left", pad=3, x=.02)
    if j == 0: panel(ax, "c", dx=-1.25, dy=1.06)
C[1].set_xlabel("Tacit value of the criteria pick minus the pool mean (s.d.)", x=1.05)
TR = mtrans.blended_transform_factory(fig.transFigure, C[0].transData)
for f, y0, y1 in groups:
    fig.text(.012, y0, FIELD_NAME[f], transform=TR, ha="left", va="center", fontsize=6.5)
for t, y0 in YC.items():
    fig.text(.024, y0, TNAME[t], transform=TR, ha="left", va="center", fontsize=5.8)
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.8, mfc=INK, mec=INK, label="Generated pools (open models), same prompt"),
                    Line2D([], [], ls="", marker="o", ms=2.8, mfc="white", mec=HUM, mew=.6, label="Human pools, same context (reference rows)"),
                    Line2D([], [], ls="", marker="D", ms=2.8, mfc="white", mec=HUM, mew=.6, label="Human pools, same context (all held-out rows)"),
                    Line2D([], [], color=INK, lw=.55, label="95% interval")],
           loc="upper left", bbox_to_anchor=(.3, .672), ncol=2, fontsize=5.8, handletextpad=.4, columnspacing=1.4, borderaxespad=0, labelspacing=.35)

P = lambda f: os.path.join(RES, f)
s2, s12 = stats["2"], stats["12"]
caption = f"""Shortfall of the criteria model's pick within one pool: tacit value of the text with the highest criteria score minus the pool mean (s.d. of
the task's human reference items). Generated pools are drafts of open models for one prompt (for the nine tasks with stage data, post-trained open
models in chat); human pools are human texts of one context (all held-out rows on the plane where available, else the reference rows; the Math.SE held-out rows
are scored by the first training run of the full model, because the registered retrain's held-out predictions were not saved). a, Every task
that has both kinds of pool at that size; the matched means are {s2[1]:+.3f} against {s2[2]:+.3f} over {s2[0]} tasks at size 2 and {s12[1]:+.3f}
against {s12[2]:+.3f} over {s12[0]} tasks at size 12. b, Reedsy, with every held-out story placed on the plane, beside generated pools of each
training stage. c, Every task; whiskers are 95% bootstrap intervals over prompts or contexts, and a human interval may rest on as few as {nmin} contexts."""
save(fig, NAME, "Shortfall of the criteria pick by pool size: generated against human pools", caption, [P(F), P(F_EXT)])
print({k: v for k, v in stats.items()}); print(caption)
