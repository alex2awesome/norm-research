"""Training steps: (a) the tacit value of the articulated model's pick at each post-training step of six model ladders under one
shared document prompt; (b) how much of the post-trained minus pretrained difference over 18 pairs survives a weak-draft filter, and a
spread-controlled estimate.

Data (read only, in RES):
  pool_plane_ptx.json            a  sources["<checkpoint>__doc"]["tasks"][task]["tau_pick"][0], mean over the nine tasks. Ladders (all four
                                    steps present on all nine tasks): Tulu 3 8B and 70B (pretrained = Llama 3.1 base), OLMo 3 7B and 32B,
                                    Instruct and Think (pretrained = OLMo 3 base). Final = the released model (Tulu: SFT+DPO+RLVR; OLMo: SFT+DPO+RL).
  prepost_three_versions.json    b  a_unfiltered, b_weak_draft_filter[threshold] (mean, low, high over 18 pairs), c_spread_controlled
                                    (post-trained coefficient on the within-prompt slope of full-model score on articulated score, controlling
                                    for the spread of the articulated score; NOT the same quantity as the curve, drawn apart).
  python3 make_fig7_training_steps.py
"""
from _style import *

X = J("pool_plane_ptx.json")["sources"]; V3 = J("prepost_three_versions.json")
TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
STEPS = ["Pretrained", "Supervised\ntuning", "Preference\ntuning", "Final"]
LADDERS = {   # name: (checkpoints in step order, smallest tier)
    "Tulu 3 8B": (["llama8b_base__doc", "tulu8b_sft__doc", "tulu8b_dpo__doc", "tulu8b__doc"], True),
    "OLMo 3 7B Instruct": (["olmo7b_base__doc", "olmo7b_inst_sft__doc", "olmo7b_inst_dpo__doc", "olmo7b_inst__doc"], True),
    "OLMo 3 7B Think": (["olmo7b_base__doc", "olmo7b_think_sft__doc", "olmo7b_think_dpo__doc", "olmo7b_think__doc"], True),
    "Tulu 3 70B": (["llama70b_base__doc", "tulu70b_sft__doc", "tulu70b_dpo__doc", "tulu70b__doc"], False),
    "OLMo 3 32B Instruct": (["olmo32b_base__doc", "olmo32b_inst_sft__doc", "olmo32b_inst_dpo__doc", "olmo32b_inst__doc"], False),
    "OLMo 3 32B Think": (["olmo32b_base__doc", "olmo32b_think_sft__doc", "olmo32b_think_dpo__doc", "olmo32b_think__doc"], False)}
assert all(all(t in X[s]["tasks"] for t in TASKS) for ck, _ in LADDERS.values() for s in ck), "a ladder is incomplete"
TAU = {n: np.array([[X[s]["tasks"][t]["tau_pick"][0] for t in TASKS] for s in ck]) for n, (ck, _) in LADDERS.items()}   # steps x tasks
LAD = {n: TAU[n].mean(1) for n in LADDERS}
GROUPS = {True: ("7B and 8B", [n for n in LADDERS if LADDERS[n][1]]), False: ("32B and 70B", [n for n in LADDERS if not LADDERS[n][1]])}
rng = np.random.default_rng(20261123)


def change_since_pretrained(names):
    """mean over ladders and tasks of (step - pretrained), with a 95% bootstrap interval over the nine tasks"""
    D = np.mean([TAU[n] - TAU[n][0] for n in names], 0)                       # steps x tasks
    b = np.array([D[:, rng.integers(0, len(TASKS), len(TASKS))].mean(1) for _ in range(5000)])
    return D.mean(1), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)


fig, axes = plt.subplots(1, 2, figsize=(WM, 60 * MM), gridspec_kw=dict(width_ratios=[1, 1.02]))

# ---- a, by training step
ax = axes[0]; ref(ax); xs = np.arange(4); CH = {}
for n, (ck, small) in LADDERS.items(): ax.plot(xs, LAD[n], color=T_LIGHT, lw=.5, alpha=.5, ls=DASH if small else "-", zorder=2)
ends = []
for small, (lab, names) in GROUPS.items():
    m = np.mean([LAD[n] for n in names], 0)
    ax.plot(xs, m, color=T_LIGHT, lw=1.1, ls=DASH if small else "-", zorder=3)
    for x, y in zip(xs, m): pt(ax, x, y, hue=T_LIGHT, pooled=True, s=10)
    ends.append((lab, m[-1])); CH[lab] = change_since_pretrained(names)
for lab, y in ends: ax.text(3.12, y, lab, fontsize=5.5, ha="left", va="center")
ax.set_xticks(xs); ax.set_xticklabels(STEPS, fontsize=5.5, linespacing=1.15); ax.tick_params(axis="x", length=0, pad=3)
ax.set_xlim(-.25, 3.25)
ax.set_ylim(-.42, .03); ax.set_yticks([-.4, -.3, -.2, -.1, 0]); ax.set_yticklabels(["−0.4", "−0.3", "−0.2", "−0.1", "0"])
ax.set_ylabel("Tacit value of the articulated\nmodel's pick (s.d.)")

# ---- b, the 18-pair difference under the weak-draft filter, and the spread-controlled estimate
ax = axes[1]; ref(ax)
A, B, C = V3["a_unfiltered"], [e for e in V3["b_weak_draft_filter"] if "mean" in e], V3["c_spread_controlled"]
th = np.array([e["threshold"] for e in B]); mu = np.array([e["mean"] for e in B]); lo = np.array([e["low"] for e in B]); hi = np.array([e["high"] for e in B])
X_NONE, X_SPREAD = th.min() - .5, th.max() + .75
ax.plot(th, lo, color=T_LIGHT, lw=.5, zorder=2); ax.plot(th, hi, color=T_LIGHT, lw=.5, zorder=2)
ax.plot(th, mu, color=T_LIGHT, lw=1.1, zorder=3)
for x, y in zip(th, mu): pt(ax, x, y, hue=T_LIGHT, pooled=True, s=7)
pt(ax, X_NONE, A["mean"], A["low"], A["high"], hue=T_LIGHT, pooled=True)
pt(ax, X_SPREAD, C["post_trained_coefficient"], C["low"], C["high"], hue=T_LIGHT, pooled=True)
TK = [X_NONE, -2, -1.5, -1, -.5, 0, X_SPREAD]
ax.set_xticks(TK); ax.set_xticklabels(["none", "−2", "−1.5", "−1", "−0.5", "0", "Spread-\ncontrolled"], fontsize=5.5, linespacing=1.1)
ax.set_xticks(th, minor=True); ax.tick_params(axis="x", which="minor", length=1.5, width=.4)
ax.set_xlim(X_NONE - .3, X_SPREAD + .35)
ax.set_xlabel("Weakest draft allowed in a pool (s.d.)", x=(np.mean([X_NONE, 0]) - (X_NONE - .3)) / (X_SPREAD + .35 - (X_NONE - .3)))
ax.set_ylim(-.22, .2); ax.set_yticks([-.2, -.1, 0, .1, .2]); ax.set_yticklabels(["−0.2", "−0.1", "0", "0.1", "0.2"])
ax.set_ylabel("Post-trained minus\npretrained (s.d.)")

fig.subplots_adjust(left=.115, right=.985, top=.91, bottom=.2, wspace=.62)
pa = axes[0].get_position(); panel(axes[0], "a", dx=(.004 - pa.x0) / pa.width, dy=1.03)
pb = axes[1].get_position(); panel(axes[1], "b", dx=(pa.x1 + .03 - pb.x0) / pb.width, dy=1.03)

# ---- numbers
for n in LADDERS: print("a  %-20s %s" % (n, "  ".join("%+.3f" % v for v in LAD[n])))
for lab, (m, l, h) in CH.items(): print("a  %-11s change since pretrained: %s" % (lab, "  ".join("%+.3f [%+.3f, %+.3f]" % z for z in zip(m, l, h))))
print("a  pooled over all six:", "  ".join("%+.3f" % v for v in np.mean(list(LAD.values()), 0)))
print("b  none %+.4f [%+.4f, %+.4f] lower in %d/%d" % (A["mean"], A["low"], A["high"], A["lower_in"], A["pairs"]))
for e in B: print("b  %+.2f  %+.4f [%+.4f, %+.4f]  lower in %d/%d  pools kept pre %.3f post %.3f" % (e["threshold"], e["mean"], e["low"], e["high"], e["lower_in"], e["pairs"], e["pools_kept"]["pretrained"], e["pools_kept"]["post-trained"]))
print("b  spread-controlled %+.4f [%+.4f, %+.4f], negative in %d of %d tasks" % (C["post_trained_coefficient"], C["low"], C["high"], C["negative_in_tasks"], C["tasks"]))

S7, L7 = CH["7B and 8B"], CH["32B and 70B"]; k1 = B[[e["threshold"] for e in B].index(-1.0)]; k0 = B[-1]
save(fig, "fig7_training_steps", "Post-training lowers the tacit value of the articulated model's pick in the 7B and 8B ladders but not in the 32B and 70B ladders, and the pretrained-to-post-trained difference falls to about zero once pools holding a weak draft are dropped.",
     "a, Tacit value of the text the articulated model ranks first among the drafts one checkpoint wrote for one prompt (up to six), minus the mean of those drafts, in s.d. of each task's human reference items, "
     "averaged over nine tasks, at each post-training step, for six model ladders writing under one shared document prompt: Tulu 3 8B and 70B (pretrained: Llama 3.1), OLMo 3 7B and 32B, Instruct and Think. "
     "Final is the released model. Thin lines are single ladders; diamonds are the mean of the three 7B and 8B ladders (dashed) and of the three 32B and 70B ladders (solid). "
     f"From pretrained to final, the 7B and 8B ladders change by {S7[0][-1]:+.2f} s.d. (95% bootstrap interval over tasks {S7[1][-1]:+.2f} to {S7[2][-1]:+.2f}) and the 32B and 70B ladders by "
     f"{L7[0][-1]:+.2f} ({L7[1][-1]:+.2f} to {L7[2][-1]:+.2f}). "
     f"b, Post-trained minus pretrained tacit value of the pick, mean over 18 model pairs with a 95% bootstrap interval over pairs (thin lines), without a filter (none: {A['mean']:+.2f}, lower in {A['lower_in']} of 18 pairs) "
     f"and after dropping every pool that holds a draft below the threshold on either the articulated score or the full-model score. The filter conditions on the two outcome scores and drops more pretrained than post-trained pools "
     f"(at {k1['threshold']:.1f} s.d.: {100 * (1 - k1['pools_kept']['pretrained']):.0f}% against {100 * (1 - k1['pools_kept']['post-trained']):.0f}% dropped); at 0, {k0['pairs']} pairs keep a value. "
     f"Spread-controlled: the coefficient of a post-trained indicator on the within-prompt slope of full-model score on articulated score, controlling for the spread of the articulated score "
     f"({C['post_trained_coefficient']:+.2f}, negative in {C['negative_in_tasks']} of {C['tasks']} tasks); it is a different quantity from the curve and is drawn apart.",
     [os.path.join(RES, f) for f in ("pool_plane_ptx.json", "prepost_three_versions.json")])
