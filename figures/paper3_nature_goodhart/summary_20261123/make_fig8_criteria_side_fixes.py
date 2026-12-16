"""Three fixes on the criteria side: state the criteria to the writers, re-weight the criteria on generated drafts, add criteria mined on generated drafts.
Data (read only), loaders as in ../review_20261123/make_fig_stated_criteria.py and make_fig_refit_and_mined_on_generated.py:
  stated_criteria_readout.json    per writer and task, per-prompt difference to the neutral draft under the five heaviest criteria with emphasis ("emphasis"),
                                  [mean, 2.5%, 97.5%] over prompts, for a (articulated score), zd (full-model score), tau (tacit value); s.d. of human items
  refit_generated.json            per task and source (18 pretrained / post-trained pairs, 36 sources): human_fitted | refit_same = [r_within, gain share, pools]
  mined_on_generated_eval.json    per task, sets[name][stage] = [r_within, gain share, pools] on held-out prompts (four pairs, eight sources)
gain share = sum over pools of (z_d of the score's pick minus the pool mean) / sum over pools of (largest z_d minus the pool mean). Plotted: shortfall = 1 - gain share.
Each task's shortfall is the mean of its two stages (pretrained, post-trained) in both experiments. Neither shortfall file stores intervals: diamonds carry a bootstrap over tasks.
  python3 make_fig8_criteria_side_fixes.py
"""
from _style import *
TID = ["mathse_bounty", "so_votes", "so_accepted", "homepage_curation_storygrouped", "bbc_mostread", "patent_outcome", "hashtagwars_verdict", "peer_bestpaper", "reedsy_contest"]
F0, F1, F2 = "stated_criteria_readout.json", "refit_generated.json", "mined_on_generated_eval.json"
SC, RF, MG = J(F0), J(F1), J(F2); WR = list(SC)
assert len(WR) == 7 and all(set(SC[w]) == set(TID) for w in WR) and set(RF) == set(TID) and set(MG) == set(TID)
B = 10000; rng = np.random.default_rng(20261123)


def boot(v):
    v = np.asarray(v); m = v[rng.integers(0, len(v), (B, len(v)))].mean(1); return v.mean(), *np.percentile(m, [2.5, 97.5])


def spread(n, w=.16):
    return np.linspace(-w / 2, w / 2, n)


# a: per writer, mean over the nine tasks of the change against the neutral draft (criteria stated with emphasis)
QA = [("a", "Articulated\nscore", A), ("zd", "Full-model\nscore", T), ("tau", "Tacit\nvalue", T)]
WV = {k: np.array([np.mean([SC[w][t]["emphasis"][k][0] for t in TID]) for w in WR]) for k, _, _ in QA}
# b: shortfall per task, mean of the two stages
def refit(t, key): return 1 - float(np.mean([v[key][1] for v in RF[t]["sources"].values()]))          # 18 sources per stage, so the mean over 36 = mean of the stages
def mined(t, key): return 1 - float(np.mean([MG[t]["sets"][key][s][1] for s in ("pre", "post")]))
PLUS = next(k for k in MG[TID[0]]["sets"] if k.startswith("existing + new") and k.endswith("[gbm]"))
assert all(len([v for v in RF[t]["sources"].values() if v["stage"] == s]) == 18 for t in TID for s in ("pre", "post"))
QB = [(0.0, "Fitted on\nhuman text", [refit(t, "human_fitted") for t in TID]), (1.1, "Re-weighted\non drafts", [refit(t, "refit_same") for t in TID]),
      (2.55, "Existing,\nre-weighted", [mined(t, "existing [gbm]") for t in TID]), (3.7, "Plus mined,\nre-weighted", [mined(t, PLUS) for t in TID])]

fig = plt.figure(figsize=(WM, 60 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.5], left=.095, right=.985, top=.95, bottom=.2, wspace=.42)
ax = fig.add_subplot(gs[0]); ref(ax); out = {}
for x, (k, lab, col) in enumerate(QA):
    faint(ax, x - .17 + spread(len(WR), .14), WV[k], hue=col, s=7, alpha=.5)
    m, lo, hi = boot(WV[k]); pt(ax, x + .1, m, lo, hi, hue=col, pooled=True); out[k] = (m, lo, hi)
ax.set_xticks(range(len(QA))); ax.set_xticklabels([l for _, l, _ in QA]); ax.tick_params(axis="x", length=0)
ax.set_xlim(-.55, len(QA) - .45); ax.set_ylim(-.28, .28); ax.set_yticks([-.2, -.1, 0, .1, .2]); ax.set_yticklabels(["−0.2", "−0.1", "0", "0.1", "0.2"])
ax.set_ylabel("Change against the neutral draft (s.d.)"); panel(ax, "a", dx=-.3, dy=1.0)

ax = fig.add_subplot(gs[1])
for x, lab, v in QB:
    faint(ax, x - .17 + spread(len(TID), .16), v, hue=A, s=7, alpha=.5)
    m, lo, hi = boot(v); pt(ax, x + .1, m, lo, hi, hue=A, pooled=True); out[lab.replace("\n", " ")] = (m, lo, hi)
ax.set_xticks([x for x, _, _ in QB]); ax.set_xticklabels([l for _, l, _ in QB]); ax.tick_params(axis="x", length=0)
ax.set_xlim(-.55, 4.25); ax.set_ylim(0, 1); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_ylabel("Share of the full model's best\ngain the pick misses")
for x0, x1, g in ((0, 1.1, "Re-weighting experiment"), (2.55, 3.7, "Mined-criteria experiment")):
    ax.text((x0 + x1) / 2, -.17, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6, color=MID)
panel(ax, "b", dx=-.26, dy=1.0)
print({k: tuple(round(float(u), 3) for u in v) for k, v in out.items()}, "writers", [round(float(u), 2) for u in WV["tau"]])
d_refit = np.array(QB[1][2]) - np.array(QB[0][2]); d_mined = np.array(QB[3][2]) - np.array(QB[2][2])
print("refit minus human-fitted", boot(d_refit), (d_refit < 0).sum(), "| plus mined minus existing", boot(d_mined), (d_mined < 0).sum())
ra, rz, rt = out["a"], out["zd"], out["tau"]; s0, s1, s2, s3 = (out[l.replace("\n", " ")] for _, l, _ in QB); dr, dm = boot(d_refit), boot(d_mined)
save(fig, "fig8_criteria_side_fixes",
     "Stating the criteria to writers does not raise tacit value; re-weighting the criteria on drafts recovers about a fifth of the full model's missed gain, and mined criteria add almost nothing.",
     f"a, Seven writers drafted the same prompts of nine tasks under a neutral note and under the task's five most heavily weighted criteria with emphasis "
     f"(the pretrained Llama 3.1 8B received them as a note under a document header). "
     f"Values are the per-prompt change against the neutral draft in s.d. of the task's human reference items; each small dot is one writer (mean over the nine tasks), "
     f"and each diamond is the mean over the seven writers with a 95% bootstrap interval over writers. The articulated score rises by {ra[0]:.2f} ({ra[1]:.2f} to {ra[2]:.2f}); "
     f"the full-model score changes by {rz[0]:+.2f} ({rz[1]:+.2f} to {rz[2]:+.2f}) and tacit value by {rt[0]:+.2f} ({rt[1]:+.2f} to {rt[2]:+.2f}). "
     f"b, For each prompt, the full model's best gain is its largest score among the prompt's drafts minus the prompt mean; the vertical axis is the share of that gain, summed over prompts, "
     f"that the draft ranked first by the articulated model does not obtain (0 means it picks what the full model picks). Left pair: the existing criteria with weights fitted on human text "
     f"({s0[0]:.2f}) and the same criteria re-weighted on generated drafts with the full-model score as target (boosted trees, five folds by prompt; {s1[0]:.2f}), drafts of 18 pretrained and "
     f"post-trained model pairs; re-weighting on the drafts of the other stage gives {np.mean([refit(t, 'refit_other') for t in TID]):.2f}. Right pair, a separate experiment on four model pairs and held-out prompts: the existing criteria re-weighted on drafts ({s2[0]:.2f}) and the same with "
     f"criteria mined on generated drafts added ({s3[0]:.2f}). Re-weighting lowers the shortfall in {'all nine' if (d_refit < 0).all() else str((d_refit < 0).sum()) + ' of the nine'} tasks, by {-dr[0]:.2f} ({-dr[2]:.2f} to {-dr[1]:.2f}); "
     f"adding mined criteria lowers it in {(d_mined < 0).sum()} of the nine, by {-dm[0]:.2f} ({-dm[2]:+.2f} to {-dm[1]:+.2f}). Each small dot is one task (mean of the pretrained and post-trained drafts), and each diamond is the mean over the nine tasks; "
     f"the result files store no intervals, so the 95% intervals are a bootstrap over tasks.",
     [os.path.join(RES, F0), os.path.join(RES, F1), os.path.join(RES, F2)])
