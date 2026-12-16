"""Data helper for ONE MEAN CURVE OVER ALL REASONING MODELS in fig13 panel e (2026-11-30); not a figure. Writes _fig13_reasoning_curve_data.json.

2026-11-30: panel e was hard to read, so the average lines are interpolated curves, and the reading checks whether, across all models, the tacit
value decreases and the articulated value increases as reasoning increases (and whether the darker articulated score drops below zero).

From _fig13_more_models_data.json (e_tokens: every reasoning ladder of a model at the mean number of reasoning tokens its texts used; per task the change
from the ladder's lowest level on the same prompt). The models of the open-weight and the closed-weight group (Gemma 4, the judge model's family, is not
part of panel e):
  ladders   every ladder RE-REFERENCED to 128 reasoning tokens: its value at each level minus its value at 128 tokens, which is read off the ladder's own
            line (linear in log2 tokens between the two levels around 128; the cap ladders have a level at 128)
  mean      at GRID = 128, 256, 512, 1,024 and 2,048 tokens: each ladder read off at the count by the same interpolation (never beyond its last level), a
            model = the mean of its ladders, per task the mean over the models, then the mean over tasks (95% bootstrap interval over tasks). All nine
            models reach 1,024 tokens. The three Qwen 3 models stop below 2,048: there the mean is the mean at 1,024 plus the mean change from 1,024 to
            2,048 of the models that reach both (so that the curve does not jump when the set of models changes); 'plain' keeps the mean over the models
            present for comparison.
  left      (2026-11-30: the thick lines are extended back towards the first x-axis tick instead of starting at the midpoint.) Left of
            128 tokens only the closed-weight models have levels (GPT-6.2 Sol and Astra at low and medium effort, 10 to 94 tokens). mean.all.left is the mean
            over the models that have a value at 32 and at 64 tokens, by the same reading (their value at 128 tokens is zero); from_lowest_to_128 is the change
            of those models from their lowest level to 128 tokens. Computed after everything else with its own random generator: no other number moves.
The slopes per doubling of reasoning tokens (fitted per ladder and task over all its levels) are those of _fig13_more_models_data.json, copied.
    python3 _fig13_reasoning_curve_data.py   -> _fig13_reasoning_curve_data.json
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "_fig13_more_models_data.json"); OUT = os.path.join(HERE, "_fig13_reasoning_curve_data.json")
GRID = [128, 256, 512, 1024, 2048]; LEFT = [32, 64]; REF = 128; NB = 5000; Q = ("a", "tau"); r4 = lambda v: [round(float(x), 4) for x in np.atleast_1d(v)]


def main():
    J = json.load(open(SRC)); ET = J["e_tokens"]; TASKS = J["tasks"]; rng = np.random.default_rng(20261130); lg = np.log2(GRID)
    LAD = {k: v for k, v in ET["ladders"].items() if v["group"] in ("open", "closed")}
    bt = lambda key: (J["e_caps"]["from_128"] if key.endswith("|cap") else J["e_effort"]["models"])[key.split("|")[0]]["by_task"]

    def task_line(key, t):
        """levels x 2 for one task (nan where a level was not scored), re-referenced to REF tokens; and the values at GRID"""
        x = np.log2(LAD[key]["tokens"]); b = bt(key)
        if t not in b: return None
        ys = np.array([[0.0, 0.0]] + [[np.nan, np.nan] if r is None else r for r in b[t]], float); ok = np.isfinite(ys[:, 0])
        if ok.sum() < 2 or not (x[ok][0] - .02 <= np.log2(REF) <= x[ok][-1]): return None
        ref = np.array([np.interp(np.log2(REF), x[ok], ys[ok, i]) for i in range(2)]); g = np.full((len(GRID), 2), np.nan)
        inr = (lg >= x[ok][0] - .02) & (lg <= x[ok][-1] + 1e-9)             # a ladder that starts at 127 tokens counts as starting at 128
        for i in range(2): g[inr, i] = np.interp(lg[inr], x[ok], ys[ok, i]) - ref[i]
        return ys - ref, g, ref
    L = {}; GV = {}
    for key, v in LAD.items():
        rows = {t: task_line(key, t) for t in TASKS}; rows = {t: r for t, r in rows.items() if r is not None}; assert len(rows) >= 30, (key, len(rows))
        with np.errstate(all="ignore"): lv = np.nanmean(np.array([r[0] for r in rows.values()]), 0)
        GV[key] = {t: r[1] for t, r in rows.items()}
        L[key] = dict(model=v["model"], kind=v["kind"], label=v["label"], group=v["group"], small=v["small"], levels=v["levels"], tokens=v["tokens"], n_tasks=len(rows),
                      a=r4(lv[:, 0]), tau=r4(lv[:, 1]), value_at_128_subtracted=r4(np.mean([r[2] for r in rows.values()], 0)), last_grid_count=int(max(g for g in GRID if g <= v["tokens"][-1] + 1e-9)))
    MODELS = list(dict.fromkeys(v["model"] for v in LAD.values())); GROUP = {v["model"]: v["group"] for v in LAD.values()}

    def model_grid(m, t):
        cs = [GV[k][t] for k in LAD if LAD[k]["model"] == m and t in GV[k]]
        if not cs: return None
        cs = np.array(cs); out = np.full(cs.shape[1:], np.nan)
        for g in range(len(GRID)):
            ok = np.isfinite(cs[:, g, 0])
            if ok.any(): out[g] = cs[ok, g].mean(0)
        return out

    def mean_curve(models, chained=True):
        T = []
        for t in TASKS:
            C = [model_grid(m, t) for m in models]; C = np.array([c for c in C if c is not None])
            if len(C) == 0: continue
            o = np.full((len(GRID), 2), np.nan)
            for g in range(len(GRID)):
                if chained and g > 0:
                    ok = np.isfinite(C[:, g, 0]) & np.isfinite(C[:, g - 1, 0])
                    if ok.any() and np.isfinite(o[g - 1, 0]): o[g] = o[g - 1] + (C[ok, g] - C[ok, g - 1]).mean(0)
                else:
                    ok = np.isfinite(C[:, g, 0])
                    if ok.any(): o[g] = C[ok, g].mean(0)
            T.append(o)
        return np.array(T)

    def est(M):
        """tasks x grid -> est, lo, hi over the tasks with a value at every count"""
        M = M[np.isfinite(M).all(1)]; bs = M[rng.integers(0, len(M), (NB, len(M)))].mean(1)
        return dict(est=r4(M.mean(0)), lo=r4(np.percentile(bs, 2.5, 0)), hi=r4(np.percentile(bs, 97.5, 0))), len(M)
    reach = lambda m, g: any(LAD[k]["tokens"][-1] + 1e-9 >= g for k in LAD if LAD[k]["model"] == m)
    mean = {}
    for name, models in (("all", MODELS), ("open", [m for m in MODELS if GROUP[m] == "open"]), ("closed", [m for m in MODELS if GROUP[m] == "closed"])):
        M = mean_curve(models); P = mean_curve(models, chained=False); e = dict(models=models, grid=GRID, n_models_at=[sum(reach(m, g) for m in models) for g in GRID])
        for i, q in enumerate(Q): e[q], e["n_tasks"] = est(M[:, :, i]); e[q + "_plain"] = est(P[:, :, i])[0]
        e["a_minus_tau"] = est(M[:, :, 0] - M[:, :, 1])[0]
        e["per_doubling"] = {q: ET["mean"][name][q]["per_doubling"] for q in Q}; e["per_doubling_span"] = dict(doublings=ET["mean"][name]["span"], x0=ET["mean"][name]["x0"], x1=ET["mean"][name]["x1"])
        mean[name] = e
    per_model = {m: dict(group=GROUP[m], per_doubling={q: round(float(np.mean([LAD[k]["per_doubling"][q]["est"][0] for k in LAD if LAD[k]["model"] == m])), 4) for q in Q}) for m in MODELS}
    # ---- left of 128 tokens
    rl = np.random.default_rng(20261201); ll = np.log2(LEFT); KL = [k for k in LAD if LAD[k]["tokens"][0] <= LEFT[-1]]; ML = list(dict.fromkeys(LAD[k]["model"] for k in KL))

    def left_line(key, t):
        x = np.log2(LAD[key]["tokens"]); b = bt(key)
        if t not in b: return None
        ys = np.array([[0.0, 0.0]] + [[np.nan, np.nan] if r is None else r for r in b[t]], float); ok = np.isfinite(ys[:, 0])
        if ok.sum() < 2 or not (x[ok][0] <= np.log2(REF) <= x[ok][-1]): return None
        ref = np.array([np.interp(np.log2(REF), x[ok], ys[ok, i]) for i in range(2)]); g = np.full((len(LEFT), 2), np.nan); inr = (ll >= x[ok][0]) & (ll <= x[ok][-1])
        for i in range(2): g[inr, i] = np.interp(ll[inr], x[ok], ys[ok, i]) - ref[i]
        return g, ref
    TL, TR = [], []
    for t in TASKS:
        rows = [left_line(k, t) for k in KL]; rows = [r for r in rows if r is not None and np.isfinite(r[0]).all()]
        if len(rows) == len(KL): TL.append(np.mean([r[0] for r in rows], 0)); TR.append(np.mean([r[1] for r in rows], 0))
    TL = np.array(TL); TR = np.array(TR)

    def est_l(M):
        bs = M[rl.integers(0, len(M), (NB, len(M)))].mean(1); return dict(est=r4(M.mean(0)), lo=r4(np.percentile(bs, 2.5, 0)), hi=r4(np.percentile(bs, 97.5, 0)))
    assert all(len([k for k in LAD if LAD[k]["model"] == m]) == 1 for m in ML) and all(LAD[k]["tokens"][0] <= LEFT[0] for k in KL)
    mean["all"]["left"] = dict(grid=LEFT, models=ML, labels=[LAD[k]["label"] for k in KL], n_tasks=len(TL), a=est_l(TL[:, :, 0]), tau=est_l(TL[:, :, 1]),
                               lowest_tokens=[LAD[k]["tokens"][0] for k in KL], levels_below_128=[[x for x in LAD[k]["tokens"] if x < REF] for k in KL],
                               from_lowest_to_128=dict(a=est_l(TR[:, [0]]), tau=est_l(TR[:, [1]])))
    out = dict(grid=GRID, reference_tokens=REF, ladders=L, mean=mean, per_model=per_model,
               n_models_slope_positive={"a": int(sum(v["per_doubling"]["a"] > 0 for v in per_model.values()))},
               tau_slope_range=[min(v["per_doubling"]["tau"] for v in per_model.values()), max(v["per_doubling"]["tau"] for v in per_model.values())],
               slope_note="the source stores a ladder's slope to three places, so the sign of a slope within 0.0005 of zero is not known (tacit: GPT-6.2 Astra, gpt-oss 20B)",
               ladder_slopes={k: {q: [LAD[k]["per_doubling"][q][x][0] for x in ("est", "lo", "hi")] for q in Q} for k in LAD},
               not_reaching_2048=[LAD[next(k for k in LAD if LAD[k]["model"] == m)]["label"] for m in MODELS if not reach(m, 2048)])
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT)
    f = lambda e, j: "%+.3f (%+.3f to %+.3f)" % (e["est"][j], e["lo"][j], e["hi"][j])
    for name, e in mean.items():
        print("%s: %d models, models at each count %s, %d tasks" % (name, len(e["models"]), e["n_models_at"], e["n_tasks"]))
        for q in Q + ("a_minus_tau",): print("   %-11s " % q + " | ".join("%s: %s" % ("{:,}".format(g), f(e[q], j)) for j, g in enumerate(GRID) if j))
        print("   per doubling: a %+.3f (%+.3f to %+.3f), tau %+.3f (%+.3f to %+.3f)" % (*e["per_doubling"]["a"], *e["per_doubling"]["tau"]))
    e = mean["all"]["left"]; print("left of 128 tokens: %s (%d tasks); lowest levels at %s tokens" % (", ".join(e["labels"]), e["n_tasks"], [round(x) for x in e["lowest_tokens"]]))
    for q in Q: print("   %-4s " % q + " | ".join("%d: %s" % (g, f(e[q], j)) for j, g in enumerate(LEFT)) + " | lowest level to 128: " + f(e["from_lowest_to_128"][q], 0))
    print("per model slope per doubling:", {m: (v["per_doubling"]["a"], v["per_doubling"]["tau"]) for m, v in per_model.items()}); print("positive articulated slopes:", out["n_models_slope_positive"], "| tacit slope range:", out["tau_slope_range"], "| stop below 2,048:", out["not_reaching_2048"])


if __name__ == "__main__":
    main()
