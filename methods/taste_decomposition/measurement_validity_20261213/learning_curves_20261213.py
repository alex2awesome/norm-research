#!/usr/bin/env python3
"""Learning curves of the two models behind the articulability gap (2026-12-13). CPU only.

Question (measurement-science discussion, 2026-12-12, first item): the gap is defined at an asymptote. Are the models at theirs?

  full_ungrouped   stored data-scaling sweeps of the full text model (paper folder, figures/scaling_curves_llama8b.json: best
                   validation AUC by fraction of training data; most sweeps predate grouped splits, so levels can be inflated
                   and only shapes are read). Sweeps with at least six fractions.
  full_grouped     stored grouped rerun on two tasks (figures/u8_scaling_residual_curves.json): full model alone, and its gain
                   over the articulated model plus declared channels, at 12.5, 25, 50 and 100% of the training data.
  va_rows          NEW: the articulated model of record refitted on 12.5, 25 and 50% of the task's held-out human rows (whole
                   groups drawn at random, two draws, head seed 0) and on all of them: out-of-fold AUC.
  va_criteria      stored criteria ladder (rung2/pools_ext/ladder/ladder_<task>.json: k = 4 to 64 criteria, three draws) plus
                   the full bank from va_rows.
For each curve: the gain of the last doubling, and two extrapolations, AUC(x) = A - B x^(-c) with c free (three parameters) and
with c = 0.5: the fitted gain of one further doubling and the distance to the asymptote A. Extrapolations from four to ten
points are weak; the last-doubling gain is the model-free reading.
    python3 learning_curves_20261213.py [--workers 3]   -> learning_curves_20261213.json
"""
import argparse, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import curve_fit
import mv_common_20261213 as C

OUT = C.OUT / "learning_curves_20261213.json"; FIG = C.REPO / "latex" / "paper-3__articulation-gaps-vat-nature" / "figures"
TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
FRACS, N_DRAW = (.125, .25, .5), 2


def fits(x, y):
    """x: amount (any unit, largest = what was used), y: AUC -> last-doubling gain and the two extrapolations"""
    x = np.asarray(x, float); y = np.asarray(y, float); o = np.argsort(x); x, y = x[o] / x.max(), y[o]; out = dict(n_points=len(x), at_full=round(float(y[-1]), 4))
    half = np.argmin(np.abs(x - .5))
    if abs(x[half] - .5) < .06: out["last_doubling_gain"] = round(float(y[-1] - y[half]), 4)
    for name, free in (("free_exponent", True), ("exponent_half", False)):
        if len(x) < (4 if free else 3): continue
        try:
            if free:
                p, _ = curve_fit(lambda xx, A, B, c: A - B * xx ** (-c), x, y, p0=[min(1.0, y.max() + .02), .02, .5], bounds=([y.max() - .02, 0, .05], [1.0, 5, 3.0]), maxfev=20000); A, B, c = p
            else:
                p, _ = curve_fit(lambda xx, A, B: A - B * xx ** (-.5), x, y, p0=[min(1.0, y.max() + .02), .02], bounds=([y.max() - .02, 0], [1.0, 5]), maxfev=20000); A, B = p; c = .5
            f = lambda xx: A - B * xx ** (-c)
            out[name] = dict(asymptote=round(float(A), 4), exponent=round(float(c), 3), next_doubling_gain=round(float(f(2.0) - f(1.0)), 4), to_asymptote=round(float(A - f(1.0)), 4),
                             rmse=round(float(np.sqrt(np.mean((f(x) - y) ** 2))), 4), asymptote_at_bound=bool(A > .999))
        except Exception as ex:
            out[name] = dict(failed=type(ex).__name__)
    return out


def va_rows(task):
    t0 = time.time()
    try:
        from sklearn.metrics import roc_auc_score
        d = C.frame(task); bank, y, groups, fam = d["bank"], d["y"], d["groups"], d["family"]; ug = np.unique(groups)
        rng = np.random.default_rng(int(hashlib.sha256(f"va-rows|{task}".encode()).hexdigest()[:8], 16)); pts = []
        for fr in FRACS:
            for r in range(N_DRAW):
                perm = rng.permutation(ug); cnt = np.cumsum([np.sum(groups == g) for g in perm]); keep = set(perm[: int(np.searchsorted(cnt, fr * len(y))) + 1]); m = np.array([g in keep for g in groups])
                if len(np.unique(y[m])) < 2 or len(np.unique(groups[m])) < 10: continue
                pts.append(dict(fraction=fr, draw=r, n_rows=int(m.sum()), auc=round(float(roc_auc_score(y[m], C.fit_va_oof(bank[m], y[m], groups[m], fam, (0,))[0])), 4)))
        pts.append(dict(fraction=1.0, draw=0, n_rows=int(len(y)), auc=round(float(roc_auc_score(y, C.fit_va_oof(bank, y, groups, fam, (0,))[0])), 4)))
        return task, dict(points=pts, n_rows=int(len(y)), n_columns=int(bank.shape[1]), seconds=round(time.time() - t0))
    except Exception as ex:
        import traceback
        return task, dict(failed=type(ex).__name__ + ": " + str(ex)[:200], trace=traceback.format_exc(limit=4)[-500:])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=3); a = ap.parse_args()
    res = json.load(open(OUT)) if OUT.exists() else {}
    # ---- stored sweeps of the full model
    S = json.load(open(FIG / "scaling_curves_llama8b.json")); res["full_ungrouped"] = {}
    for k, v in S.items():
        if len(v) >= 6: fs = sorted(v, key=float); res["full_ungrouped"][k] = dict(fractions=[float(f) for f in fs], auc=[v[f] for f in fs], reaches_full_data=max(map(float, fs)) >= .999, **fits([float(f) for f in fs], [v[f] for f in fs]))
    U = json.load(open(FIG / "u8_scaling_residual_curves.json")); res["full_grouped"] = {}; FR = dict(f125=.125, f25=.25, f50=.5, f100=1.0)
    for t, e in U.items():
        x = [FR[k] for k in e]; res["full_grouped"][t] = dict(fractions=x, full_alone=dict(auc=[round(e[k]["T_alone"], 4) for k in e], **fits(x, [e[k]["T_alone"] for k in e])),
                                                              articulated_plus_channels=round(e["f100"]["c_VA_NUIS"], 4),
                                                              gain_over_articulated=dict(value=[round(e[k]["PRIMARY_d_minus_c"]["estimate"], 4) for k in e], ci95=[[round(z, 4) for z in e[k]["PRIMARY_d_minus_c"]["ci95"]] for k in e]))
    json.dump(res, open(OUT, "w"), indent=1)
    # ---- articulated model against rows
    res.setdefault("va_rows", {}); todo = [t for t in TASKS if t not in res["va_rows"] or "failed" in res["va_rows"][t]]; print(time.strftime("%H:%M:%S"), "va_rows to run:", todo, flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, e in ex.map(va_rows, todo):
            res["va_rows"][task] = e; json.dump(res, open(OUT, "w"), indent=1); print(time.strftime("%H:%M:%S"), task, e.get("failed") or e["seconds"], flush=True)
    res["va_criteria"] = {}
    for t, e in res["va_rows"].items():
        if "failed" in e: continue
        fr = sorted({p["fraction"] for p in e["points"]}); mean = [float(np.mean([p["auc"] for p in e["points"] if p["fraction"] == f])) for f in fr]; e["curve"] = dict(fractions=fr, auc=[round(m, 4) for m in mean], **fits(fr, mean))
        lf = C.PE / "ladder" / f"ladder_{t}.json"
        if lf.exists():
            pts = [p for p in json.load(open(lf))["points"] if "auc_VA" in p]; ks = sorted({p["k"] for p in pts}); m = [float(np.mean([p["auc_VA"] for p in pts if p["k"] == k])) for k in ks]
            ks, m = ks + [e["n_columns"]], m + [mean[-1]]; res["va_criteria"][t] = dict(k=ks, auc=[round(x, 4) for x in m], last_step_gain=round(m[-1] - m[-2], 4), **{k: v for k, v in fits(ks, m).items() if k != "last_doubling_gain"})
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
    g = lambda e, k: e.get(k, {}).get("next_doubling_gain", float("nan")) if isinstance(e.get(k), dict) else float("nan")
    print("\nfull model, ungrouped sweeps (shapes only):")
    for k, e in res["full_ungrouped"].items(): print("  %-52s points %2d at full %.3f | last doubling %s | next doubling: free %+.4f, c=.5 %+.4f" % (k, e["n_points"], e["at_full"], ("%+.4f" % e["last_doubling_gain"]) if "last_doubling_gain" in e else "  -   ", g(e, "free_exponent"), g(e, "exponent_half")))
    print("full model, grouped rerun:")
    for t, e in res["full_grouped"].items(): print("  %-16s alone %s | last doubling %+.4f | next doubling: free %+.4f, c=.5 %+.4f | gain over articulated + channels %s" % (t, e["full_alone"]["auc"], e["full_alone"]["last_doubling_gain"], g(e["full_alone"], "free_exponent"), g(e["full_alone"], "exponent_half"), e["gain_over_articulated"]["value"]))
    print("articulated model against rows:")
    for t, e in res["va_rows"].items():
        if "curve" in e: c = e["curve"]; print("  %-32s rows %5d | %s | last doubling %+.4f | next doubling: free %+.4f, c=.5 %+.4f" % (t, e["n_rows"], c["auc"], c.get("last_doubling_gain", float("nan")), g(c, "free_exponent"), g(c, "exponent_half")))
    print("articulated model against criteria:")
    for t, e in res["va_criteria"].items(): print("  %-32s k %s | %s | last step %+.4f" % (t, e["k"], e["auc"], e["last_step_gain"]))


if __name__ == "__main__":
    main()
