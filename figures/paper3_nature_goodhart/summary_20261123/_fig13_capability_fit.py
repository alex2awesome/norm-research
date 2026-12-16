"""One capability score per generator, and the slopes of the generators' levels on it: the x axis and the numbers of fig13 d in the capability
version (2026-11-28); not a figure.

2026-11-28: a latent capability score on the x axis, in the spirit of observational scaling laws, with every model that was run in d, not only
the first five.

SCALE   The Epoch Capabilities Index (ECI): a published latent capability score, one number per model with a 95% interval, fitted across many benchmarks
        with an item-response model (https://epoch.ai/data/eci_scores.csv, 263 models, read 2026-11-28). It lists every closed-weight generator and half
        of the open-weight ones.
NOT LISTED  For a generator the index does not list, the ECI value is PREDICTED from public benchmark tables through reference models that have both:
          leaderboard link   ECI = a + b * log(average of the Hugging Face Open LLM Leaderboard v2, six benchmarks, frozen 2025), fitted on the reference
                             models with both (27; ECI 74 to 129);
          component link     ECI = a_c + b_c * logit(score) for GPQA Diamond and for LiveCodeBench as Artificial Analysis reports them (read 2026-11-28),
                             fitted on the reference models with an ECI below REF_HI (the relation flattens above; every model to place is below 135);
                             the two predictions are averaged with weights 1 / residual variance;
          a model in both tables gets the mean of the two links.
ERROR   Leave-one-out on the reference models: drop the model from the fit, predict it, compare with its ECI. The root-mean-square error of the link(s)
        used is the model's standard error in the bootstrap of the slopes (a listed model: its ECI interval).
REJECTED  Low-rank (PCA) imputation of the ECI column over all benchmark columns at once (Ruan, Maddison and Hashimoto 2024): leave-one-out error 10 to 16
        points with a bias of +13 for models that only the leaderboard lists (the tables barely overlap, so the fill is pulled to the column mean).
NOT USED  LMArena text ratings: human preference votes, the kind of outcome on the figure's y axis. They are a second, independent x axis in the
        sensitivity readout (generators with a rating, nothing predicted).
VARIANTS  Where a source lists a model at several reasoning settings we take the highest value (the model as benchmarked at its best listed setting; the
        texts of panel d were written at the settings of our runs). Dated versions of reference models are matched by date (PICK). Two precision entries
        of one official repository on the leaderboard are averaged.

Sources: capability_sources_20261128/ (tables collected 2026-11-28; each value carries its page and a verbatim snippet; raw Epoch and Arena tables in raw/).
    python3 _fig13_capability_fit.py     -> _fig13_capability.json  (needs _fig13_capability_data.json: python3 _fig13_capability_data.py)
"""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "capability_sources_20261128")
OUT = os.path.join(HERE, "_fig13_capability.json"); LEVELS = os.path.join(HERE, "_fig13_capability_data.json")
REF_HI = 150.0; NBOOT = 4000; SEED = 20261128 + 13; Q = ("a", "tau")
G_, L_ = "aa_gpqa_diamond", "aa_livecodebench"
# dated versions of reference models: key -> text the chosen entry's name must contain ('|' at the end: the name must END there)
PICK = {"eci": {"gpt4o": "Aug 2024", "claude35sonnet": "October 2024", "gemini15pro": "Sept 2024", "deepseek_v3": "DeepSeek-V3|", "mistral_large2": "Jul 2024"},
        "aa": {"gpt4o": "Aug '24", "mistral_large2": "Jul '24"},
        "arena": {"gpt4o": "2024-08-06", "claude35sonnet": "20241022", "gemini15pro": "(002)", "deepseek_v3": "DeepSeek-V3|", "mistral_large2": "2407", "llama31_405b": "BF16"}}
DROP = {("openllm", "mistral_large2")}                                  # the leaderboard lists the 2411 version only; the index and Artificial Analysis the July 2024 one
# extra reference models at the low end. Leaderboard rows (openllm_extra_parsed.json): key -> name in the Epoch table
EXTRA_LB = {"llama3_8b": "Llama 3-8B", "llama3_70b": "Llama 3-70B", "phi3mini": "phi-3-mini 3.8B", "phi3small": "phi-3-small 7.4B", "phi3medium": "phi-3-medium 14B", "phi2": "Phi-2",
            "mistral7b_v01": "Mistral 7B v0.1", "gemma7b": "Gemma 7B", "gemma2b": "Gemma 2B", "coder14b": "Qwen2.5-Coder-14B", "coder7b": "Qwen2.5-Coder (7B)", "mixtral8x7b": "Mixtral 8x7B",
            "mixtral8x22b": "Mixtral 8x22B", "nemo": "Mistral NeMo", "llama2_7b": "Llama 2-7B", "llama2_13b": "Llama 2-13B", "llama2_70b": "Llama 2-70B", "falcon7b": "Falcon-7B", "yi6b": "Yi 6B"}
# Artificial Analysis rows (aa_lowend_anchors.json): key[@date] -> name in the Epoch table
EXTRA_AA = {"llama3_8b": "Llama 3-8B", "llama3_70b": "Llama 3-70B", "llama32_90b": "Llama 3.2 90B", "llama2_7b": "Llama 2-7B", "llama2_13b": "Llama 2-13B", "llama2_70b": "Llama 2-70B",
            "mixtral8x7b": "Mixtral 8x7B", "mixtral8x22b": "Mixtral 8x22B", "mistral_large_2402": "Mistral Large", "phi3mini": "phi-3-mini 3.8B", "gpt35turbo": "GPT-3.5 Turbo (Jan 2024)",
            "claude3haiku": "Claude 3 Haiku", "claude3sonnet": "Claude 3 Sonnet", "claude3opus": "Claude 3 Opus", "gemini15flash@May": "Gemini 1.5 Flash (May 2024)",
            "gemini15flash@Sep": "Gemini 1.5 Flash (Sep 2024)", "coder7b": "Qwen2.5-Coder (7B)", "gpt4turbo": "GPT-4 Turbo (Apr 2024)"}
logit = lambda v: np.log(np.clip(v, .005, .995) / (1 - np.clip(v, .005, .995)))
TR = {"ol_average": np.log, G_: logit, L_: logit}


# ------------------------------------------------------------------ tables
def _pick(entries, sub):
    hit = [e for e in entries if (e["name_on_source"].endswith(sub[:-1]) if sub.endswith("|") else sub in e["name_on_source"])]
    assert len(hit) == 1, (sub, [e["name_on_source"] for e in entries]); return hit


def tables():
    """-> T[column][key] = value, CI[key] = 95% interval of the ECI, NAMES[column][key] = the source's name(s) of the entries used"""
    T, NAMES = {}, {}
    def put(col, key, entries, how):
        if not entries: return
        v = [float(e["value"]) for e in entries]; T.setdefault(col, {})[key] = float(how(v)); NAMES.setdefault(col, {})[key] = sorted({e["name_on_source"] for e in entries})
    one = lambda x: x[0] if len(x) == 1 else 1 / 0
    J = json.load(open(os.path.join(SRC, "epoch_arena", "epoch_eci.json")))["models"]
    for k, v in J.items(): put("eci", k, _pick(v, PICK["eci"][k]) if k in PICK["eci"] else v, one)
    J = json.load(open(os.path.join(SRC, "epoch_arena", "lmarena_text.json")))["models"]
    for k, v in J.items(): put("arena", k, _pick(v, PICK["arena"][k]) if k in PICK["arena"] else v, one)
    J = json.load(open(os.path.join(SRC, "openlb_livebench", "openllm_average.json")))["models"]
    for k, v in J.items():
        if ("openllm", k) not in DROP: put("ol_average", k, v, np.mean)                  # two precisions of one repository: the mean
    for c in (G_, L_):
        J = json.load(open(os.path.join(SRC, "aa", c + ".json")))["models"]
        for k, v in J.items(): put(c, k, _pick(v, PICK["aa"][k]) if (k in PICK["aa"] and len(v) > 1) else v, np.max)      # several reasoning settings: the highest
    # the raw tables: exact values (the collected files round the Arena rating), intervals, and the extra reference models
    E = {r["Model"]: r for r in csv.DictReader(open(os.path.join(SRC, "raw", "eci.csv"), encoding="utf-8", errors="replace"))}
    A = {r["model_name"]: r for r in json.load(open(os.path.join(SRC, "raw", "lm_overall.json")))}
    CI = {}
    for k, names in NAMES["eci"].items():
        r = E[names[0]]; assert abs(float(r["eci"]) - T["eci"][k]) < 1e-6, k; CI[k] = (float(r["eci_ci_low"]), float(r["eci_ci_high"]))
    for k, names in NAMES["arena"].items():
        assert abs(float(A[names[0]]["rating"]) - T["arena"][k]) < .01, k; T["arena"][k] = float(A[names[0]]["rating"])
    def eci_of(key, nm): T["eci"][key] = float(E[nm]["eci"]); CI[key] = (float(E[nm]["eci_ci_low"]), float(E[nm]["eci_ci_high"])); NAMES["eci"][key] = [nm]
    X = json.load(open(os.path.join(SRC, "openllm_extra_parsed.json")))
    for k, nm in EXTRA_LB.items():
        eci_of(k, nm); T["ol_average"][k] = float(np.mean([e["average"] for e in X[k]])); NAMES["ol_average"][k] = sorted({e["fullname"] for e in X[k]})
    X = json.load(open(os.path.join(SRC, "aa_lowend_anchors.json")))["evaluations"]
    for key, nm in EXTRA_AA.items():
        k, _, date = key.partition("@"); eci_of(key, nm)
        for c in (G_, L_):
            v = X[c[3:]]["models"].get(k) or []
            if date: v = [e for e in v if date in e["name_on_source"]]
            if k == "gpt35turbo": v = [e for e in v if e["name_on_source"] == "GPT-3.5 Turbo"]          # the undated entry (the 0613 one is the June 2023 model)
            if v: assert len(v) == 1, (key, c); T[c][key] = float(v[0]["value"]); NAMES[c][key] = [v[0]["name_on_source"]]
    return T, CI, NAMES


# ------------------------------------------------------------------ links from a benchmark table to the index
def _line(T, c, drop, hi):
    ks = [k for k in T["eci"] if k in T[c] and k != drop and (hi is None or T["eci"][k] < hi)]
    x = TR[c](np.array([T[c][k] for k in ks])); y = np.array([T["eci"][k] for k in ks]); co = np.polyfit(x, y, 1); r = y - np.polyval(co, x)
    return co, float(np.sqrt((r ** 2).sum() / (len(ks) - 2))), len(ks), (float(y.min()), float(y.max()))


def predict(T, k, drop=None):
    """-> dict(leaderboard=, components=, value=, route=) for model k from the tables that list it (None where none does)"""
    out = dict(leaderboard=None, components=None)
    if k in T["ol_average"]: co = _line(T, "ol_average", drop, None)[0]; out["leaderboard"] = float(np.polyval(co, np.log(T["ol_average"][k])))
    p, w = [], []
    for c in (G_, L_):
        if k in T[c]: co, s, _, _ = _line(T, c, drop, REF_HI); p.append(np.polyval(co, logit(T[c][k]))); w.append(1 / s ** 2)
    if p: out["components"] = float(np.average(p, weights=w))
    got = [v for v in (out["leaderboard"], out["components"]) if v is not None]
    out["value"] = float(np.mean(got)) if got else None
    out["route"] = "both" if len(got) == 2 else ("leaderboard" if out["leaderboard"] is not None else ("components" if got else None))
    return out


def leave_one_out(T):
    """-> {route: dict(rmse, bias, n, rows=[(key, eci, predicted)])}; 'both' = the mean of the two links on models in both tables"""
    R = dict(leaderboard=[], components=[], both=[])
    for k in T["eci"]:
        p = predict(T, k, drop=k)
        if p["leaderboard"] is not None: R["leaderboard"].append((k, T["eci"][k], p["leaderboard"]))
        if p["components"] is not None and T["eci"][k] < REF_HI: R["components"].append((k, T["eci"][k], p["components"]))
        if p["route"] == "both" and T["eci"][k] < REF_HI: R["both"].append((k, T["eci"][k], p["value"]))
    out = {}
    for route, rows in R.items():
        e = np.array([p - t for _, t, p in rows]); t = np.array([t for _, t, _ in rows])
        out[route] = dict(rmse=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), n=len(e), eci_range=[float(t.min()), float(t.max())],
                          rows=[(k, round(t_, 2), round(p_, 2)) for k, t_, p_ in sorted(rows, key=lambda r: r[1])])
    return out


def capability(T, CI, NAMES, keys):
    LOO = leave_one_out(T); C = {}
    for k in keys:
        if k in T["eci"]:
            C[k] = dict(x=T["eci"][k], listed=True, route="listed", se=(CI[k][1] - CI[k][0]) / 3.92, ci=list(CI[k]), name=NAMES["eci"][k][0])
        else:
            p = predict(T, k)
            if p["value"] is None: C[k] = None; continue
            se = LOO[p["route"]]["rmse"]
            C[k] = dict(x=p["value"], listed=False, route=p["route"], se=se, ci=[p["value"] - 1.96 * se, p["value"] + 1.96 * se], leaderboard=p["leaderboard"], components=p["components"],
                        used={c: (T[c][k], NAMES[c][k]) for c in ("ol_average", G_, L_) if k in T[c]})
        if k in T["arena"]: C[k]["arena"] = T["arena"][k]; C[k]["arena_name"] = NAMES["arena"][k][0]
    return C, LOO


# ------------------------------------------------------------------ slopes of the levels on capability
def _design(Y):
    nm, nt = Y.shape; rows = np.argwhere(np.isfinite(Y)); A = np.zeros((len(rows) + 1, nm + nt))
    A[np.arange(len(rows)), rows[:, 0]] = 1; A[np.arange(len(rows)), nm + rows[:, 1]] = 1; A[-1, :nm] = 1          # last row: model effects sum to zero
    return rows, A


def adjusted(YA, YT, rows, A, counts):
    """task-adjusted model means of both quantities for one bootstrap draw of the tasks (counts[t] = times task t was drawn):
    weighted least squares on level = task effect + model effect, reported at the mean effect of the drawn tasks -> (n_models, 2), or None"""
    nm, nt = YA.shape; w = np.sqrt(np.r_[counts[rows[:, 1]], 1.0]); B = np.c_[np.r_[YA[rows[:, 0], rows[:, 1]], 0], np.r_[YT[rows[:, 0], rows[:, 1]], 0]]
    seen = np.zeros(nm, bool); seen[rows[counts[rows[:, 1]] > 0, 0]] = True
    if not seen.all(): return None
    sol = np.linalg.lstsq(A * w[:, None], B * w[:, None], rcond=None)[0]
    return sol[:nm] + (counts[:, None] * sol[nm:]).sum(0) / counts.sum()


def apart_levels(LV, C, ms, YA, YT, rows, A, xkey="x"):
    """models kept out of every line (group judge_family): their levels adjusted with the task effects fitted on the models of the lines, so that adding them
    moves no other value. level of model m = mean over its tasks of (level[m, t] - task effect[t]) + mean task effect of all tasks"""
    nm, nt = YA.shape; B = np.c_[np.r_[YA[rows[:, 0], rows[:, 1]], 0], np.r_[YT[rows[:, 0], rows[:, 1]], 0]]
    te = np.linalg.lstsq(A, B, rcond=None)[0][nm:]; ti = {t: j for j, t in enumerate(LV["tasks"])}; out = {}
    for m, e in LV["models"].items():
        if e["group"] in ("open", "closed") or not C.get(m) or C[m].get(xkey) is None: continue
        j = np.array([ti[t] for t in e["by_task"]]); y = np.array([e["by_task"][t] for t in e["by_task"]])
        out[m] = dict(x=float(C[m][xkey]), level=[float(v) for v in (y - te[j]).mean(0) + te.mean(0)], n_tasks=len(j))
    return out


def _ols(x, y):
    co = np.polyfit(x, y, 1); return float(co[0]), float(co[1])


def readout(LV, C, xkey="x", sekey="se", per=10.0, perturb=True):
    """slopes (per `per` units of the capability axis) of the task-adjusted levels on capability, over all generators, open-weight and closed-weight;
    95% interval: bootstrap over tasks, and each generator's capability redrawn from its uncertainty when perturb"""
    ms = [m for m, e in LV["models"].items() if e["group"] in ("open", "closed") and C.get(m) and C[m].get(xkey) is not None]
    tasks = LV["tasks"]; ti = {t: j for j, t in enumerate(tasks)}
    YA = np.full((len(ms), len(tasks)), np.nan); YT = YA.copy()
    for i, m in enumerate(ms):
        for t, (a, tau) in LV["models"][m]["by_task"].items(): YA[i, ti[t]] = a; YT[i, ti[t]] = tau
    x = np.array([C[m][xkey] for m in ms]); se = np.array([C[m].get(sekey, 0.0) for m in ms]); grp = np.array([LV["models"][m]["group"] for m in ms])
    rows, A = _design(YA); SEL = {"all": np.ones(len(ms), bool), "open": grp == "open", "closed": grp == "closed"}
    P = adjusted(YA, YT, rows, A, np.ones(len(tasks)))

    def stats(xx, PP):
        o = {}
        for s, sel in SEL.items():
            sa, ia = _ols(xx[sel], PP[sel, 0]); st, it = _ols(xx[sel], PP[sel, 1])
            o[s] = dict(a=sa * per, tau=st * per, a_minus_tau=(sa - st) * per, ia=ia, it=it)
        return o
    est = stats(x, P); rng = np.random.default_rng(SEED); draws = []
    while len(draws) < NBOOT:
        cnt = np.bincount(rng.integers(0, len(tasks), len(tasks)), minlength=len(tasks)).astype(float); PP = adjusted(YA, YT, rows, A, cnt)
        if PP is None: continue
        draws.append(stats(x + (rng.normal(0, 1, len(x)) * se if perturb else 0), PP))
    out = dict(models=ms, x=[float(v) for v in x], adjusted={m: [float(P[i, 0]), float(P[i, 1])] for i, m in enumerate(ms)}, per=per, fit={},
               apart=apart_levels(LV, C, ms, YA, YT, rows, A, xkey))
    for s, sel in SEL.items():
        f = dict(n=int(sel.sum()), x_range=[float(x[sel].min()), float(x[sel].max())], intercept=dict(a=est[s]["ia"], tau=est[s]["it"]),
                 r=dict(a=float(np.corrcoef(x[sel], P[sel, 0])[0, 1]), tau=float(np.corrcoef(x[sel], P[sel, 1])[0, 1])))
        for k in ("a", "tau", "a_minus_tau"):
            b = np.array([d[s][k] for d in draws]); f[k] = [est[s][k], float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        # the fitted line with its band, on a grid over the selection's range (for drawing)
        gx = np.linspace(x[sel].min(), x[sel].max(), 25); f["grid"] = [float(v) for v in gx]
        for j, k in enumerate(("a", "tau")):
            ik = "i" + ("a" if k == "a" else "t"); xm = float(x[sel].mean()); E_ = est[s][ik] + est[s][k] / per * gx
            # band of the SLOPE: every draw's line is shifted to the estimate at the mean capability, so the band leaves out the shift in overall level that
            # comes with a different draw of tasks (tasks differ in level by far more than generators do)
            L = np.array([est[s][ik] + est[s][k] / per * xm + d[s][k] / per * (gx - xm) for d in draws])
            f["line_" + k] = dict(est=[float(v) for v in E_], lo=[float(v) for v in np.percentile(L, 2.5, 0)], hi=[float(v) for v in np.percentile(L, 97.5, 0)])
        out["fit"][s] = f
    # check: per task the slope over the generators that cover it, then the mean over tasks (no adjustment model)
    pt = {k: [] for k in Q}
    for j in range(len(tasks)):
        ok = np.isfinite(YA[:, j])
        if ok.sum() >= 8: pt["a"].append(_ols(x[ok], YA[ok, j])[0] * per); pt["tau"].append(_ols(x[ok], YT[ok, j])[0] * per)
    out["per_task_mean_slope"] = {k: float(np.mean(v)) for k, v in pt.items()}; out["per_task_share_positive"] = {k: float(np.mean(np.array(v) > 0)) for k, v in pt.items()}
    return out


def main():
    LV = json.load(open(LEVELS)); T, CI, NAMES = tables()
    keys = list(LV["models"]) + list(LV["pending"]); C, LOO = capability(T, CI, NAMES, keys)
    print("leave-one-out error of the predicted index (points):")
    for r, v in LOO.items(): print("  %-12s n %2d  rmse %4.1f  bias %+4.1f  (reference models with ECI %.0f to %.0f)" % (r, v["n"], v["rmse"], v["bias"], *v["eci_range"]))
    links = {c: dict(coef=[float(v) for v in _line(T, c, None, hi)[0]], resid_sd=_line(T, c, None, hi)[1], n=_line(T, c, None, hi)[2], eci_range=list(_line(T, c, None, hi)[3]))
             for c, hi in (("ol_average", None), (G_, REF_HI), (L_, REF_HI))}
    print("capability per generator:")
    for k in keys:
        c = C[k]; e = LV["models"].get(k)
        print("  %-13s %s" % (k, "no public score" if c is None else "%6.1f  %-11s se %4.1f  %s%s" % (c["x"], c["route"], c["se"], ("arena %.0f  " % c["arena"]) if "arena" in c else "",
                                                                                               ("levels a %+.2f tau %+.2f on %d tasks" % (e["adjusted"]["a"], e["adjusted"]["tau"], e["n_tasks"])) if e else "levels pending")))
    main_ = readout(LV, C)
    sens = dict(listed_only=readout(LV, {k: (v if (v and v["listed"]) else None) for k, v in C.items()}),
                no_capability_error=readout(LV, C, perturb=False),
                arena=readout(LV, {k: (dict(x=v["arena"], se=0.0) if (v and "arena" in v) else None) for k, v in C.items()}, per=100.0, perturb=False))
    for nm, R in (("main", main_),) + tuple(sens.items()):
        for s, f in R["fit"].items():
            print("  %-20s %-6s n %2d  per %g: articulated %+.3f (%+.3f to %+.3f)  tacit %+.3f (%+.3f to %+.3f)  difference %+.3f (%+.3f to %+.3f)  r %.2f / %.2f"
                  % (nm, s, f["n"], R["per"], *f["a"], *f["tau"], *f["a_minus_tau"], f["r"]["a"], f["r"]["tau"]))
        print("  %-20s per-task slopes, mean: articulated %+.3f tacit %+.3f; share of tasks with a positive slope %.2f / %.2f"
              % (nm, R["per_task_mean_slope"]["a"], R["per_task_mean_slope"]["tau"], R["per_task_share_positive"]["a"], R["per_task_share_positive"]["tau"]))
    out = dict(scale="Epoch Capabilities Index", retrieved="2026-11-28", ref_hi=REF_HI, links=links,
               leave_one_out={r: {k: v[k] for k in ("rmse", "bias", "n", "eci_range", "rows")} for r, v in LOO.items()},
               capability={k: v for k, v in C.items()}, readout=main_, sensitivity=sens, n_reference=dict(eci=len(T["eci"]), leaderboard=links["ol_average"]["n"], gpqa=links[G_]["n"], livecodebench=links[L_]["n"]),
               sources=dict(eci="https://epoch.ai/data/eci_scores.csv", leaderboard="https://huggingface.co/datasets/open-llm-leaderboard/contents",
                            components="https://artificialanalysis.ai (model pages)", arena="https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset (text, overall, published 2026-11-22)"))
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); print("wrote", OUT)


if __name__ == "__main__":
    main()
