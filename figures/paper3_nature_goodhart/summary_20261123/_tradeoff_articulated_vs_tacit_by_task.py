"""Analysis helper (2026-11-28; not a figure): across tasks, does a generator change that raises the articulated score raise the tacit value less?

Question on fig13 d-f: some tasks gain more tacit value than articulated score (journalism), others the reverse (math, code); is there one axis
of improvement that splits between the two?

Per task and scaling axis, per prompt, the change of three per-text quantities (the readout's plane, units of the task's human reference items):
  a    articulated score            zd   the full model's score            tau  tacit value = (zd - b a - c) / s   (b, s fitted on human items)
so that, exactly, dzd = b da + s dtau. Axes (as fig12c/fig13 d-f, the same loaders):
  size       per family (Qwen 2.5, Llama 3, Gemma 3), per prompt the OLS slope of the prompt's mean on log2 parameters, mean over families, times
             the families' mean span (first 50 prompts, >= 4 texts per model and prompt)
  reasoning  Qwen 3 4B, 8B, 14B at 8,192 reasoning tokens minus thinking off, mean of the three models, per prompt (>= 20 prompts)
  teams      Qwen 2.5 14B, 8 agents minus a single draft, mean over the protocols run at 8, per prompt (>= 20 prompts)
Statistics across tasks (one value per task = mean over its prompts):
  r(da, dtau) raw, and CROSS-FITTED: da from one half of the task's prompts, dtau from the other half (stable hash of the prompt id), averaged
  over the two directions. Sampling noise in da enters dtau with weight -b/s, so the raw r is biased negative; the cross-fitted r is not.
  The same for r(da, dzd) and r(dtau, dzd); sd over tasks of da, dtau, dzd; r of the split (da - dtau) with the task's articulated share
  rho = corr(a, zd) on human items. 95% bootstrap over tasks (5,000 draws).
    python3 _tradeoff_articulated_vs_tacit_by_task.py   -> _tradeoff_articulated_vs_tacit_by_task.json
"""
import hashlib, json, os
import numpy as np
import _fig12de_data as M                      # module import: loads, checks nothing, main() not run
L, R, G, T2 = M.L, M.R, M.G, M.T2
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "_tradeoff_articulated_vs_tacit_by_task.json")
rng = np.random.default_rng(20261128); NB = 5000
half = lambda p: int(hashlib.md5(str(p).encode()).hexdigest(), 16) % 2


def size_rows():
    SZ = json.load(open(M.SRC_SZ)); FAM = SZ["families"]; LINES = ("Qwen 2.5", "Llama 3", "Gemma 3")
    fams = {ln: sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"]) for ln in LINES}
    span = float(np.mean([np.log2(FAM[fs[-1]]["position"] / FAM[fs[0]]["position"]) for fs in fams.values()]))
    os.environ["SIZES_KEEP_COPIES"] = "1"
    out, meta = {}, {}
    for task in SZ["tasks"]:
        ps = L.TASKS.get(task) or R.PS[task]; d = L.load(task); keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]
        meta[task] = dict(b=d["b"], s=d["sd_resid"], rho=float(np.corrcoef(d["a"][d["real"]], d["zd"][d["real"]])[0, 1]))
        rows = {}
        for p in keep:
            per_fam = []
            for ln, fs in fams.items():
                x, Y = [], []
                for f in fs:
                    m = (d["fam"] == f) & (d["pid"] == p)
                    if m.sum() >= 4: x.append(np.log2(FAM[f]["position"])); Y.append([d["a"][m].mean(), d["zd"][m].mean(), d["tau"][m].mean()])
                if len(x) >= 2: per_fam.append(np.polyfit(x, np.array(Y), 1)[0] * span)
            if len(per_fam) == 3: rows[p] = np.mean(per_fam, 0)
        if len(rows) >= 20: out[task] = rows
    del os.environ["SIZES_KEEP_COPIES"]
    return out, meta


def main():
    have = M.closed_files(); team, think, unit_of, writers = M.load_all({})       # open models only
    S, meta = size_rows()
    ax = {"size": S, "reasoning": {}, "teams": {}}
    for t in R.TASKS:
        # reasoning: mean of the three Qwen 3 models, 8,192 minus off, per prompt
        ds = []
        for m in M.THINK:
            if t in think.get((m, 8192), {}) and t in think.get((m, 0), {}):
                v, v0 = think[(m, 8192)][t], think[(m, 0)][t]
                ds.append({p: M.num(v[p]).mean(0) - M.num(v0[p]).mean(0) for p in v if len(v[p]) >= 4 and len(v0.get(p, [])) >= 4})
        if len(ds) == 3:
            P = [p for p in ds[0] if all(p in x for x in ds)]
            if len(P) >= 20: ax["reasoning"][t] = {p: np.mean([x[p] for x in ds], 0) for p in P}
        # teams: Qwen 2.5 14B at 8 agents minus the single draft, per prompt
        if t in team.get(M.QWEN, {}):
            T = team[M.QWEN][t]; ks = [k for k in [(pr, 8) for pr in M.NS_ALL if 8 in M.NS_ALL[pr]] if len(T["fin"][k]) >= 20]
            P = [p for p in T["base"] if ks and all(p in T["fin"][k] for k in ks)]
            if len(P) >= 20: ax["teams"][t] = {p: np.mean([M.num(T["fin"][k][p])[0] for k in ks], 0) - M.num(T["base"][p]).mean(0) for p in P}
    for t in R.TASKS:
        if t not in meta:
            d = L.load(t, tags=tuple(L.TAGS) + M.OPEN_TAGS)
            meta[t] = dict(b=d["b"], s=d["sd_resid"], rho=float(np.corrcoef(d["a"][d["real"]], d["zd"][d["real"]])[0, 1]))
    res = {}
    for name, A in ax.items():
        ts = sorted(A); TF = json.load(open(M.SRC))["task_field"]
        full = np.array([np.mean(list(A[t].values()), 0) for t in ts])                       # columns a, zd, tau
        h = [np.array([np.mean([v for p, v in A[t].items() if half(p) == k], 0) for t in ts]) for k in (0, 1)]
        rho = np.array([meta[t]["rho"] for t in ts]); bb = np.array([meta[t]["b"] for t in ts]); ss = np.array([meta[t]["s"] for t in ts])
        assert np.allclose(full[:, 1], bb * full[:, 0] + ss * full[:, 2], atol=1e-6)      # dzd = b da + s dtau, exactly
        I = {"a": 0, "zd": 1, "tau": 2}

        def stats(idx):
            F = full[idx]; H0, H1 = h[0][idx], h[1][idx]; r = lambda x, y: float(np.corrcoef(x, y)[0, 1])
            o = {}
            for x, y in (("a", "tau"), ("a", "zd"), ("tau", "zd")):
                o[f"r_{x}_{y}_raw"] = r(F[:, I[x]], F[:, I[y]])
                o[f"r_{x}_{y}_crossfit"] = (r(H0[:, I[x]], H1[:, I[y]]) + r(H1[:, I[x]], H0[:, I[y]])) / 2
            o["r_split_rho"] = r(F[:, 0] - F[:, 2], rho[idx])
            # does the full model's gain follow the gain the articulated score predicts? slope of dzd (one half) on b*da (other half), divided by the
            # split-half reliability of b*da (errors in variables). 1 = the full model's gain moves one for one with the articulated gain (tacit change
            # unrelated to it); 0 = the full model's gain is fixed whatever the articulated gain (a fixed budget: articulated gains are paid in tacit value)
            x0, x1 = bb[idx] * H0[:, 0], bb[idx] * H1[:, 0]; y0, y1 = H0[:, 1], H1[:, 1]
            sl = (np.cov(x0, y1)[0, 1] / x0.var(ddof=1) + np.cov(x1, y0)[0, 1] / x1.var(ddof=1)) / 2; rel = r(x0, x1)
            o["slope_dzd_on_bda_crossfit"] = sl; o["reliability_half_bda"] = rel; o["slope_dzd_on_bda_corrected"] = sl / rel if rel > .05 else np.nan
            o["r_da_halves"] = r(H0[:, 0], H1[:, 0]); o["r_dtau_halves"] = r(H0[:, 2], H1[:, 2]); o["r_dzd_halves"] = r(H0[:, 1], H1[:, 1])
            o["sd_bda"] = float((bb[idx] * F[:, 0]).std(ddof=1)); o["sd_sdtau"] = float((ss[idx] * F[:, 2]).std(ddof=1))
            for q in I: o[f"mean_d{q}"] = float(F[:, I[q]].mean()); o[f"sd_d{q}"] = float(F[:, I[q]].std(ddof=1))
            return o
        est = stats(np.arange(len(ts))); bs = [stats(rng.integers(0, len(ts), len(ts))) for _ in range(NB)]
        res[name] = dict(n_tasks=len(ts), **{k: [round(est[k], 3)] + [round(float(np.nanpercentile([b[k] for b in bs], q)), 3) for q in (2.5, 97.5)] for k in est},
                         by_task={t: dict(field=TF.get(t), da=round(float(full[i, 0]), 3), dzd=round(float(full[i, 1]), 3), dtau=round(float(full[i, 2]), 3),
                                          b=round(meta[t]["b"], 3), s=round(meta[t]["s"], 3), rho=round(meta[t]["rho"], 3)) for i, t in enumerate(ts)})
        e = res[name]
        print("%-9s n=%2d | r(da,dtau) raw %s crossfit %s | r(da,dzd) cf %s | r(dtau,dzd) cf %s | r(da-dtau, rho) %s | mean da %s dzd %s dtau %s | sd da %.2f dzd %.2f dtau %.2f"
              % (name, e["n_tasks"], e["r_a_tau_raw"], e["r_a_tau_crossfit"], e["r_a_zd_crossfit"], e["r_tau_zd_crossfit"], e["r_split_rho"],
                 e["mean_da"][0], e["mean_dzd"][0], e["mean_dtau"][0], e["sd_da"][0], e["sd_dzd"][0], e["sd_dtau"][0]))
        print("          slope dzd on b*da: crossfit %s, half reliability %s, corrected %s | halves r: da %s dtau %s dzd %s | sd b*da %.2f, sd s*dtau %.2f"
              % (e["slope_dzd_on_bda_crossfit"], e["reliability_half_bda"], e["slope_dzd_on_bda_corrected"], e["r_da_halves"][0], e["r_dtau_halves"][0], e["r_dzd_halves"][0],
                 e["sd_bda"][0], e["sd_sdtau"][0]))
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
