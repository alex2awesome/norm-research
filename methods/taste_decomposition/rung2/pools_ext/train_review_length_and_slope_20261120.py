"""Review of G4 (2026-11-20): (1) level changes against the untuned drafts after removing what draft length predicts, two ways;
(2) within-prompt slope ratios with prompt-bootstrap intervals, seeds pooled, and the within-prompt spread of each score."""
import os, sys, json, csv
import numpy as np, pandas as pd
P = "/Users/spangher/Projects/stanford-research/norm-research/methods/taste_decomposition/rung2/pools_ext"; os.chdir(P); sys.path.insert(0, P)
import gen_spec as G, sizes_readout_lib as L
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(7)
T = {"so_accepted": "so", "mathse_bounty": "mathse_bounty", "bbc_mostread": "bbc"}; BASE = "tulu8b_sft__tr"; LABS = ("full", "crit", "random"); res = {}
def boot(v, B=4000):
    v = np.asarray(v, float); bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1); return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
for t, ps in T.items():
    d = L.load(t, tags=("tr1", "tr2")); first50 = [str(p["pool_id"]) for p in G.load_pools(ps)[:50]]
    n = {}
    for f in [BASE] + [f"{BASE}_{l}_s{s}" for l in LABS for s in (1, 2, 3)]:
        C = pd.read_csv(f"candidates_{ps}_{f}.csv", engine="python"); n.update(dict(zip(C.cand_id.astype(str), C.n_chars)))
    df = pd.DataFrame(dict(id=d["ids"], fam=d["fam"], pid=[str(x) for x in d["pid"]], a=d["a"], zd=d["zd"], tau=d["tau"]))
    df = df[df.pid.isin(first50) & df.fam.str.startswith(BASE)].copy(); df["ln"] = np.log(df.id.map(n).clip(lower=1)); df = df.dropna(subset=["ln"])
    e = {}
    # (1a) slope of each score on log length within prompt among UNTUNED drafts (Opus's adjustment); (1b) the same slope within prompt AND copy, all drafts pooled
    def wslope(sub, key, y):
        g = sub.groupby(key); x = sub.ln - g.ln.transform("mean"); yy = sub[y] - g[y].transform("mean"); return float((x * yy).sum() / (x * x).sum())
    un = df[df.fam == BASE]; s_un = {k: wslope(un, "pid", k) for k in ("a", "zd", "tau")}; df["cell"] = df.fam + "|" + df.pid; s_all = {k: wslope(df, "cell", k) for k in ("a", "zd", "tau")}
    e["length_slope_untuned"] = {k: round(v, 3) for k, v in s_un.items()}; e["length_slope_within_copy_and_prompt_all"] = {k: round(v, 3) for k, v in s_all.items()}
    base = un.groupby("pid")[["a", "zd", "tau", "ln"]].mean(); e["levels"] = {}
    for lab in LABS:
        per = []
        for s in (1, 2, 3):
            m = df[df.fam == f"{BASE}_{lab}_s{s}"].groupby("pid")[["a", "zd", "tau", "ln"]].mean(); per.append(m.reindex(base.index) - base)
        D = sum(per) / 3  # prompt-level mean over the three seeds
        row = {"log_length": boot(D.ln.dropna())}
        for k in ("a", "zd", "tau"):
            row[k] = dict(raw=boot(D[k].dropna()), adjusted_untuned_slope=boot((D[k] - s_un[k] * D.ln).dropna()), adjusted_pooled_slope=boot((D[k] - s_all[k] * D.ln).dropna()))
        e["levels"][lab] = row
    # (2) slope ratio of z_d on a within prompt, seeds pooled within label (centred within copy and prompt), bootstrap over prompts
    def ratio(sub, pids):
        num = den = 0.0; vz = []
        for p in pids:
            q = sub[sub.pid == p]
            for _, g in q.groupby("fam"):
                ac = g.a - g.a.mean(); zc = g.zd - g.zd.mean(); num += float((ac * zc).sum()); den += float((ac * ac).sum())
        return num / max(den, 1e-9) / d["b"]
    e["slope_ratio"] = {}; pids = np.array(first50); groups = {"untuned": df[df.fam == BASE]}
    for lab in LABS: groups[lab] = df[df.fam.str.startswith(f"{BASE}_{lab}_s")]
    # pre-index by prompt for speed
    idx = {g: {p: s for p, s in sub.groupby("pid")} for g, sub in groups.items()}
    def ratio_fast(g, ps_):
        num = den = 0.0
        for p in ps_:
            q = idx[g].get(p)
            if q is None: continue
            for _, gg in q.groupby("fam"):
                ac = gg.a.values - gg.a.values.mean(); zc = gg.zd.values - gg.zd.values.mean(); num += (ac * zc).sum(); den += (ac * ac).sum()
        return num / max(den, 1e-9) / d["b"]
    draws = {g: [] for g in groups}
    for _ in range(1000):
        bp = pids[rng.integers(0, len(pids), len(pids))]
        for g in groups: draws[g].append(ratio_fast(g, bp))
    for g in groups:
        sub = groups[g]; sd = sub.groupby(["fam", "pid"])[["a", "zd"]].std().mean()
        e["slope_ratio"][g] = dict(point=round(ratio_fast(g, pids), 3), ci=[round(float(np.percentile(draws[g], 2.5)), 3), round(float(np.percentile(draws[g], 97.5)), 3)], within_prompt_sd_a=round(float(sd.a), 3), within_prompt_sd_zd=round(float(sd.zd), 3))
    for g in ("full", "crit", "untuned"):
        dd = np.array(draws[g]) - np.array(draws["random"]); e["slope_ratio"][f"{g}_minus_coin"] = [round(float(ratio_fast(g, pids) - ratio_fast("random", pids)), 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    dd = np.array(draws["full"]) - np.array(draws["crit"]); e["slope_ratio"]["full_minus_crit"] = [round(float(ratio_fast("full", pids) - ratio_fast("crit", pids)), 3), round(float(np.percentile(dd, 2.5)), 3), round(float(np.percentile(dd, 97.5)), 3)]
    res[t] = e
    print(f"\n=== {t}: slope on log length, untuned within prompt {e['length_slope_untuned']}; pooled within copy and prompt {e['length_slope_within_copy_and_prompt_all']}")
    for lab in LABS:
        r = e["levels"][lab]; print(f"  {lab:6s} log length {r['log_length'][0]:+.2f} | " + " | ".join(f"{k}: raw {r[k]['raw'][0]:+.2f} [{r[k]['raw'][1]:+.2f},{r[k]['raw'][2]:+.2f}] adj(untuned) {r[k]['adjusted_untuned_slope'][0]:+.2f} [{r[k]['adjusted_untuned_slope'][1]:+.2f},{r[k]['adjusted_untuned_slope'][2]:+.2f}] adj(pooled) {r[k]['adjusted_pooled_slope'][0]:+.2f} [{r[k]['adjusted_pooled_slope'][1]:+.2f},{r[k]['adjusted_pooled_slope'][2]:+.2f}]" for k in ("a", "zd", "tau")))
    for g, v in e["slope_ratio"].items(): print("  slope ratio", g, v)
json.dump(res, open("../../results/goodhart_v2/train_cause_review_length_and_slope.json", "w"), indent=1)
