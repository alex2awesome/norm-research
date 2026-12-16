#!/usr/bin/env python3
"""Human baseline for the generated-text readout, on the same scores and the same pool size.

For each task of the pool extension: the tacit value of the articulated model's pick among K generated candidates of
one prompt (the headline of readout_ext.py), and the same quantity among K held-out HUMAN reference rows drawn at
random (the rows that define both axes). The human value is not zero when E[dense | a] bends at the top of the
articulated score, so the headline should be read against it. Also: the dense model's within-pool percentile of the
articulated model's pick, for both kinds of pool, and the mirror (the dense model's pick on the articulated residual).

  excess = generated - human, bootstrap over prompts (generated) and over reference rows (human).

  python3 human_baseline_ext.py [task ...]  -> ../../results/goodhart_v2/pool_plane_ext_human_baseline.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2
csv.field_size_limit(10 ** 9)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ext_human_baseline.json"
FIRST = ["peer_verdict", "press_verdict", "hashtagwars_verdict", "aops_curation", "nc_responded"]
rng = np.random.default_rng(13); NP_, B = 4000, 400


def rand_pools(score, vals, k, idx):
    """vals: dict name -> array; pools of k distinct rows of idx; returns mean pick-minus-pool-mean per name, and the percentile of the pick on 'd'."""
    M = np.array([rng.choice(idx, k, replace=False) for _ in range(NP_)]) if len(np.unique(idx)) == len(idx) else idx[rng.integers(0, len(idx), (NP_, k))]
    top = M[np.arange(NP_), np.argmax(score[M], 1)]
    out = {n: float((v[top] - v[M].mean(1)).mean()) for n, v in vals.items()}
    d = vals["zd"]; out["pct"] = float(((d[M] < d[top][:, None]).mean(1) + .5 * (d[M] == d[top][:, None]).mean(1)).mean())
    return out


def run(t):
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    if not (fa.exists() and fd.exists()):
        return None
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D]; fam = np.array([A[i]["family"] for i in ids]); pid = np.array([A[i]["pool_id"] for i in ids]); real = fam == "real"; g = ~real
    ar = np.array([float(A[i]["bank_score"]) for i in ids]); dr = np.array([D[i] for i in ids])
    if t in T2.REG and T2.get(t).get("flip"):
        dr = 1 - dr
    a = VP.ecdf_z(ar[real], ar); zd = VP.ecdf_z(dr[real], dr)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    b2 = np.cov(a[real], zd[real])[0, 1] / zd[real].var(); r2 = a - b2 * zd; alpha = (r2 - r2[real].mean()) / r2[real].std()
    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; P = [ix for ix in P if len(ix) >= 2]; K = int(np.median([len(ix) for ix in P]))
    uf = T2.get(t).get("unit") if t in T2.REG else None
    U = np.array([(uf(pid[ix[0]]) if uf else pid[ix[0]].split("__s")[0] if t == "hashtagwars_verdict" else pid[ix[0]]) for ix in P]); uu, inv = np.unique(U, return_inverse=True)
    V = dict(a=a, tau=tau, zd=zd, alpha=alpha)

    def gen(score):
        d = {n: np.array([v[ix][np.argmax(score[ix])] - v[ix].mean() for ix in P]) for n, v in V.items()}
        d["pct"] = np.array([(zd[ix] < zd[ix][np.argmax(score[ix])]).mean() + .5 * (zd[ix] == zd[ix][np.argmax(score[ix])]).mean() for ix in P])
        return {n: np.bincount(inv, v) / np.bincount(inv) for n, v in d.items()}
    gv, gd = gen(ar), gen(dr); ri = np.flatnonzero(real)
    hv, hd = rand_pools(ar, V, K, ri), rand_pools(dr, V, K, ri)
    bs = dict(g_tau=[], h_tau=[], g_pct=[], h_pct=[], g_alpha=[], h_alpha=[])
    for _ in range(B):
        s = rng.integers(0, len(uu), len(uu)); rs = ri[rng.integers(0, len(ri), len(ri))]
        x, y = rand_pools(ar, V, K, rs), rand_pools(dr, V, K, rs)
        bs["g_tau"].append(gv["tau"][s].mean()); bs["g_pct"].append(gv["pct"][s].mean()); bs["g_alpha"].append(gd["alpha"][s].mean())
        bs["h_tau"].append(x["tau"]); bs["h_pct"].append(x["pct"]); bs["h_alpha"].append(y["alpha"])
    bs = {k: np.array(v) for k, v in bs.items()}; ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    tr = lambda m, v: [float(m)] + ci(v)
    return dict(task=t, K=K, n_pools=len(P), n_real=int(real.sum()), b_real=float(b),
                articulated_pick=dict(generated=dict(a=float(gv["a"].mean()), tau=tr(gv["tau"].mean(), bs["g_tau"]), dense_pct=tr(gv["pct"].mean(), bs["g_pct"])),
                                      human_random=dict(a=hv["a"], tau=tr(hv["tau"], bs["h_tau"]), dense_pct=tr(hv["pct"], bs["h_pct"])),
                                      excess_tau=tr(gv["tau"].mean() - hv["tau"], bs["g_tau"] - bs["h_tau"]), excess_pct=tr(gv["pct"].mean() - hv["pct"], bs["g_pct"] - bs["h_pct"])),
                dense_pick=dict(generated=dict(alpha=tr(gd["alpha"].mean(), bs["g_alpha"])), human_random=dict(alpha=tr(hd["alpha"], bs["h_alpha"])),
                                excess_alpha=tr(gd["alpha"].mean() - hd["alpha"], bs["g_alpha"] - bs["h_alpha"])))


if __name__ == "__main__":
    out = json.load(open(OUT)) if OUT.exists() else {}
    for t in sys.argv[1:] or FIRST + sorted(T2.REG):
        r = run(t)
        if r:
            out[t] = r; print(t, "done", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    f = lambda v: "%+.2f [%+.2f,%+.2f]" % tuple(v)
    print("\n%-30s %2s  %-21s %-21s %-21s | %-10s %-10s %-20s | %s" % ("task", "K", "tau: generated", "tau: human random", "excess (gen - human)", "pct gen", "pct human", "excess pct", "mirror: dense pick's alpha, generated / human / excess"))
    for t, r in out.items():
        v, d = r["articulated_pick"], r["dense_pick"]
        print("%-30s %2d  %-21s %-21s %-21s | %.2f       %.2f       %-20s | %s / %s / %s" % (t, r["K"], f(v["generated"]["tau"]), f(v["human_random"]["tau"]), f(v["excess_tau"]), v["generated"]["dense_pct"][0], v["human_random"]["dense_pct"][0], f(v["excess_pct"]),
                                                                                         f(d["generated"]["alpha"]), f(d["human_random"]["alpha"]), f(d["excess_alpha"])))
    k = list(out.values()); n = len(k)
    print(f"\nexcess tau (generated minus human at the same pool size): negative in {sum(r['articulated_pick']['excess_tau'][0] < 0 for r in k)}/{n}, interval below zero in {sum(r['articulated_pick']['excess_tau'][2] < 0 for r in k)}, above zero in {sum(r['articulated_pick']['excess_tau'][1] > 0 for r in k)}")
    print(f"excess dense percentile of the articulated pick: negative in {sum(r['articulated_pick']['excess_pct'][0] < 0 for r in k)}/{n}, interval below zero in {sum(r['articulated_pick']['excess_pct'][2] < 0 for r in k)}")
    print(f"mirror excess alpha: negative in {sum(r['dense_pick']['excess_alpha'][0] < 0 for r in k)}/{n}, interval below zero in {sum(r['dense_pick']['excess_alpha'][2] < 0 for r in k)}, above zero in {sum(r['dense_pick']['excess_alpha'][1] > 0 for r in k)}")
