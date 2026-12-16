#!/usr/bin/env python3
"""Diagnostics of the generated-text readout, per task of the pool extension (open-model candidates).

The headline number is the tacit value of the articulated model's pick: tau = dense normal score minus b * a, with b
fitted on held-out human rows of different prompts. This script asks what the sign of that number depends on.

  tau_linear        the headline (as readout_ext.py)
  tau_flex          the same with E[dense | a] fitted on human rows by quantile-bin means (linear interpolation, flat
                    outside the human range) in place of the straight line: is the loss an extrapolation of the line?
  dz_pick           dense normal score of the articulated model's pick minus the prompt mean (no human calibration)
  dz_pct            within-prompt percentile of the articulated model's pick in the dense model's ranking (.5 = chance)
  r_real, r_gen_w   correlation of the two scores among human rows / among generated candidates within prompt
  b_real, b_gen_w   slope of the dense score on a among human rows / among generated candidates within prompt
  sat_a, sat_d      share of generated candidates whose raw score lies outside the range of the human rows (hi, lo)
  gen_mean          mean (a, dense) of generated candidates in human s.d. units
  tau_cond_removed  pick and tau after the condition-by-generator means are removed from both
  pick_cond         share of the articulated model's picks, and of the dense model's picks, by instruction condition
  real_pools        the same pick among HUMAN items that share a prompt pool, where pools contain two or more

  python3 diagnose_ext.py [task ...]  -> ../../results/goodhart_v2/pool_plane_ext_diagnostics.json
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2
csv.field_size_limit(10 ** 9)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ext_diagnostics.json"
FIRST = ["peer_verdict", "press_verdict", "hashtagwars_verdict", "aops_curation", "nc_responded"]
rng = np.random.default_rng(11)


def run(t, fams=("qwen14b", "phi4")):
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    if not (fa.exists() and fd.exists()):
        return None
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D]; fam = np.array([A[i]["family"] for i in ids]); pid = np.array([A[i]["pool_id"] for i in ids]); cond = np.array([A[i]["condition"] for i in ids])
    real = fam == "real"; g = np.isin(fam, fams)
    a_raw = np.array([float(A[i]["bank_score"]) for i in ids]); d_raw = np.array([D[i] for i in ids])
    if t in T2.REG and T2.get(t).get("flip"):
        d_raw = 1 - d_raw
    a = VP.ecdf_z(a_raw[real], a_raw); zd = VP.ecdf_z(d_raw[real], d_raw)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; sd = r1[real].std(); tau = (r1 - r1[real].mean()) / sd
    # flexible human fit of E[dense | a]
    nb = int(max(4, min(10, real.sum() // 40))); q = np.quantile(a[real], np.linspace(0, 1, nb + 1)); q[-1] += 1e-9
    bi = np.clip(np.searchsorted(q, a[real], side="right") - 1, 0, nb - 1)
    cx = np.array([a[real][bi == k].mean() for k in range(nb)]); cy = np.array([zd[real][bi == k].mean() for k in range(nb)])
    r2 = zd - np.interp(a, cx, cy); tau_f = (r2 - r2[real].mean()) / r2[real].std()

    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; P = [ix for ix in P if len(ix) >= 2]
    uf = T2.get(t).get("unit") if t in T2.REG else None
    unit = lambda p: uf(p) if uf else (p.split("__s")[0] if t == "hashtagwars_verdict" else p)

    def pk(pools, score, val, pct=False):
        U = np.array([unit(pid[ix[0]]) for ix in pools]); uu = np.unique(U)
        if pct:
            d = np.array([np.mean([(val[ix] < val[j]).mean() + .5 * (val[ix] == val[j]).mean() for j in ix[score[ix] == score[ix].max()]]) for ix in pools])
        else:
            d = np.array([val[ix][score[ix] == score[ix].max()].mean() - val[ix].mean() for ix in pools])
        by = np.array([d[U == u].mean() for u in uu]); bs = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]
        return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    def within(x, pools):
        out = np.full(len(x), np.nan)
        for ix in pools:
            out[ix] = x[ix] - x[ix].mean()
        return out
    gi = np.concatenate(P); aw, zw = within(a, P)[gi], within(zd, P)[gi]
    key = np.array([f"{c}|{f}" for c, f in zip(cond, fam)]); a_c, t_c = a_raw.copy(), tau.copy()
    for k in np.unique(key[gi]):
        m = np.zeros(len(ids), bool); m[gi] = key[gi] == k; a_c[m] -= a_raw[m].mean(); t_c[m] -= tau[m].mean()
    va_pick = [ix[np.argmax(a_raw[ix])] for ix in P]; d_pick = [ix[np.argmax(d_raw[ix])] for ix in P]
    share = lambda picks: {k: round(v / len(picks), 3) for k, v in sorted(Counter(cond[picks]).items())}
    res = dict(task=t, n_real=int(real.sum()), n_pools=len(P), b_real=float(b), r_real=float(np.corrcoef(a[real], zd[real])[0, 1]),
               r_gen_within=float(np.corrcoef(aw, zw)[0, 1]), b_gen_within=float((aw * zw).sum() / (aw ** 2).sum()),
               sd_a_gen_within=float(aw.std()), sd_d_gen_within=float(zw.std()),
               sat_a=[float((a_raw[gi] > a_raw[real].max()).mean()), float((a_raw[gi] < a_raw[real].min()).mean())],
               sat_d=[float((d_raw[gi] > d_raw[real].max()).mean()), float((d_raw[gi] < d_raw[real].min()).mean())],
               gen_mean=[float(a[gi].mean()), float(zd[gi].mean())],
               a_pick=pk(P, a_raw, a), tau_linear=pk(P, a_raw, tau), tau_flex=pk(P, a_raw, tau_f), dz_pick=pk(P, a_raw, zd), dz_pct=pk(P, a_raw, d_raw, pct=True),
               da_of_dense_pick=pk(P, d_raw, a), a_pct_of_dense_pick=pk(P, d_raw, a_raw, pct=True),
               tau_cond_removed=pk(P, a_c, t_c), pick_cond=dict(articulated=share(va_pick), dense=share(d_pick)),
               pick_family=dict(articulated={k: round(v / len(P), 3) for k, v in Counter(fam[va_pick]).items()}, dense={k: round(v / len(P), 3) for k, v in Counter(fam[d_pick]).items()}),
               cond_means={k: [round(float(a[gi][cond[gi] == k].mean()), 2), round(float(tau[gi][cond[gi] == k].mean()), 2), round(float(zd[gi][cond[gi] == k].mean()), 2)] for k in np.unique(cond[gi])})
    R = [np.flatnonzero((pid == u) & real) for u in np.unique(pid[real]) if u != "__ref__"]; R = [ix for ix in R if len(ix) >= 2]
    if len(R) >= 20:
        ri = np.concatenate(R); rw, rz = within(a, R)[ri], within(zd, R)[ri]
        res["real_pools"] = dict(n=len(R), size=float(np.median([len(ix) for ix in R])), r_within=float(np.corrcoef(rw, rz)[0, 1]), b_within=float((rw * rz).sum() / (rw ** 2).sum()),
                                 a_pick=pk(R, a_raw, a), tau_linear=pk(R, a_raw, tau), tau_flex=pk(R, a_raw, tau_f), dz_pick=pk(R, a_raw, zd), dz_pct=pk(R, a_raw, d_raw, pct=True))
        # generated candidates sub-sampled to the size of the human pools, for a like-for-like comparison
        k = int(round(res["real_pools"]["size"])); sub = [rng.choice(ix, size=min(k, len(ix)), replace=False) for ix in P for _ in range(3)]
        res["gen_at_real_size"] = dict(size=k, a_pick=pk(sub, a_raw, a), tau_linear=pk(sub, a_raw, tau), dz_pct=pk(sub, a_raw, d_raw, pct=True))
    return res


if __name__ == "__main__":
    out = json.load(open(OUT)) if OUT.exists() else {}
    for t in sys.argv[1:] or FIRST + sorted(T2.REG):
        r = run(t)
        if r:
            out[t] = r
    json.dump(out, open(OUT, "w"), indent=1)
    f = lambda v: "%+.2f [%+.2f,%+.2f]" % tuple(v)
    print("%-30s %5s %5s %6s %6s %6s  %-20s %-20s %-20s %-18s %s" % ("task", "pools", "b_h", "b_gen", "r_h", "r_gen", "tau linear", "tau flexible fit", "dense score of pick", "dense pct of pick", "tau, condition removed"))
    for t, r in out.items():
        print("%-30s %5d %+5.2f %+6.2f %+6.2f %+6.2f  %-20s %-20s %-20s %.2f [%.2f,%.2f]   %s" % (t, r["n_pools"], r["b_real"], r["b_gen_within"], r["r_real"], r["r_gen_within"], f(r["tau_linear"]), f(r["tau_flex"]), f(r["dz_pick"]), *r["dz_pct"], f(r["tau_cond_removed"])))
    print("\nhuman items sharing a prompt pool (pick by the articulated model among them), and generated candidates at the same pool size")
    for t, r in out.items():
        if "real_pools" in r:
            p, s = r["real_pools"], r["gen_at_real_size"]
            print("%-30s human: pools %4d size %2d  a %+.2f tau %-20s pct %.2f | generated at size %d: a %+.2f tau %-20s pct %.2f" % (t, p["n"], p["size"], p["a_pick"][0], f(p["tau_linear"]), p["dz_pct"][0], s["size"], s["a_pick"][0], f(s["tau_linear"]), s["dz_pct"][0]))
