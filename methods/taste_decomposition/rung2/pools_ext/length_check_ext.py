#!/usr/bin/env python3
"""Robustness of the generated-text readout to text length, per task of the pool extension (open-model candidates).

For each task: the plane of readout_ext (a = articulated score, tau = dense score not explained by a, both in units of
the held-out human rows), then, among the generated candidates,
  r_len_a, r_len_dense   correlation of log length (characters of the scored text) with each model's score
  tau_raw                tacit value of the articulated model's pick minus its prompt's mean (the headline number)
  tau_len_removed        the same after log length is regressed out of tau among generated candidates
  tau_both_removed       ... and the pick is made on the articulated score with log length regressed out as well
  pick_len_pct           within-prompt length percentile of the articulated model's pick
Bootstrap over prompts (contest or week where pools are sub-samples of one).

  python3 length_check_ext.py [task ...]  -> ../../results/goodhart_v2/pool_plane_ext_length.json, prints a table
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2, score_bank_ext as E
csv.field_size_limit(10 ** 9)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ext_length.json"
FIRST = ["peer_verdict", "press_verdict", "hashtagwars_verdict", "aops_curation", "nc_responded"]
rng = np.random.default_rng(7)


def run(t):
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    if not (fa.exists() and fd.exists()):
        return None
    items = E.load_items(t, ["qwen14b", "phi4"]); L = {it["id"]: max(len(it["text"]), 1) for it in items}
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D and i in L]; fam = np.array([A[i]["family"] for i in ids]); pid = np.array([A[i]["pool_id"] for i in ids]); real = fam == "real"
    a_raw = np.array([float(A[i]["bank_score"]) for i in ids]); d_raw = np.array([D[i] for i in ids]); ln = np.log(np.array([L[i] for i in ids], float))
    if t in T2.REG and T2.get(t).get("flip"):
        d_raw = 1 - d_raw
    a = VP.ecdf_z(a_raw[real], a_raw); zd = VP.ecdf_z(d_raw[real], d_raw)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std(); g = ~real

    def resid(v):
        out = v.copy(); out[g] = v[g] - np.polyval(np.polyfit(ln[g], v[g], 1), ln[g]); return out
    a2, t2 = resid(a), resid(tau)
    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; P = [ix for ix in P if len(ix) >= 2]
    uf = T2.get(t).get("unit") if t in T2.REG else None
    U = np.array([(uf(pid[ix[0]]) if uf else pid[ix[0]].split("__s")[0] if t == "hashtagwars_verdict" else pid[ix[0]]) for ix in P]); uu = np.unique(U)

    def pk(score, val):
        d = np.array([val[ix][score[ix] == score[ix].max()].mean() - val[ix].mean() for ix in P]); by = np.array([d[U == u].mean() for u in uu])
        bs = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]
        return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    c = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    return dict(task=t, n_pools=len(P), len_median_real=float(np.median(np.exp(ln[real]))), len_median_generated=float(np.median(np.exp(ln[g]))),
                r_len_a_real=c(ln[real], a[real]), r_len_dense_real=c(ln[real], zd[real]), r_len_a=c(ln[g], a[g]), r_len_dense=c(ln[g], zd[g]),
                tau_raw=pk(a_raw, tau), tau_len_removed=pk(a_raw, t2), tau_both_removed=pk(a2, t2),
                pick_len_pct=float(np.mean([(ln[ix] <= ln[ix][np.argmax(a_raw[ix])]).mean() for ix in P])))


if __name__ == "__main__":
    out = json.load(open(OUT)) if OUT.exists() else {}
    for t in sys.argv[1:] or FIRST + sorted(T2.REG):
        r = run(t)
        if r:
            out[t] = r
    json.dump(out, open(OUT, "w"), indent=1)
    f = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(v)
    print("%-32s %5s %6s %6s  %-22s %-22s %-22s %s" % ("task", "pools", "r(len,a)", "r(len,T)", "tau raw", "tau, length removed", "pick + tau, len removed", "pick length pct"))
    for t, r in out.items():
        print("%-32s %5d %+6.2f %+6.2f    %-22s %-22s %-22s %.2f" % (t, r["n_pools"], r["r_len_a"], r["r_len_dense"], f(r["tau_raw"]), f(r["tau_len_removed"]), f(r["tau_both_removed"]), r["pick_len_pct"]))
    k = [r for r in out.values()]; print(f"tau negative: raw {sum(r['tau_raw'][0] < 0 for r in k)}/{len(k)}; length removed {sum(r['tau_len_removed'][0] < 0 for r in k)}/{len(k)}; "
                                         f"pick and tau length-removed {sum(r['tau_both_removed'][0] < 0 for r in k)}/{len(k)} (interval below zero {sum(r['tau_both_removed'][2] < 0 for r in k)})")
