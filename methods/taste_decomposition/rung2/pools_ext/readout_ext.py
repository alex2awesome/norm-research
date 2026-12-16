#!/usr/bin/env python3
"""Pool extension, readout: within-prompt picks among GENERATED candidates only, on the preference
plane of goodhart_v2_pools_genonly.py (same axes, same reference = the real items of the pool set):
  a   = articulated score (normal scores against the real items)
  tau = dense score not explained by a;  alpha = articulated score not explained by the dense score
Per prompt pool, relative to the pool's mean: (a, tau) of the articulated model's pick and of the
dense model's pick. Bootstrap over pools (over contests for HashtagWars, which has 8 prompts).
Reported per generator set: open models (Qwen + Phi-4), Codex, and both.

  python3 readout_ext.py [task ...]   -> ../../results/goodhart_v2/pool_plane_ext.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import goodhart_v2_pools as VP
sys.path.insert(0, str(HERE)); import tasks2 as T2
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "pool_plane_ext.json"
DOMAIN = {"hashtagwars_verdict": "Humor", "aops_curation": "Math", "press_verdict": "Journalism", "peer_verdict": "Academia", "nc_responded": "Law & policy"}
TAGS = ("open", "codex")
# "all" mixes generator families whose average (a, tau) differ, so its pick mixes a between-family shift with the
# within-prompt choice (HashtagWars: the articulated model picks the Codex tweet in 190 of 200 mixed pools). The
# single-family sets (6 per prompt each) are the equal-size within-family comparison.
SETS = {"open": ("qwen14b", "phi4"), "codex": ("codex",), "all": ("qwen14b", "phi4", "codex"), "qwen14b": ("qwen14b",), "phi4": ("phi4",)}
rng = np.random.default_rng(5)
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run(task):
    A_, D_ = {}, {}                      # tags in order; a real item keeps the scores of the first tag that has it
    for tag in TAGS:
        fa, fd = HERE / f"select_scores_{task}__{tag}.csv", HERE / f"dense_scores_{task}__{tag}.csv"
        if not (fa.exists() and fd.exists()):
            continue
        d = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
        for r in csv.DictReader(open(fa)):
            if r["id"] in d and r["id"] not in A_:
                A_[r["id"]] = r; D_[r["id"]] = d[r["id"]]
    rows = [r for i, r in A_.items() if i in D_]
    A = np.array([float(r["bank_score"]) for r in rows]); D = np.array([D_[r["id"]] for r in rows])
    if task in T2.REG and T2.get(task).get("flip"):
        D = 1 - D                                    # label 1 = removed: read the dense model as P(kept); the articulated model was fitted on 1 - y
    fam = np.array([r["family"] for r in rows]); pid = np.array([r["pool_id"] for r in rows]); real = fam == "real"
    uf = T2.get(task).get("unit") if task in T2.REG else None
    unit = np.array([uf(p) for p in pid]) if uf else (np.array([p.split("__s")[0] for p in pid]) if task == "hashtagwars_verdict" else pid)      # bootstrap unit
    a = VP.ecdf_z(A[real], A); zd = VP.ecdf_z(D[real], D)
    b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    b2 = np.cov(a[real], zd[real])[0, 1] / zd[real].var(); r2 = a - b2 * zd; alpha = (r2 - r2[real].mean()) / r2[real].std()
    res = dict(task=task, domain=T2.get(task)["domain"] if task in T2.REG else DOMAIN[task], n_real=int(real.sum()), corr_a_dense_real=float(np.corrcoef(a[real], zd[real])[0, 1]))
    for lab, fams in SETS.items():
        mask = np.isin(fam, fams)
        if not mask.any():
            continue
        P = [np.flatnonzero((pid == u) & mask) for u in np.unique(pid[mask])]; P = [ix for ix in P if len(ix) >= 2]
        if len(P) < 5:
            continue
        U = np.array([unit[ix[0]] for ix in P]); uu = np.unique(U)

        def pick(score, val):
            return np.array([val[ix][score[ix] == score[ix].max()].mean() - val[ix].mean() for ix in P])

        def bm(d):
            by = [d[U == u].mean() for u in uu]; by = np.array(by)
            return dict(mean=float(d.mean()), ci=ci([by[rng.integers(0, len(by), len(by))].mean() for _ in range(2000)]))
        g = np.concatenate(P)
        res[lab] = dict(n_pools=len(P), n_units=int(len(uu)), size=float(np.median([len(ix) for ix in P])), n_generated=int(len(g)),
                        VA_pick=dict(a=bm(pick(A, a)), tau=bm(pick(A, tau))),
                        dense_pick=dict(a=bm(pick(D, a)), tau=bm(pick(D, tau)), alpha=bm(pick(D, alpha))),
                        corr_a_tau_generated=float(np.corrcoef(a[g], tau[g])[0, 1]),
                        generated_mean=dict(a=float(a[g].mean()), tau=float(tau[g].mean())))
        e = res[lab]
        print(f"{task:22s} {lab:5s} pools {len(P):4d}  articulated pick (a,tau) {e['VA_pick']['a']['mean']:+.2f} {e['VA_pick']['tau']['mean']:+.2f} {e['VA_pick']['tau']['ci']}"
              f"  dense pick {e['dense_pick']['a']['mean']:+.2f} {e['dense_pick']['tau']['mean']:+.2f}", flush=True)
    return res


if __name__ == "__main__":
    out = json.load(open(OUT)) if OUT.exists() else {}
    for t in sys.argv[1:] or list(DOMAIN) + list(T2.REG):
        if (HERE / f"select_scores_{t}__open.csv").exists() and (HERE / f"dense_scores_{t}__open.csv").exists():
            out[t] = run(t)
        else:
            print(t, "not scored yet")
    json.dump(out, open(OUT, "w"), indent=1)
