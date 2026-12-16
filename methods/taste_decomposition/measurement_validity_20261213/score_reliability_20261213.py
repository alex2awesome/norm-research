#!/usr/bin/env python3
"""Reliability of the two scores of Figure 4 on human-written texts (2026-12-13). CPU only.

Question (measurement-science discussion, 2026-12-12): the articulated score and the tacit score are both expressed in standard
deviations of the task's human-written texts. A score with more measurement error has a wider observed human distribution, so
the same true shift of generated text reads as a smaller standardized shift. Is the slower movement of the tacit score in
Figure 4c-e a difference in reliability?

Per task, on the held-out human rows:
  articulated score (VA)
    seed        the recipe of record refitted with head seeds 0, 1, 2 (same folds): mean pairwise Spearman of the out-of-fold
                scores; the score of record is the mean of the three, so its reliability is Spearman-Brown(r, 3). Head-fitting
                noise only: the judge's scores are the same in every refit (upper bound).
    split half  the columns (V features and criteria) split at random into two disjoint halves, each half refitted alone
                (seed 0), Spearman of the two out-of-fold scores, Spearman-Brown to full length; three splits. An alternate-forms
                value: it counts as error everything one half of the criteria captures and the other does not (lower bound).
  full-model score (T), for the tasks with more than one trained seed on this machine
    seed        mean pairwise Spearman of the held-out probabilities of the seeds; where the score of record is the mean of
                three seeds, Spearman-Brown(r, 3).
  tacit score   tau = (zd - b a - m) / s on the reference rows of the plane (sizes_readout_lib.load). With error variances
                (1 - r_a) and (1 - r_T) in normal-score units, r_tau = 1 - [(1 - r_T) + b^2 (1 - r_a)] / var(zd - b a).
                Reported for the seed value and the split-half value of r_a.
    python3 score_reliability_20261213.py [--workers 4] [--tasks a,b]   -> score_reliability_20261213.json
"""
import argparse, csv, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mv_common_20261213 as C

OUT = C.OUT / "score_reliability_20261213.json"
R = C.REPO
T_SEEDS = {  # task -> (per-seed run directories with preds_eval.csv and preds_test.csv, number of seeds in the score of record)
    "so_accepted": ([R / f"datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/rm_out_seed{s}" for s in (42, 1, 2)], 1),
    "so_bounty": ([R / f"datasets/stackoverflow-votes/so_bounty/dense_standard_so_bounty/rm_out_seed{s}" for s in (42, 1, 2)], 1),
    "mathse_bounty": ([R / f"datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed{s}" for s in (42, 1, 2)], 1),
    "nc_cosign": ([R / f"datasets/notice-and-comment/cosigning/dense_llama/cosign/rm_out_seed{s}" for s in (42, 1, 2)], 3),
    "peer_bestpaper": ([R / f"datasets/peer-review/best_papers/dense_standard/rm_out_seed{s}_retrain20261115" for s in (42, 1, 2)], 3),
    "law_se": ([R / f"datasets/law_se/dense_standard/rm_out_seed{s}_retrain20261115" for s in (42, 1)], 1),
    "code_v3": ([R / f"methods/taste_decomposition/closure/code_v3/dense_seed{s}" for s in (42, 1, 2)], 3),
}
LADDER9 = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
TASKS = list(dict.fromkeys(LADDER9 + list(T_SEEDS)))
N_SPLIT = 3


def t_seed(task):
    if task not in T_SEEDS: return None
    runs, nrec = T_SEEDS[task]; P = []; Y = None
    for r in runs:
        rows = [x for f in ("preds_eval.csv", "preds_test.csv") for x in csv.DictReader(open(r / f))]
        y = [int(float(x["judgement"])) for x in rows]
        if Y is not None and y != Y: return dict(note=f"rows of {r.name} do not line up with the first seed")
        Y = y; P.append(np.array([float(x["prob"]) for x in rows]))
    from sklearn.metrics import roc_auc_score
    pr = [C.spear(P[i], P[j]) for i in range(len(P)) for j in range(i + 1, len(P))]; r1 = float(np.mean(pr))
    return dict(n_rows=len(Y), n_seeds=len(P), pairwise_spearman=[round(x, 4) for x in pr], r_one_seed=round(r1, 4), seeds_in_record=nrec, r_record=round(C.sb(r1, nrec), 4),
                auc_per_seed=[round(float(roc_auc_score(Y, p)), 4) for p in P], auc_mean_of_seeds=round(float(roc_auc_score(Y, np.mean(P, 0))), 4))


def one(task):
    t0 = time.time()
    try:
        from sklearn.metrics import roc_auc_score
        d = C.frame(task); bank, y, groups, fam = d["bank"], d["y"], d["groups"], d["family"]; p = bank.shape[1]
        oof = C.fit_va_oof(bank, y, groups, fam, (0, 1, 2)); pr = [C.spear(oof[i], oof[j]) for i in range(3) for j in range(i + 1, 3)]; r1 = float(np.mean(pr))
        e = dict(task=task, n_rows=int(len(y)), n_columns=int(p), n_V=int(d["nV"]), family=fam,
                 va_seed=dict(pairwise_spearman=[round(x, 4) for x in pr], r_one_seed=round(r1, 4), r_record=round(C.sb(r1, 3), 4),
                              auc_per_seed=[round(float(roc_auc_score(y, o)), 4) for o in oof], auc_mean=round(float(roc_auc_score(y, oof.mean(0))), 4)))
        import hashlib
        rng = np.random.default_rng(int(hashlib.sha256(f"split-half|{task}".encode()).hexdigest()[:8], 16)); sp = []
        for k in range(N_SPLIT):
            perm = rng.permutation(p); h = [np.sort(perm[: p // 2]), np.sort(perm[p // 2:])]
            o = [C.fit_va_oof(bank[:, c], y, groups, fam, (0,))[0] for c in h]; r = C.spear(o[0], o[1])
            sp.append(dict(r_half=round(r, 4), r_full_length=round(C.sb(r, 2), 4), auc_halves=[round(float(roc_auc_score(y, x)), 4) for x in o]))
        e["va_split_half"] = dict(splits=sp, r_half_mean=round(float(np.mean([s["r_half"] for s in sp])), 4), r_full_length=round(float(np.mean([s["r_full_length"] for s in sp])), 4))
        if d["T_E"] is not None:   # how the two scores relate on the whole held-out frame (the plane uses the reference rows, below)
            e["frame_spearman_va_full"] = round(C.spear(oof.mean(0), d["T_E"]), 4); e["frame_auc_full"] = round(float(roc_auc_score(y, d["T_E"])), 4)
        e["seconds"] = round(time.time() - t0); return task, e
    except Exception as ex:
        import traceback
        return task, dict(task=task, failed=type(ex).__name__ + ": " + str(ex)[:200], trace=traceback.format_exc(limit=4)[-600:])


def plane(task):
    """b, var of the residual and the correlation of the two scores on the reference rows of the plane"""
    import sizes_readout_lib as L
    d = L.load(task)
    if d is None: return None
    re = d["real"]; a, zd = d["a"][re], d["zd"][re]; b = d["b"]
    return dict(n_reference=int(re.sum()), b=round(float(b), 4), r_a_zd=round(float(np.corrcoef(a, zd)[0, 1]), 4), var_a=round(float(a.var()), 4), var_zd=round(float(zd.var()), 4), var_resid=round(float((zd - b * a).var()), 4))


def r_tau(pl, r_a, r_t):
    return 1 - ((1 - r_t) * pl["var_zd"] + pl["b"] ** 2 * (1 - r_a) * pl["var_a"]) / pl["var_resid"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--tasks", default=""); a = ap.parse_args()
    tasks = a.tasks.split(",") if a.tasks else TASKS
    res = json.load(open(OUT)) if OUT.exists() else dict(tasks={})
    todo = [t for t in tasks if t not in res["tasks"] or "failed" in res["tasks"][t]]
    print(time.strftime("%H:%M:%S"), "tasks to fit:", todo, flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for task, e in ex.map(one, todo):
            res["tasks"][task] = e; json.dump(res, open(OUT, "w"), indent=1)
            print(time.strftime("%H:%M:%S"), task, e.get("failed") or (e["va_seed"]["r_record"], e["va_split_half"]["r_full_length"], e["seconds"]), flush=True)
    for t, e in res["tasks"].items():
        if "failed" in e: continue
        e["full_seed"] = t_seed(t); e["plane"] = pl = plane(t)
        if pl and e["full_seed"] and "r_record" in e["full_seed"]:
            rt = e["full_seed"]["r_record"]
            e["tacit_score_reliability"] = dict(with_va_seed=round(r_tau(pl, e["va_seed"]["r_record"], rt), 4), with_va_split_half=round(r_tau(pl, e["va_split_half"]["r_full_length"], rt), 4))
    ok = [e for e in res["tasks"].values() if "failed" not in e]
    med = lambda v: round(float(np.median(v)), 4) if len(v) else None
    res["summary"] = dict(n_tasks=len(ok), va_seed_r_record=dict(median=med([e["va_seed"]["r_record"] for e in ok]), min=min(e["va_seed"]["r_record"] for e in ok), max=max(e["va_seed"]["r_record"] for e in ok)),
                          va_split_half_r=dict(median=med([e["va_split_half"]["r_full_length"] for e in ok]), min=min(e["va_split_half"]["r_full_length"] for e in ok), max=max(e["va_split_half"]["r_full_length"] for e in ok)),
                          full_seed_r_record=dict(n=sum(1 for e in ok if e.get("full_seed") and "r_record" in e["full_seed"]), median=med([e["full_seed"]["r_record"] for e in ok if e.get("full_seed") and "r_record" in e["full_seed"]]),
                                                  one_seed_median=med([e["full_seed"]["r_one_seed"] for e in ok if e.get("full_seed") and "r_one_seed" in e["full_seed"]])),
                          tacit_r=dict(with_va_seed=med([e["tacit_score_reliability"]["with_va_seed"] for e in ok if "tacit_score_reliability" in e]),
                                       with_va_split_half=med([e["tacit_score_reliability"]["with_va_split_half"] for e in ok if "tacit_score_reliability" in e])))
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
    print("%-32s %6s %5s | VA seed r(3) | VA split-half | full r(1 seed) r(record) | b    r(a,zd) | tacit r (seed / split-half)" % ("task", "rows", "cols"))
    for t, e in res["tasks"].items():
        if "failed" in e: print(t, "FAILED", e["failed"]); continue
        fs = e.get("full_seed") or {}; pl = e.get("plane") or {}; ts = e.get("tacit_score_reliability") or {}
        print("%-32s %6d %5d |    %.3f     |     %.3f     |   %s       %s    | %s %s | %s / %s" % (t, e["n_rows"], e["n_columns"], e["va_seed"]["r_record"], e["va_split_half"]["r_full_length"],
              fs.get("r_one_seed", "  -  "), fs.get("r_record", "  -  "), pl.get("b", "-"), pl.get("r_a_zd", "-"), ts.get("with_va_seed", "-"), ts.get("with_va_split_half", "-")))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
