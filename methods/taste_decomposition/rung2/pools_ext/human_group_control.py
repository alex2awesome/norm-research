#!/usr/bin/env python3
"""Control for the generated-text readout: the same pick among HUMAN-written items that share a group.

The tacit value of an item is its dense normal score minus b * a, with b fitted across held-out human items of
different prompts. Candidates of one prompt share that prompt, so the two scores can be less related within a prompt
than across prompts, and a pick made within a prompt can then have a negative tacit value for that reason alone.
This script measures how much of the generated-text result that accounts for. Per task, pools of k items:

  human, random     k held-out human items drawn across groups                    (calibration: about zero for small k)
  human, same group k held-out human items of one group (question, problem, contest, docket, ...)
  generated         k generated candidates of one prompt (open models), from the pool extension

and for each: the articulated model's pick minus the pool mean on a, on tau, and the within-pool percentile of the
pick in the dense model's ranking. Human scores: results/goodhart_v2/<task>.npz (out-of-fold VA and dense T on held-out
rows, with the task's grouping unit). Bootstrap over groups (prompts for generated candidates).

  python3 human_group_control.py  -> ../../results/goodhart_v2/pool_plane_human_group_control.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2
csv.field_size_limit(10 ** 9)
RES = HERE.parent.parent / "results" / "goodhart_v2"; OUT = RES / "pool_plane_human_group_control.json"
KS = (2, 4, 8, 12); REP = 30
rng = np.random.default_rng(3)


def stats(pools, U, score, a, tau, d):
    """pools: list of index arrays; U: bootstrap unit per pool."""
    da = np.array([a[ix][np.argmax(score[ix])] - a[ix].mean() for ix in pools]); dt = np.array([tau[ix][np.argmax(score[ix])] - tau[ix].mean() for ix in pools])
    pc = np.array([(d[ix] < d[ix][np.argmax(score[ix])]).mean() + .5 * ((d[ix] == d[ix][np.argmax(score[ix])]).mean()) for ix in pools])
    uu, inv = np.unique(U, return_inverse=True); out = {}
    for nm, v in (("a", da), ("tau", dt), ("dense_pct", pc)):
        by = np.bincount(inv, v) / np.bincount(inv); bs = [by[rng.integers(0, len(by), len(by))].mean() for _ in range(1000)]
        out[nm] = [float(by.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    out["n_units"] = int(len(uu)); return out


def human(task):
    z = np.load(RES / f"{task}.npz", allow_pickle=True); meta = json.load(open(RES / f"{task}.meta.json"))
    VA, T, G = z["VA"].astype(float), z["T"].astype(float), z["groups"].astype(str)
    a = VP.ecdf_z(VA, VA); zd = VP.ecdf_z(T, T); b = np.cov(a, zd)[0, 1] / a.var(); r1 = zd - b * a; tau = (r1 - r1.mean()) / r1.std()
    by = {}
    for i, g in enumerate(G):
        by.setdefault(g, []).append(i)
    sizes = np.array([len(v) for v in by.values()])
    aw = np.concatenate([a[v] - a[v].mean() for v in by.values() if len(v) >= 2]) if (sizes >= 2).any() else np.array([0., 0.])
    zw = np.concatenate([zd[v] - zd[v].mean() for v in by.values() if len(v) >= 2]) if (sizes >= 2).any() else np.array([0., 0.])
    res = dict(group_column=meta.get("group_column"), n=int(len(a)), n_groups=int(len(by)), median_group=float(np.median(sizes)), r_across=float(np.corrcoef(a, zd)[0, 1]), b_across=float(b),
               r_within_group=float(np.corrcoef(aw, zw)[0, 1]), b_within_group=float((aw * zw).sum() / max((aw ** 2).sum(), 1e-9)), k={})
    for k in KS:
        gs = [np.array(v) for v in by.values() if len(v) >= k]
        if len(gs) < 8:
            continue
        same = [rng.choice(v, k, replace=False) for v in gs for _ in range(REP)]; Us = np.repeat(np.arange(len(gs)), REP)
        elig = np.concatenate(gs); rand = [rng.choice(elig, k, replace=False) for _ in range(len(gs) * REP)]; Ur = np.arange(len(rand)) % max(len(gs), 50)
        res["k"][k] = dict(n_groups=len(gs), same_group=stats(same, Us, VA, a, tau, T), random=stats(rand, Ur, VA, a, tau, T))
    return res


def generated(task):
    fa, fd = HERE / f"select_scores_{task}__open.csv", HERE / f"dense_scores_{task}__open.csv"
    if not (fa.exists() and fd.exists()):
        return None
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D]; fam = np.array([A[i]["family"] for i in ids]); pid = np.array([A[i]["pool_id"] for i in ids]); real = fam == "real"; g = ~real
    ar = np.array([float(A[i]["bank_score"]) for i in ids]); dr = np.array([D[i] for i in ids])
    if task in T2.REG and T2.get(task).get("flip"):
        dr = 1 - dr
    a = VP.ecdf_z(ar[real], ar); zd = VP.ecdf_z(dr[real], dr); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; out = {}
    for k in KS:
        Q = [ix for ix in P if len(ix) >= k]
        if len(Q) < 8:
            continue
        sub = [rng.choice(ix, k, replace=False) for ix in Q for _ in range(REP)]
        out[k] = stats(sub, np.repeat(np.arange(len(Q)), REP), ar, a, tau, dr)
    return out


if __name__ == "__main__":
    out = {}
    for f in sorted(RES.glob("*.meta.json")):
        t = f.name[:-len(".meta.json")]
        if not (RES / f"{t}.npz").exists():
            continue
        out[t] = dict(human=human(t), generated=generated(t))
    json.dump(out, open(OUT, "w"), indent=1)
    f3 = lambda v: "%+.2f [%+.2f,%+.2f]" % tuple(v)
    for k in KS:
        print(f"\npools of {k}: tacit value of the articulated model's pick (and the dense model's within-pool percentile of that pick)")
        print("%-32s %-16s %6s %6s %6s  %-28s %-28s %s" % ("task", "group", "groups", "r_acr", "r_within", "human, random pools", "human, same group", "generated, same prompt"))
        for t, r in out.items():
            h = r["human"]; e = h["k"].get(k) or h["k"].get(str(k))
            if not e:
                continue
            gk = (r["generated"] or {}).get(k)
            print("%-32s %-16s %6d %+6.2f %+6.2f  %s (%.2f)   %s (%.2f)   %s" % (t, str(h["group_column"])[:16], e["n_groups"], h["r_across"], h["r_within_group"], f3(e["random"]["tau"]), e["random"]["dense_pct"][0],
                                                                                 f3(e["same_group"]["tau"]), e["same_group"]["dense_pct"][0], ("%s (%.2f)" % (f3(gk["tau"]), gk["dense_pct"][0])) if gk else "-"))
