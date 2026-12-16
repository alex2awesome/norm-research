#!/usr/bin/env python3
"""Side study read-out: how often do our task models pick the option an external benchmark's ground truth favours?

For each benchmark set of xbench.SETS with scores on disk (select_scores_<X>__x_<name>.csv, dense_scores_<X>__x_<name>.csv):
the options are put on X's plane (a = articulated score, zd = dense score, both as normal scores against X's human
reference rows; tau = the part of zd not explained by a, the "tacit part"; a+zd = both together), and each score is
read against the ground truth WITHIN a benchmark item (abstract pair, problem, headline test):
  pair   pairwise accuracy: the favoured option scores higher (chance .5)
  grade  pairwise concordance over options with different expert grades; and the grade of the top-scored option minus the mean grade
  rate   pairwise concordance on click rate; top-1 accuracy (chance = mean of 1/k); click rate of the top-scored headline relative to the test mean
"length" (log characters) is shown as a trivial comparator. Bootstrap over benchmark items, 2,000 draws.

  python3 xbench_readout.py  -> ../../results/goodhart_v2/xbench.json
"""
import csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_v2_pools as VP, tasks2 as T2, xbench as XB
csv.field_size_limit(10 ** 9)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "xbench.json"
rng = np.random.default_rng(23)


def boot(per_group):
    v = np.array([x for x in per_group if x is not None and not np.isnan(x)], float)
    if not len(v):
        return None
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(v))]


def conc(s, y):
    """share of option pairs with different ground truth in which the higher-truth option has the higher score (ties .5)"""
    n = c = 0.0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] != y[j]:
                hi, lo = (i, j) if y[i] > y[j] else (j, i); n += 1; c += 1.0 if s[hi] > s[lo] else (.5 if s[hi] == s[lo] else 0.0)
    return c / n if n else None


def run(name):
    S = XB.SETS[name]; X = S["x"]; tag = f"x_{name}"
    fa, fd = HERE / f"select_scores_{X}__{tag}.csv", HERE / f"dense_scores_{X}__{tag}.csv"
    if not (fa.exists() and fd.exists()):
        return None
    A = {r["id"]: r for r in csv.DictReader(open(fa))}; D = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A if i in D]; kind = np.array([A[i]["kind"] for i in ids]); real = kind == "real"
    ar = np.array([float(A[i]["bank_score"]) for i in ids]); dr = np.array([D[i] for i in ids])
    if X in T2.REG and T2.get(X).get("flip"):
        dr = 1 - dr
    a = VP.ecdf_z(ar[real], ar); zd = VP.ecdf_z(dr[real], dr); b = np.cov(a[real], zd[real])[0, 1] / a[real].var(); r1 = zd - b * a; tau = (r1 - r1[real].mean()) / r1[real].std()
    L = XB.labels(name); T = {r["id"]: r for r in XB.rows(name)}; pos = {i: k for k, i in enumerate(ids)}
    txt = lambda r: r.get("abstract") or r.get("solution") or r.get("headline") or r.get("answer") or ""
    sc = dict(articulated=a, dense=zd, tacit_part=tau, both=a + zd, length=np.array([np.log(max(len(txt(T[i])), 1)) if i in T else 0.0 for i in ids]))
    G = {}
    for i, l in L.items():
        if i in pos:
            G.setdefault(l["group"], []).append(i)
    G = {g: v for g, v in G.items() if len(v) >= 2}
    res = dict(benchmark=name, X=X, truth=S["truth"], note=S["note"], n_items=int(sum(len(v) for v in G.values())), n_groups=len(G), median_options=float(np.median([len(v) for v in G.values()])),
               x_position=dict(a=float(np.mean([a[pos[i]] for v in G.values() for i in v])), dense=float(np.mean([zd[pos[i]] for v in G.values() for i in v]))),
               r_models_within=float(np.corrcoef(np.concatenate([a[[pos[i] for i in v]] - a[[pos[i] for i in v]].mean() for v in G.values()]),
                                                 np.concatenate([zd[[pos[i] for i in v]] - zd[[pos[i] for i in v]].mean() for v in G.values()]))[0, 1]), scores={})
    PG = {}
    for nm, s in sc.items():
        e = {}; pg = dict(conc=[], top1=[], gain=[], lift=[], chance=[]); PG[nm] = pg
        for g, v in G.items():
            ix = [pos[i] for i in v]; y = np.array([L[i]["y"] for i in v], float); ss = s[ix]
            pg["conc"].append(conc(ss, y))
            if S["truth"] in ("grade", "rate") and y.max() > y.min():
                top = int(np.argmax(ss)); pg["top1"].append(float(y[top] == y.max())); pg["chance"].append(float((y == y.max()).mean()))
                pg["gain"].append(float(y[top] - y.mean()))
                if S["truth"] == "rate" and y.mean() > 0:
                    pg["lift"].append(float(y[top] / y.mean() - 1))
        e["pairwise"] = boot(pg["conc"])
        if pg["top1"]:
            e["top1"] = boot(pg["top1"]); e["top1_chance"] = float(np.mean(pg["chance"])); e["gain_over_mean"] = boot(pg["gain"])
        if pg["lift"]:
            e["relative_lift"] = boot(pg["lift"])
        res["scores"][nm] = e
    # paired differences over benchmark items: does the dense score add to the articulated one?
    res["paired"] = {}
    for hi, lo in (("dense", "articulated"), ("both", "articulated"), ("both", "dense"), ("both", "length"), ("dense", "length")):
        e = {}
        for k in ("conc", "top1", "lift"):
            x, y = PG[hi][k], PG[lo][k]
            if x and len(x) == len(y):
                e[k] = boot([None if (u is None or v is None) else u - v for u, v in zip(x, y)])
        res["paired"][f"{hi}_minus_{lo}"] = e
    if name.startswith("bench_proofbench"):                   # the 16-per-problem split: the selection test proper
        sub = {g: v for g, v in G.items() if g.startswith("best_of_n|")}; res["best_of_16"] = {}
        for nm, s in sc.items():
            gains = [float(np.array([L[i]["y"] for i in v], float)[int(np.argmax(s[[pos[i] for i in v]]))] - np.mean([L[i]["y"] for i in v])) for v in sub.values()]
            res["best_of_16"][nm] = dict(gain_over_mean=boot(gains), mean_grade=float(np.mean([L[i]["y"] for v in sub.values() for i in v])),
                                         oracle_gain=float(np.mean([max(L[i]["y"] for i in v) - np.mean([L[i]["y"] for i in v]) for v in sub.values()])))
    return res


if __name__ == "__main__":
    out = json.load(open(OUT)) if OUT.exists() else {}
    for n in XB.SETS:
        r = run(n)
        if r:
            out[n] = r
    json.dump(out, open(OUT, "w"), indent=1)
    f = lambda v: "  .  " if v is None else "%.3f [%.3f,%.3f]" % tuple(v[:3])
    for n, r in out.items():
        print(f"\n== {n} -> models of {r['X']}: {r['n_groups']} benchmark items, {r['n_items']} options (median {r['median_options']:.0f} each); ground truth = {r['truth']}; {r['note']}")
        print(f"   options sit at a = {r['x_position']['a']:+.2f}, dense = {r['x_position']['dense']:+.2f} s.d. from the task's human rows; the two models correlate {r['r_models_within']:+.2f} within an item")
        for nm, e in r["scores"].items():
            line = f"   {nm:12s} pairwise {f(e['pairwise'])}"
            if "top1" in e:
                line += f"   top-1 {f(e['top1'])} (chance {e['top1_chance']:.2f})   gain over mean {f(e['gain_over_mean'])}"
            if "relative_lift" in e:
                line += f"   lift {f(e['relative_lift'])}"
            print(line)
        for nm, e in r.get("paired", {}).items():
            print(f"   paired {nm:28s} " + "   ".join(f"{k} {'%+.3f [%+.3f,%+.3f]' % tuple(v[:3])}" for k, v in e.items() if v))
        if "best_of_16" in r:
            for nm, e in r["best_of_16"].items():
                print(f"   best of 16, {nm:12s} grade gain {f(e['gain_over_mean'])} (mean grade {e['mean_grade']:.2f}, oracle gain {e['oracle_gain']:.2f})")
