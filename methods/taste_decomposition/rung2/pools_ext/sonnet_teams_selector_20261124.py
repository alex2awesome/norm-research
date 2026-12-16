#!/usr/bin/env python3
"""The aggregator of an independent team as a selector among the team's own drafts (Sonnet agent run, tag ag3; Qwen 2.5 14B, tags ag1 and ag2, for comparison).
For every prompt with all n drafts scored: the team's final text, the articulated model's pick and the full model's pick, each minus the mean of the n drafts,
split into long-form tasks (answer limit of 1,200 tokens or more) and the other tasks. Where the final is one of the drafts word for word, the rank of that
draft among the n drafts under each model (1 = best, 0.5 = what a random choice gives).
  python3 sonnet_teams_selector_20261124.py [--model sonnet55agent] [--n-prompts 16]   -> results/goodhart_v2/scaling_agents_<model>_selector_20261124.json
"""
import argparse, csv, json, re
import numpy as np
import gen_spec as G
import sizes_readout_lib as L
import scaling_readout_20261124 as S1
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(11); NB = 2000
norm = lambda s: re.sub(r"\s+", " ", s).strip().strip('"').lower()


def boot(per):
    per = [np.asarray(v, float) for v in per if len(v)]
    if not per: return None
    est = np.mean([v.mean(0) for v in per], 0); bs = np.array([np.mean([v[rng.integers(0, len(v), len(v))].mean(0) for v in per], 0) for _ in range(NB)])
    return [[round(float(est[j]), 3), round(float(np.percentile(bs[:, j], 2.5)), 3), round(float(np.percentile(bs[:, j], 97.5)), 3)] for j in range(len(est))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="sonnet55agent"); ap.add_argument("--n-prompts", type=int, default=16); a = ap.parse_args(); M = a.model
    TASKS = {t: ps for t, ps in L.TASKS.items() if ps != "reedsy"}; TASKS["peer_curation"] = "peer_curation"; LONG = {t for t, ps in TASKS.items() if G.maxtok(ps) >= 1200}
    out = dict(model=M, n_prompts=a.n_prompts, long_form=sorted(LONG), groups={}); Qn = ("articulated", "full_model", "tacit")
    acc = {}                                                                 # (group, n, choice) -> list of arrays per task ; ranks: (group, n) -> list per task
    for t, ps in TASKS.items():
        d = L.load(t, tags=tuple(L.TAGS) + ("ag1", "ag2", "ag3"))
        if d is None: continue
        P = [p["pool_id"] for p in G.load_pools(ps)[:a.n_prompts]]; idx = {i: j for j, i in enumerate(d["ids"])}
        dr = {}
        for cid, r in S1.texts(ps, "agdraft__" + M).items():
            if cid in idx and r["pool_id"] in P: j = idx[cid]; dr.setdefault(r["pool_id"], {})[r["condition"]] = (d["a"][j], d["zd"][j], d["tau"][j], d["A"][j], d["D"][j], norm(r["text"]))
        if not dr: continue
        for n in (2, 4, 8):
            rows = {k: [] for k in ("team", "articulated", "full")}; ranks = []
            for cid, r in S1.texts(ps, "agind%d__%s" % (n, M)).items():
                p = r["pool_id"]
                if cid not in idx or p not in dr or not all("s%d" % i in dr[p] for i in range(n)): continue
                D = [dr[p]["s%d" % i] for i in range(n)]; X = np.array([x[:3] for x in D], float); mu = X.mean(0); A = np.array([x[3] for x in D]); F = X[:, 1]; j = idx[cid]
                rows["team"].append(np.array([d["a"][j], d["zd"][j], d["tau"][j]]) - mu); rows["articulated"].append(X[A == A.max()].mean(0) - mu); rows["full"].append(X[F == F.max()].mean(0) - mu)
                same = [i for i, x in enumerate(D) if x[5] == norm(r["text"])]
                if same and len({x[5] for x in D}) > 1:                                # a word-for-word pick among drafts that are not all the same
                    pos = lambda v, i: float(np.mean([(v[i] > v[k]) + .5 * (v[i] == v[k]) for k in range(n) if k != i]))        # share of the other drafts it beats
                    ranks.append([np.mean([pos(A, i) for i in same]), np.mean([pos(F, i) for i in same])])
            for g in ("all", "long-form" if t in LONG else "other"):
                for k in rows:
                    if rows[k]: acc.setdefault((g, n, k), []).append(np.array(rows[k]))
                if ranks: acc.setdefault((g, n, "rank"), []).append(np.array(ranks))
    for (g, n, k), per in sorted(acc.items()):
        b = boot(per); G_ = out["groups"].setdefault(g, {}).setdefault("n%d" % n, {})
        if k == "rank": G_["verbatim_pick_rank"] = dict(n_tasks=len(per), n_picks=int(sum(len(v) for v in per)), under_articulated_model=b[0], under_full_model=b[1])
        else: G_[k] = dict(n_tasks=len(per), n_prompts=int(sum(len(v) for v in per)), **dict(zip(Qn, b)))
    json.dump(out, open(L.RES / ("scaling_agents_%s_selector_20261124.json" % M), "w"), indent=1)
    f3 = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(x)
    for g in ("all", "long-form", "other"):
        for n in (2, 4, 8):
            e = out["groups"].get(g, {}).get("n%d" % n)
            if not e: continue
            for k in ("team", "articulated", "full"):
                if k in e: print("%-10s n=%d %-12s tasks %d prompts %3d | articulated %s | full model %s | tacit %s" % (g, n, k, e[k]["n_tasks"], e[k]["n_prompts"], f3(e[k]["articulated"]), f3(e[k]["full_model"]), f3(e[k]["tacit"])))
            if "verbatim_pick_rank" in e: v = e["verbatim_pick_rank"]; print("%-10s n=%d word-for-word picks %3d (tasks %d): share of the other drafts beaten under the articulated model %.2f [%.2f, %.2f] | under the full model %.2f [%.2f, %.2f]" % (g, n, v["n_picks"], v["n_tasks"], *v["under_articulated_model"], *v["under_full_model"]))


if __name__ == "__main__":
    main()
