"""Data helper for the TRADE-OFF AMONG THE DRAFTS OF ONE CHECKPOINT in fig13 panel c (2026-11-30); not a figure. Writes _fig13_c_tradeoff_data.json.

2026-11-30: in fig13_consequences_capability_allgen (c = levels of every draft) the direction of c appeared reversed relative to the earlier
versions, so alternative calculations of c are explored here, including a return to the articulated model's pick.

For the drafts one post-training checkpoint wrote for one prompt (loading, prompts and minimum counts as _fig13_bases_data.py), on the plane of
sizes_readout_lib.load (a = articulated score, tau = tacit value; s.d. of the task's human reference items, zero = their mean):
  all     every draft: the mean of the prompt's drafts (equals _fig13_bases_data.json, asserted); also the median draft and the share of drafts below zero
  half    the drafts ordered by the articulated model's raw score; the upper half (floor(n / 2) drafts) minus the others
  pick    the draft the articulated model ranks first minus the mean of the drafts (the y of c in the versions before 29 November; asserted)
  slope   least-squares slope of tau on a over every draft, both centred within the prompt and pooled over the prompts of a task
  r       the correlation of the same centred values
  slope_full  the same slope for the full-model score in place of tau (human reference items: the task's beta)
  sd_a    s.d. of a among the drafts of one prompt (mean over prompts)
Each value is one checkpoint on one task; a ladder group is the mean of its ladders per task, with a 95% bootstrap interval over the nine tasks.
    python3 _fig13_c_tradeoff_data.py   -> _fig13_c_tradeoff_data.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import _fig13_bases_data as H
from _fig13_bases_data import G, TASKS, TAGS, load, PTX_TAGS, C_TASKS, C_LADDERS, RES
OUT = os.path.join(HERE, "_fig13_c_tradeoff_data.json"); NB = 5000; rng = np.random.default_rng(20261130); r4 = lambda v: [round(float(x), 4) for x in np.atleast_1d(v)]
KEYS = ("all_a", "all_tau", "all_full", "median_tau", "share_tau_below0", "half_a", "half_tau", "pick_a", "pick_tau", "slope", "r", "slope_full", "sd_a")


def one(d, P):
    a, tau, A, zd = d["a"], d["tau"], d["A"], d["zd"]; e = {}
    for nm, x in (("a", a), ("tau", tau)):
        e["all_" + nm] = np.mean([x[q].mean() for q in P]); e["pick_" + nm] = np.mean([x[q][A[q] == A[q].max()].mean() - x[q].mean() for q in P]); hs = []
        for q in P:
            o = np.argsort(-A[q], kind="stable"); h = len(q) // 2; hs.append(x[q][o[:h]].mean() - x[q][o[h:]].mean())
        e["half_" + nm] = np.mean(hs)
    e["all_full"] = np.mean([zd[q].mean() for q in P]); g = np.concatenate(P); e["median_tau"] = np.median(tau[g]); e["share_tau_below0"] = (tau[g] < 0).mean()
    da, dt, dz = (np.concatenate([x[q] - x[q].mean() for q in P]) for x in (a, tau, zd))
    e["slope"] = (da * dt).sum() / (da * da).sum(); e["r"] = np.corrcoef(da, dt)[0, 1]; e["slope_full"] = (da * dz).sum() / (da * da).sum(); e["sd_a"] = np.mean([a[q].std() for q in P])
    return {k: float(e[k]) for k in KEYS}


def boot(M):
    """tasks x steps -> est, lo, hi"""
    M = np.asarray(M, float); bs = M[rng.integers(0, len(M), (NB, len(M)))].mean(1)
    return dict(est=r4(M.mean(0)), lo=r4(np.percentile(bs, 2.5, 0)), hi=r4(np.percentile(bs, 97.5, 0)))


def main():
    SRC = sorted({s for ck, _ in C_LADDERS.values() for s in ck}); V = {s: {} for s in SRC}; beta = {}
    X = json.load(open(os.path.join(RES, "pool_plane_ptx.json")))["sources"]; mx = 0.0
    for t in C_TASKS:
        d = load(t, tags=PTX_TAGS + TAGS); keep = [p["pool_id"] for p in G.load_pools(TASKS[t])[:50]]; inpool = np.isin(d["pid"], keep); real = d["real"]
        beta[t] = float(np.polyfit(d["a"][real], d["zd"][real], 1)[0])
        for s in SRC:
            m = (d["fam"] == s) & inpool; P = [np.flatnonzero(m & (d["pid"] == u)) for u in keep]; P = [q for q in P if len(q) >= 4]; assert len(P) >= 20, (s, t)
            V[s][t] = one(d, P); j = X[s]["tasks"][t]; mx = max(mx, abs(V[s][t]["pick_tau"] - j["tau_pick"][0]), abs(V[s][t]["pick_a"] - j["a_pick"]))
        print("loaded", t, flush=True)
    assert mx < 1e-9, mx
    BJ = json.load(open(H.OUT))["c"]; mb = max(abs(BJ["values"]["all"][n][q][i][j] - V[s][t]["all_" + q]) for n, (ck, _) in C_LADDERS.items() for i, s in enumerate(ck) for j, t in enumerate(C_TASKS) for q in ("a", "tau"))
    assert mb < 1e-4, mb
    checks = ["the pick minus the mean of its drafts equals pool_plane_ptx.json tau_pick and a_pick for %d checkpoints x %d tasks (1e-9)" % (len(SRC), len(C_TASKS)),
              "the level of every draft equals _fig13_bases_data.json (the stored values are rounded to 4 places; largest difference %.1e)" % mb]
    val = lambda n, k: np.array([[V[s][t][k] for s in C_LADDERS[n][0]] for t in C_TASKS])                # tasks x steps
    GR = {"small": [n for n in C_LADDERS if C_LADDERS[n][1]], "large": [n for n in C_LADDERS if not C_LADDERS[n][1]], "all": list(C_LADDERS)}
    out = dict(tasks=C_TASKS, keys=list(KEYS), checks=checks, human_beta={t: round(b, 4) for t, b in beta.items()}, ladders={n: dict(small=bool(sm), sources=ck) for n, (ck, sm) in C_LADDERS.items()},
               values={n: {k: [r4(row) for row in val(n, k).T] for k in KEYS} for n in C_LADDERS}, group={})                    # values: steps x tasks
    for gk, names in GR.items():
        e = {}
        for k in KEYS:
            M = np.mean([val(n, k) for n in names], 0); e[k] = dict(level=boot(M), change=boot(M - M[:, [0]]), n_tasks_falling=int((M[:, -1] < M[:, 0]).sum()))
        Md = np.mean([val(n, "all_a") - val(n, "all_tau") for n in names], 0); e["all_a_minus_tau"] = dict(level=boot(Md), change=boot(Md - Md[:, [0]]))
        out["group"][gk] = e
    Ma, Mt = (np.mean([val(n, k) for n in C_LADDERS], 0) for k in ("all_a", "all_tau"))
    out["every_draft_change_by_task"] = {t: dict(a=round(float(Ma[j, -1] - Ma[j, 0]), 4), tau=round(float(Mt[j, -1] - Mt[j, 0]), 4)) for j, t in enumerate(C_TASKS)}
    out["slope_by_ladder"] = {n: [round(float(x), 4) for x in val(n, "slope").mean(0)] for n in C_LADDERS}
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT); print(*checks, sep="\n")
    f = lambda e, j=-1: "%+.3f (%+.3f to %+.3f)" % (e["est"][j], e["lo"][j], e["hi"][j])
    for k in KEYS + ("all_a_minus_tau",):
        for gk in GR: e = out["group"][gk][k]; print("  %-18s %-5s levels %s | final minus pretrained %s" % (k, gk, " ".join("%+.2f" % x for x in e["level"]["est"]), f(e["change"])))


if __name__ == "__main__":
    main()
