"""Data helper for fig12c and fig13 d-f (not a figure): the team's final text minus a single draft, PER TASK AND TEAM SIZE, and the same per field.

Why: scaling_agents_reasoning_all_20261124.json stores teams.by_task only pooled over team sizes (teams_minus_single_draft) and by_n only for task
groups. The per-task lines of fig12c panel f need each task at each team size. This reuses the loading, copy rule, unit map and bootstrap of
methods/taste_decomposition/rung2/pools_ext/scaling_readout_all_20261124.py (imported, its main() not run; no result file is written or changed) and
its `pooled` estimate: per task, the mean over the protocols run at that size (each with >= 20 prompts), minus the mean of that prompt's single drafts,
paired by prompt, averaged over prompts. A field's value is the mean over its tasks with a 95% bootstrap over prompts (the readout's boot(): tasks of
one prompt set share the drawn prompts).
Checks itself against the readout json (point estimates, 1e-3): every task's value pooled over the team sizes of 2 or more must equal
teams.by_task[task].teams_minus_single_draft; the mean over tasks at each size must equal teams.groups["all tasks"] and ["long-form, all"].by_n_minus_single_draft.
    python3 _fig12c_team_by_task.py   -> _fig12c_team_by_task.json (read by make_fig12c_scaling_every_task.py)
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext"); sys.path.insert(0, PE)
import scaling_readout_all_20261124 as R                                     # sets S1.SHORT |= {"tweets"} as the readout does
L, G, T2, S1 = R.L, R.G, R.T2, R.S1
M, MINP, NPROMPT, TAGS = "qwen14b", 20, 50, ("ag1", "rb1", "rb2", "ag2", "rb3")
NS = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}
NSET = (1, 2, 4, 8, 16)
num = lambda rows: np.array([[x[0], x[1], x[2]] for x in rows], float); col = lambda rows: np.array([num(r).mean(0) for r in rows])
OUT = os.path.join(HERE, "_fig12c_team_by_task.json")
SRC = os.path.join(L.RES, "scaling_agents_reasoning_all_20261124.json")


def build():
    J = json.load(open(SRC)); JT = J["teams"]; FIELD = J["task_field"]
    team, unit_of = {}, {}
    for task, ps in R.PS.items():
        d = L.load(task, tags=tuple(L.TAGS) + ("ptx10",) + TAGS)
        if d is None: continue
        allp = G.load_pools(ps); pools = {p["pool_id"]: p for p in allp}; keep = [p["pool_id"] for p in allp[:NPROMPT]]
        uf = T2.get(task).get("unit") if task in T2.REG else None; unit = {p: (uf(p) if uf else p) for p in keep}; unit_of[task] = unit
        idx = {i: j for j, i in enumerate(d["ids"])}

        def vals(src):
            out = {}
            for cid, r in S1.texts(ps, src).items():
                if r["pool_id"] not in unit or cid not in idx: continue
                if S1.is_copy(ps, pools[r["pool_id"]], G.clean(ps, r["text"])): continue
                j = idx[cid]; out.setdefault(r["pool_id"], []).append((d["a"][j], d["zd"][j], d["tau"][j]))
            return out
        base = vals("agdraft__" + M)
        if len(base) >= MINP: team[task] = dict(base=base, fin={(pr, n): vals(f"ag{pr}{n}__{M}") for pr in NS for n in NS[pr]})
        print("loaded", task, task in team, flush=True)
    has = lambda t, k: len(team[t]["fin"][k]) >= MINP
    U = lambda t, P: np.array([unit_of[t][p] for p in P])

    def per_task(t, setups):
        """the readout's pooled([t], base_ref, setups) before the bootstrap: (prompt x [a, zd, tau]) differences, or None"""
        T = team[t]; ks = [k for k in setups if has(t, k)]
        if not ks: return None
        P = [p for p in T["base"] if all(p in T["fin"][k] for k in ks)]
        if len(P) < MINP: return None
        return (np.array([np.mean([num(T["fin"][k][p])[0] for k in ks], 0) for p in P]) - col([T["base"][p] for p in P]), U(t, P), R.PS[t])
    at_n = lambda n: [(pr, n) for pr in NS if n in NS[pr]]
    teams2 = [(pr, n) for pr in NS for n in NS[pr] if n >= 2]
    out = dict(source="scaling_readout_all_20261124.py, loading, copy rule and bootstrap reused (main() not run); quantity = team's final text minus a single "
                      "draft of %s, mean over the protocols run at that team size, paired by prompt, first %d prompts" % (M, NPROMPT),
               readout_json=SRC, tasks=sorted(team), task_field={t: FIELD[t] for t in team}, long_form=sorted(set(J["long_form_tasks"]) & set(team)),
               by_task={}, by_field={}, checks=[])
    for t in sorted(team):
        e = {}
        for n in NSET:
            v = per_task(t, at_n(n))
            if v is not None: e[str(n)] = dict(n_prompts=len(v[0]), **{q: round(float(v[0][:, i].mean()), 4) for i, q in enumerate(R.Q)})
        out["by_task"][t] = e
        # check 1: pooled over team sizes of 2 or more
        v = per_task(t, teams2); ref = JT["by_task"][t]["teams_minus_single_draft"]
        assert all(abs(v[0][:, i].mean() - ref[q][0]) < 1e-3 for i, q in enumerate(R.Q)), (t, v[0].mean(0), ref)
    out["checks"].append("per task, pooled over team sizes 2-16: equals teams.by_task[*].teams_minus_single_draft (%d tasks)" % len(team))
    # check 2: mean over tasks at each size, all tasks and long-form
    for gname, sel in (("all tasks", lambda t: True), ("long-form, all", lambda t: t in J["long_form_tasks"])):
        for n in NSET:
            ts = [t for t in team if sel(t) and str(n) in out["by_task"][t]]; ref = JT["groups"][gname]["by_n_minus_single_draft"][str(n)]
            m = [np.mean([out["by_task"][t][str(n)][q] for t in ts]) for q in R.Q]
            assert len(ts) == ref["n_tasks"] and all(abs(m[i] - ref[q][0]) < 1.5e-3 for i, q in enumerate(R.Q)), (gname, n, m, ref)
        out["checks"].append("mean over tasks at each team size equals teams.groups[%r].by_n_minus_single_draft" % gname)
    # per field: mean over its tasks, 95% bootstrap over prompts (the readout's boot)
    for f in sorted(set(out["task_field"].values())):
        out["by_field"][f] = {}
        for n in NSET:
            per = [per_task(t, at_n(n)) for t in sorted(team) if out["task_field"][t] == f]
            per = [p for p in per if p is not None]
            if per: out["by_field"][f][str(n)] = dict(n_tasks=len(per), **dict(zip(R.Q, R.boot(per))))
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT, "; checks passed:", *out["checks"], sep="\n  ")
    return out


if __name__ == "__main__":
    build()
