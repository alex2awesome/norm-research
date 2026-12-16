"""Data helper for fig12 (not a figure): the team's final text minus a single draft, PER PROTOCOL AND TEAM SIZE, for the task groups
"nine first tasks" and "all tasks".

Why: scaling_agents_reasoning_all_20261124.json stores per-protocol values ("setups") only over all tasks; fig12 panel c on the nine first
tasks needs them on those nine. This reuses the loading, copy rule and bootstrap of
methods/taste_decomposition/rung2/pools_ext/scaling_readout_all_20261124.py (imported, its main() not run) and its `pooled` estimate with one
setup: per task, mean over prompts of (final text - mean of that prompt's single drafts), then the mean over tasks; 95% bootstrap over prompts.
Checks itself against the json: the all-task values must equal json teams.setups[*].minus_single_draft, and the per-n pooled values of the
nine first tasks must equal json teams.groups["nine first tasks"].by_n_minus_single_draft (point estimates).
    python3 _fig12_team_protocols.py   -> _fig12_team_protocols.json (read by make_fig12_*.py)
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext"); sys.path.insert(0, PE)
import scaling_readout_all_20261124 as R                                     # sets S1.SHORT |= {"tweets"} as the readout does
L, G, T2, S1 = R.L, R.G, R.T2, R.S1
M, MINP, NPROMPT, TAGS = "qwen14b", 20, 50, ("ag1", "rb1", "rb2", "ag2", "rb3")
NS = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}
num = lambda rows: np.array([[x[0], x[1], x[2]] for x in rows], float); col = lambda rows: np.array([num(r).mean(0) for r in rows])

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


def pooled(ts, setups):
    """the readout's pooled(ts, base_ref, setups): mean over the setups a task has, minus the single drafts, paired by prompt"""
    per = []
    for t in ts:
        T = team[t]; ks = [k for k in setups if has(t, k)]
        if not ks: continue
        P = [p for p in T["base"] if all(p in T["fin"][k] for k in ks)]
        if len(P) >= MINP: per.append((np.array([np.mean([num(T["fin"][k][p])[0] for k in ks], 0) for p in P]) - col([T["base"][p] for p in P]), U(t, P), R.PS[t]))
    return (R.boot(per) if per else None), len(per)


J = json.load(open(os.path.join(L.RES, "scaling_agents_reasoning_all_20261124.json")))["teams"]
out = dict(source="scaling_readout_all_20261124.py, loading and bootstrap reused; quantity = team's final text minus a single draft of qwen14b, paired by prompt",
           groups={})
for gname, sel in (("nine first tasks", lambda t: t in R.FIRST9), ("all tasks", lambda t: True)):
    ts = [t for t in sorted(team) if sel(t)]; g = {}
    for pr, ns in NS.items():
        for n in ns:
            v, nt = pooled(ts, [(pr, n)])
            if v: g[f"{pr}{n}"] = dict(protocol=pr, n=n, n_tasks=nt, tasks=[t for t in ts if has(t, (pr, n))], **dict(zip(R.Q, v)))
    out["groups"][gname] = g
    # checks against the json
    for n in (1, 2, 4, 8, 16):
        v, nt = pooled(ts, [(pr, n) for pr in NS if n in NS[pr]]); ref = J["groups"][gname]["by_n_minus_single_draft"][str(n)]
        assert nt == ref["n_tasks"] and all(abs(v[i][0] - ref[q][0]) < 1e-3 for i, q in enumerate(R.Q)), (gname, n, v, ref)
    if gname == "all tasks":
        for k, e in g.items():
            ref = J["setups"][k]["minus_single_draft"]; assert e["n_tasks"] == J["setups"][k]["n_tasks"] and all(abs(e[q][0] - ref[q][0]) < 1e-3 for q in R.Q), (k, e, ref)
    print(gname, {k: (e["n_tasks"], e["a"][0], e["tau"][0]) for k, e in g.items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "_fig12_team_protocols.json"), "w"), indent=1); print("wrote _fig12_team_protocols.json; checks against the json passed")
