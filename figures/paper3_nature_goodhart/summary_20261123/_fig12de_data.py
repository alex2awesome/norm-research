"""Data helper for fig12d (scaling by field) and fig12e (scaling by model group); not a figure. Reads score files, writes _fig12de_data.json only.

Reuses the loading, copy rule, unit map and bootstrap of methods/taste_decomposition/rung2/pools_ext/scaling_readout_all_20261124.py (imported, its
main() not run) and the generator levels of sizes_readout.py. Every quantity is the readout's, checked against a stored readout value where one exists.

  size_prompt    the size ladder per prompt: per task and generator (Qwen 2.5, Llama 3, Gemma 3), per-unit sums of the articulated score and tacit value
                 of the candidates in the first 50 pools with >= 4 candidates (sizes_readout.py run(); copies kept, as pool_plane_sizes_all.json was written; 30 tasks since 2026-11-26).
                 CHECK: each generator's level = stored pool_plane_sizes_all.json level_a / level_tau. Per field: the change over the families' mean span
                 (mean of the three families' OLS slopes of the level on log2 parameters, times the span; the fig12 method) with a 95% bootstrap over
                 prompts (units; tasks of one prompt set share the drawn units; 2,000 draws).
  reasoning      per task, per model (Qwen 3 4B, 8B, 14B) and cap: the readout's per_group([task], cap, [model]) before the bootstrap (prompt means with
                 reasoning minus thinking off, >= 4 candidates each, >= 20 prompts), averaged over prompts. CHECK: the mean over tasks equals
                 reasoning.by_model["all tasks"]. Per field and cap: the readout's boot(per_group(field tasks, cap, three models)), over prompts.
                 CHECK at the largest cap: reasoning.by_field.
  teams_closed   closed-weight writer teams, every tag whose score files exist locally (TAGS_CLOSED; tags not fetched yet are listed as pending):
                 per writer, task and team size, the readout's pooled([task], base_ref, setups at that size) before the bootstrap, with the readout's
                 --min-prompts 14 of the Sonnet pilot. CHECK: Sonnet 5.5 on tag ag3 equals scaling_agents_sonnet_teams_20261124.json (per task, pooled
                 over sizes, and the mean over tasks at each size).
  qwen_matched   Qwen 2.5 14B teams (tags ag1, ag2) on each closed writer's tasks AND the prompts that writer's single drafts cover, same estimate.
                 CHECK: unrestricted, the Qwen values equal _fig12c_team_by_task.json.
    python3 _fig12de_data.py   -> _fig12de_data.json   (make_fig12d / make_fig12e re-run it when a score file or the readout json is newer)
"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext"); sys.path.insert(0, PE)
import scaling_readout_all_20261124 as R                                     # sets S1.SHORT |= {"tweets"} as the readout does
L, G, T2, S1 = R.L, R.G, R.T2, R.S1
OUT = os.path.join(HERE, "_fig12de_data.json")
SRC = os.path.join(L.RES, "scaling_agents_reasoning_all_20261124.json"); SRC_SON = os.path.join(L.RES, "scaling_agents_sonnet_teams_20261124.json")
SRC_SZ = os.path.join(L.RES, "pool_plane_sizes_all.json"); F12C_TEAM = os.path.join(HERE, "_fig12c_team_by_task.json")   # 2026-11-26: SRC_SZ = the size ladder on all 30 tasks (sizes_readout.py with SIZES_ALL=1)
OPEN_TAGS = ("ag1", "rb1", "rb2", "ag2", "rb3")                              # the readout's default tags (Qwen 2.5 14B teams, Qwen 3 reasoning)
# closed-weight writers: tag -> writer (lane_sonnet_teams_20261124.sh, lane_closed_teams_v2_20261125.sh); writer -> (vendor, label)
TAGS_CLOSED = {"ag3": "sonnet55agent", "ag4o": "opus55agent", "ag4h": "haiku55agent", "ag4s": "sonnet55agent", "ag4l": "gpt6lunaagent", "ag4t": "gpt61terraagent",
               "ag4p": "gpt62solagent", "ag4a": "gpt62astraagent"}     # 2026-11-26: GPT-6.2 Sol and Astra (lane_closed_teams_v4_20261126.sh)
WRITER = {"opus55agent": ("Claude", "Opus 5.5"), "sonnet55agent": ("Claude", "Sonnet 5.5"), "haiku55agent": ("Claude", "Haiku 5.5"),
          "gpt6lunaagent": ("OpenAI", "GPT-6 Luna"), "gpt61terraagent": ("OpenAI", "GPT-6.1 Terra"),
          "gpt62solagent": ("OpenAI", "GPT-6.2 Sol"), "gpt62astraagent": ("OpenAI", "GPT-6.2 Astra")}
QWEN = "qwen14b"; MINP_OPEN, MINP_CLOSED, NPROMPT = 20, 8, 50     # MINP_CLOSED 14 -> 8 on 2026-11-26: Opus 5.5 writes 8 prompts per newer set
NS_ALL = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}; NSET = (1, 2, 4, 8, 16)
THINK = ("qwen3_4b", "qwen3_8b", "qwen3_14b"); CAPS = (128, 512, 2048, 8192)
num = lambda rows: np.array([[x[0], x[1], x[2]] for x in rows], float); col = lambda rows: np.array([num(r).mean(0) for r in rows])
Q = R.Q
rng = np.random.default_rng(20261126); NB = 2000


def closed_files():
    """the closed-weight score files present now (both files of a task and tag), for the staleness check of the make scripts"""
    have = {}
    for tag in TAGS_CLOSED:
        for f in sorted(glob.glob(os.path.join(PE, f"select_scores_*__{tag}.csv"))):
            task = os.path.basename(f)[len("select_scores_"):-len(f"__{tag}.csv")]
            if os.path.exists(os.path.join(PE, f"dense_scores_{task}__{tag}.csv")): have.setdefault(tag, []).append(task)
    return have


# ============================================================ size ladder, per prompt
def size_prompt():
    SZ = json.load(open(SRC_SZ)); FAM = SZ["families"]; LINES = ("Qwen 2.5", "Llama 3", "Gemma 3")
    fams = {ln: sorted([f for f in FAM if FAM[f]["line"] == ln], key=lambda f: FAM[f]["position"]) for ln in LINES}
    J = json.load(open(SRC)); TF = J["task_field"]
    span = float(np.mean([np.log2(FAM[fs[-1]]["position"] / FAM[fs[0]]["position"]) for fs in fams.values()]))
    os.environ["SIZES_KEEP_COPIES"] = "1"                                   # pool_plane_sizes_all.json was written with the copies kept
    per = {}
    for task in SZ["tasks"]:
        ps = L.TASKS.get(task) or R.PS[task]; d = L.load(task); keep = {p["pool_id"] for p in G.load_pools(ps)[:50]}
        uf = T2.get(task).get("unit") if task in T2.REG else None; g = {}
        for ln, fs in fams.items():
            for f in fs:
                m = (d["fam"] == f) & np.isin(d["pid"], list(keep))
                P = [np.flatnonzero(m & (d["pid"] == u)) for u in np.unique(d["pid"][m])]; P = [q for q in P if len(q) >= 4]
                if len(P) < 20: continue
                g[f] = dict(unit=np.array([str(uf(d["pid"][q[0]]) if uf else d["pid"][q[0]]) for q in P]), Sa=np.array([d["a"][q].sum() for q in P]),
                            St=np.array([d["tau"][q].sum() for q in P]), N=np.array([len(q) for q in P], float))
                for k, S_ in (("level_a", "Sa"), ("level_tau", "St")):              # CHECK against the stored level
                    assert abs(g[f][S_].sum() / g[f]["N"].sum() - SZ["tasks"][task][f][k]) < 1e-9, (task, f, k)
        per[task] = dict(ps=ps, gen=g)
    del os.environ["SIZES_KEEP_COPIES"]

    def task_value(t, w=None):
        """change over the mean span for one task: (a, tau); w: unit -> weight (a bootstrap draw), None = the estimate"""
        out = []
        for S_ in ("Sa", "St"):
            s = []
            for ln, fs in fams.items():
                have = [f for f in fs if f in per[t]["gen"]]; x = np.log2([FAM[f]["position"] for f in have]); y = []
                for f in have:
                    e = per[t]["gen"][f]; ww = np.ones(len(e["N"])) if w is None else np.array([w.get(u, 0.0) for u in e["unit"]])
                    y.append((ww * e[S_]).sum() / (ww * e["N"]).sum())
                s.append(np.polyfit(x, y, 1)[0])
            out.append(float(np.mean(s)) * span)
        return out
    fields = {}
    for f in sorted({TF[t] for t in per}):
        ts = [t for t in per if TF[t] == f]; est = np.mean([task_value(t) for t in ts], 0)
        sets = {}
        for t in ts: sets.setdefault(per[t]["ps"], []).append(t)
        uni = {ps: sorted({u for t in tt for e in per[t]["gen"].values() for u in e["unit"]}) for ps, tt in sets.items()}
        bs = []
        for _ in range(NB):
            v = []
            for ps, tt in sets.items():
                cnt = np.bincount(rng.integers(0, len(uni[ps]), len(uni[ps])), minlength=len(uni[ps])); w = dict(zip(uni[ps], cnt.astype(float)))
                v += [task_value(t, w) for t in tt]
            bs.append(np.mean(v, 0))
        bs = np.array(bs)
        fields[f] = dict(n_tasks=len(ts), tasks=ts, **{q: [round(float(est[i]), 3), round(float(np.percentile(bs[:, i], 2.5)), 3), round(float(np.percentile(bs[:, i], 97.5)), 3)] for i, q in enumerate(("a", "tau"))})
    return dict(span=span, by_field=fields, by_task={t: dict(zip(("a", "tau"), [round(v, 4) for v in task_value(t)])) for t in per},
                check="every generator's level reproduces pool_plane_sizes_all.json level_a and level_tau (1e-9)")


# ============================================================ reasoning and teams, from the readout's loading
def load_all(closed_have):
    tags = tuple(L.TAGS) + ("ptx10",) + OPEN_TAGS + tuple(t for t in TAGS_CLOSED if t in closed_have)
    writers = sorted({TAGS_CLOSED[t] for t in closed_have})
    team, think, unit_of = {}, {}, {}
    for task, ps in R.PS.items():
        d = L.load(task, tags=tags)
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
        for M_ in (QWEN,) + tuple(writers):
            base = vals("agdraft__" + M_)
            if base: team.setdefault(M_, {})[task] = dict(base=base, fin={(pr, n): vals(f"ag{pr}{n}__{M_}") for pr in NS_ALL for n in NS_ALL[pr]})
        for m in THINK:
            for B in (0,) + CAPS:
                v = vals(m if B == 0 else f"{m}__rb{B}")
                if len(v) >= 20: think[(m, B)] = think.get((m, B), {}) | {task: v}
        print("loaded", task, flush=True)
    return team, think, unit_of, writers


def main():
    J = json.load(open(SRC)); TF = J["task_field"]; RE = J["reasoning"]
    have = closed_files(); pending = {t: w for t, w in TAGS_CLOSED.items() if t not in have}
    print("closed-weight tags with scores:", {t: len(v) for t, v in have.items()}, "| pending:", pending, flush=True)
    out = dict(readout_json=SRC, closed_files={t: sorted(v) for t, v in have.items()}, closed_pending={t: TAGS_CLOSED[t] for t in pending},
               writers={w: dict(vendor=v[0], label=v[1]) for w, v in WRITER.items()}, task_field=TF, checks=[])
    out["size_prompt"] = size_prompt(); out["checks"].append(out["size_prompt"]["check"])
    team, think, unit_of, writers = load_all(have)
    U = lambda t, P: np.array([unit_of[t][p] for p in P])
    # ---------------- reasoning
    def diff_rows(m, B, t):
        if t not in think.get((m, B), {}) or t not in think.get((m, 0), {}): return {}
        v, v0 = think[(m, B)][t], think[(m, 0)][t]
        return {p: num(v[p]).mean(0) - num(v0[p]).mean(0) for p in v if len(v[p]) >= 4 and len(v0.get(p, [])) >= 4}

    def per_group(ts, B, models):
        per = []
        for t in ts:
            ds = [diff_rows(m, B, t) for m in models]
            if any(len(x) < 20 for x in ds): continue
            P = [p for p in ds[0] if all(p in x for x in ds)]
            if len(P) >= 20: per.append((np.array([np.mean([x[p] for x in ds], 0) for p in P]), U(t, P), R.PS[t]))
        return per
    rbt = {}
    for m in THINK:
        for B in CAPS:
            for t in R.TASKS:
                p = per_group([t], B, [m])
                if p: rbt.setdefault(t, {}).setdefault(m, {})[f"rb{B}"] = {q: round(float(p[0][0][:, i].mean()), 4) for i, q in enumerate(Q)}
            ts = [t for t in rbt if f"rb{B}" in rbt[t].get(m, {})]; ref = RE["by_model"]["all tasks"][f"{m}__rb{B}"]
            assert len(ts) == ref["n_tasks"] and all(abs(np.mean([rbt[t][m][f"rb{B}"][q] for t in ts]) - ref[q][0]) < 1.5e-3 for q in Q), (m, B)
    out["checks"].append("reasoning per task and model: the mean over tasks equals reasoning.by_model['all tasks'] at every cap")
    rf = {}
    for f in sorted(set(TF.values())):
        for B in CAPS:
            per = per_group([t for t in R.TASKS if TF[t] == f], B, THINK)
            if per: rf.setdefault(f, {})[f"rb{B}"] = dict(n_tasks=len(per), **dict(zip(Q, R.boot(per))))
        if f in RE["by_field"] and f"rb{max(CAPS)}" in rf.get(f, {}):
            assert all(abs(rf[f][f"rb{max(CAPS)}"][q][0] - RE["by_field"][f][q][0]) < 1.5e-3 for q in Q), f
    out["checks"].append("reasoning per field: point estimates at the largest cap equal reasoning.by_field")
    out["reasoning"] = dict(by_task_model=rbt, by_field_prompt_boot=rf)
    # ---------------- teams
    def per_task(M_, t, setups, minp, prompts=None):
        T = team[M_][t]; ks = [k for k in setups if len(T["fin"][k]) >= minp]
        if not ks: return None
        P = [p for p in T["base"] if all(p in T["fin"][k] for k in ks) and (prompts is None or p in prompts)]
        if len(P) < minp: return None
        return np.array([np.mean([num(T["fin"][k][p])[0] for k in ks], 0) for p in P]) - col([T["base"][p] for p in P])
    at_n = lambda n: [(pr, n) for pr in NS_ALL if n in NS_ALL[pr]]
    teams2 = [(pr, n) for pr in NS_ALL for n in NS_ALL[pr] if n >= 2]
    C12 = json.load(open(F12C_TEAM))["by_task"]
    for t, e in C12.items():                                                   # CHECK: the Qwen loading here equals fig12c's
        for n, v in e.items():
            x = per_task(QWEN, t, at_n(int(n)), MINP_OPEN); assert x is not None and all(abs(x[:, i].mean() - v[q]) < 1e-4 for i, q in enumerate(Q)), (t, n)
    out["checks"].append("Qwen 2.5 14B teams, per task and size: equal _fig12c_team_by_task.json")
    tc, qm = {}, {}
    for W in writers:
        for t in team.get(W, {}):
            if len(team[W][t]["base"]) < MINP_CLOSED: continue
            for n in NSET:
                x = per_task(W, t, at_n(n), MINP_CLOSED)
                if x is None: continue
                tc.setdefault(W, {}).setdefault(t, {})[str(n)] = dict(n_prompts=len(x), **{q: round(float(x[:, i].mean()), 4) for i, q in enumerate(Q)})
                P = set(team[W][t]["base"])                                         # the prompts this writer's single drafts cover
                y = per_task(QWEN, t, at_n(n), MINP_CLOSED, prompts=P) if t in team[QWEN] else None
                if y is not None: qm.setdefault(W, {}).setdefault(t, {})[str(n)] = dict(n_prompts=len(y), **{q: round(float(y[:, i].mean()), 4) for i, q in enumerate(Q)})
    if "ag3" in have:                                                         # CHECK: Sonnet's first run equals its readout
        S = json.load(open(SRC_SON))["teams"]; W = "sonnet55agent"; ts9 = sorted(S["by_task"])
        for t in ts9:
            x = per_task(W, t, teams2, MINP_CLOSED); ref = S["by_task"][t]["teams_minus_single_draft"]
            assert x is not None and all(abs(x[:, i].mean() - ref[q][0]) < 1e-3 for i, q in enumerate(Q)), (t, ref)
        for n, ref in S["groups"]["all tasks"]["by_n_minus_single_draft"].items():
            m = [np.mean([tc[W][t][n][q] for t in ts9]) for q in Q]; assert all(abs(m[i] - ref[q][0]) < 1.5e-3 for i, q in enumerate(Q)), (n, m, ref)
        if "ag4s" not in have: assert sorted(tc[W]) == ts9
        out["checks"].append("Sonnet 5.5 teams (ag3): per task and per size equal scaling_agents_sonnet_teams_20261124.json")
    out["teams_closed"] = tc; out["qwen_matched"] = qm
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT, "; checks passed:", *out["checks"], sep="\n  ")


if __name__ == "__main__":
    main()
