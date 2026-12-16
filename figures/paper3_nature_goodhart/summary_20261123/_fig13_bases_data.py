"""Data helper for ALTERNATIVE SCORINGS of fig13 panels b and c (2026-11-29); not a figure. Writes _fig13_bases_data.json.

2026-11-29: the articulated model's pick may sit closer to the articulated score without saying much about a model's average generation, so
alternative scorings are computed: every generation scored, the dense model's pick scored, and a random subsample of generations scored.

For the texts one generator (b) or one checkpoint (c) wrote for one prompt, on the plane of sizes_readout_lib.load (a = articulated score, tau = tacit
value; s.d. of the task's human reference items, zero = their mean), with the conventions of ladder_sizes_readout.py and ptx_readout.py (first 50
prompts, prompts with at least four texts, at least 20 prompts):
  all    every text (the mean of the prompt's texts)
  art    the text the articulated model ranks first (the pick of the other versions; ties: their mean)
  full   the text the full model ranks first
  rand   one text drawn at random per prompt (one fixed draw; rand_sd = s.d. of the group means over 200 draws)
level = mean over prompts; gain = level minus the 'all' level (the pick minus the mean of the texts it was picked from: the y of b and c so far).
The 'all' level is the mean of prompt means, so that level(art) - level(all) is the stored pick value exactly; pool_plane_ptx.json's level_a and
level_tau pool the texts instead (difference printed below).
    python3 _fig13_bases_data.py   -> _fig13_bases_data.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PE = os.path.join(ROOT, "methods", "taste_decomposition", "rung2", "pools_ext")
for p in (PE, os.path.dirname(PE), os.path.join(os.path.dirname(os.path.dirname(PE)), "fusion")): sys.path.insert(0, p)
import gen_spec as G
from sizes_readout_lib import TASKS, TAGS, FAM, load
RES = os.path.join(ROOT, "methods", "taste_decomposition", "results", "goodhart_v2"); OUT = os.path.join(HERE, "_fig13_bases_data.json")
PTX_TAGS = tuple(f"ptx{i}" for i in range(1, 40)) + ("ptx7h",) + tuple(f"cfs{i}" for i in range(1, 9))        # ptx_readout.PTX_TAGS (that script runs on import)
C_TASKS = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
C_LADDERS = {                                                         # _fig13_oneaxis.C_LADDERS: name -> (checkpoints, smallest tier)
    "Tulu 3 8B": (["llama8b_base__doc", "tulu8b_sft__doc", "tulu8b_dpo__doc", "tulu8b__doc"], True),
    "OLMo 3 7B Instruct": (["olmo7b_base__doc", "olmo7b_inst_sft__doc", "olmo7b_inst_dpo__doc", "olmo7b_inst__doc"], True),
    "OLMo 3 7B Think": (["olmo7b_base__doc", "olmo7b_think_sft__doc", "olmo7b_think_dpo__doc", "olmo7b_think__doc"], True),
    "Tulu 3 70B": (["llama70b_base__doc", "tulu70b_sft__doc", "tulu70b_dpo__doc", "tulu70b__doc"], False),
    "OLMo 3 32B Instruct": (["olmo32b_base__doc", "olmo32b_inst_sft__doc", "olmo32b_inst_dpo__doc", "olmo32b_inst__doc"], False),
    "OLMo 3 32B Think": (["olmo32b_base__doc", "olmo32b_think_sft__doc", "olmo32b_think_dpo__doc", "olmo32b_think__doc"], False)}
BASES = ("all", "art", "full", "rand"); Q = ("a", "tau"); NB, NDRAW = 5000, 200
rng = np.random.default_rng(20261129); r3 = lambda v: [round(float(x), 4) for x in np.atleast_1d(v)]


def levels(d, P, draws=0):
    """P: index arrays, one per prompt -> {basis: [a, tau]} (mean over prompts), and the random-draw levels of `draws` further draws"""
    a, tau, A, D = d["a"], d["tau"], d["A"], d["D"]
    pk = lambda sel: [float(np.mean([x[sel(q)].mean() for q in P])) for x in (a, tau)]
    e = dict(all=pk(lambda q: q), art=pk(lambda q: q[A[q] == A[q].max()]), full=pk(lambda q: q[D[q] == D[q].max()]), rand=pk(lambda q: q[[rng.integers(len(q))]]))
    more = np.array([pk(lambda q: q[[rng.integers(len(q))]]) for _ in range(draws)]) if draws else None
    return e, more


def boot(M):
    """tasks x positions -> est, lo, hi (95% bootstrap over tasks)"""
    M = np.asarray(M, float); idx = rng.integers(0, len(M), (NB, len(M))); bs = M[idx].mean(1)
    return dict(est=r3(M.mean(0)), lo=r3(np.percentile(bs, 2.5, 0)), hi=r3(np.percentile(bs, 97.5, 0)))


def main():
    out = dict(bases=list(BASES), checks=[])
    # ================================================================== c: post-training ladders
    X = json.load(open(os.path.join(RES, "pool_plane_ptx.json")))["sources"]; SRC = sorted({s for ck, _ in C_LADDERS.values() for s in ck})
    V = {s: {} for s in SRC}; RD = {s: {} for s in SRC}; mx_pick = mx_pool = 0.0
    for t in C_TASKS:
        d = load(t, tags=PTX_TAGS + TAGS); keep = [p["pool_id"] for p in G.load_pools(TASKS[t])[:50]]; inpool = np.isin(d["pid"], keep)
        for s in SRC:
            m = (d["fam"] == s) & inpool; P = [np.flatnonzero(m & (d["pid"] == u)) for u in keep]; P = [q for q in P if len(q) >= 4]; assert len(P) >= 20, (s, t)
            e, more = levels(d, P, NDRAW); V[s][t] = e; RD[s][t] = more; j = X[s]["tasks"][t]; g = np.concatenate(P)
            mx_pick = max(mx_pick, abs(e["art"][1] - e["all"][1] - j["tau_pick"][0]), abs(e["art"][0] - e["all"][0] - j["a_pick"]))
            mx_pool = max(mx_pool, abs(e["all"][0] - j["level_a"]), abs(e["all"][1] - j["level_tau"]), abs(float(d["a"][g].mean()) - j["level_a"]))
        print("c loaded", t, flush=True)
    assert mx_pick < 1e-9, mx_pick
    out["checks"] += ["c: the articulated pick minus the mean of its drafts equals pool_plane_ptx.json tau_pick and a_pick for %d checkpoints x %d tasks (1e-9)" % (len(SRC), len(C_TASKS)),
                      "c: the level of every draft as the mean of prompt means differs from pool_plane_ptx.json level_a / level_tau (drafts pooled) by at most %.4f" % mx_pool]
    val = lambda basis, n, qi: np.array([[V[s][t][basis][qi] - (V[s][t]["all"][qi] if basis.endswith("_gain") else 0) for t in C_TASKS] for s in C_LADDERS[n][0]]) if not basis.endswith("_gain") else \
        np.array([[V[s][t][basis[:-5]][qi] - V[s][t]["all"][qi] for t in C_TASKS] for s in C_LADDERS[n][0]])
    C = dict(tasks=C_TASKS, ladders={n: dict(small=bool(sm), sources=ck) for n, (ck, sm) in C_LADDERS.items()}, values={}, group={}, rand_sd={})
    GR = {"small": [n for n in C_LADDERS if C_LADDERS[n][1]], "large": [n for n in C_LADDERS if not C_LADDERS[n][1]]}
    for basis in BASES + ("art_gain", "full_gain"):
        C["values"][basis] = {n: {q: [r3(row) for row in val(basis, n, qi)] for qi, q in enumerate(Q)} for n in C_LADDERS}; C["group"][basis] = {}
        for gk, names in GR.items():
            e = {}
            for qi, q in enumerate(Q):
                M = np.mean([val(basis, n, qi) for n in names], 0)                 # steps x tasks, mean over the group's ladders
                e[q] = dict(level=boot(M.T), change=boot((M - M[0]).T))
            Md = np.mean([val(basis, n, 0) - val(basis, n, 1) for n in names], 0); e["a_minus_tau_change"] = boot((Md - Md[0]).T)
            C["group"][basis][gk] = e
    for gk, names in GR.items():                                             # noise of the random draw: s.d. over draws of the group mean at each step
        R_ = np.mean([[[RD[s][t] for t in C_TASKS] for s in C_LADDERS[n][0]] for n in names], 0).mean(1)      # steps x draws x 2
        C["rand_sd"][gk] = {q: r3(R_[:, :, qi].std(1, ddof=1)) for qi, q in enumerate(Q)}
    out["c"] = C
    # ================================================================== b: criteria ladder generators (the reference picks do not depend on the number of criteria)
    LJ = json.load(open(os.path.join(RES, "pool_plane_sizes_ladder.json"))); CLOSED = {f for f in FAM if FAM[f][0] in ("Claude", "OpenAI")}; B = {}; mx = 0.0
    for t, ps in TASKS.items():
        z = np.load(os.path.join(PE, "ladder", f"ladder_sizes_{t}.npz"), allow_pickle=True); d = load(t); has = np.isin(d["ids"].astype(str), z["ids"].astype(str))
        keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]
        for g in FAM:
            m = (d["fam"] == g) & np.isin(d["pid"], keep) & has; P = [np.flatnonzero(m & (d["pid"] == u)) for u in np.unique(d["pid"][m])]; P = [q for q in P if len(q) >= 4]
            if len(P) < 20: continue
            e, _ = levels(d, P); B.setdefault(g, {})[t] = e; j = LJ["generated"][g][t]["all"]
            mx = max(mx, abs(e["art"][1] - e["all"][1] - j["tau"]), abs(e["art"][0] - e["all"][0] - j["a"]))
        print("b loaded", t, flush=True)
    assert mx < 1e-9 and set(B) == set(LJ["generated"]) and all(set(B[g]) == set(LJ["generated"][g]) for g in B), mx
    out["checks"].append("b: the articulated pick (all criteria) minus the mean of the six texts equals pool_plane_sizes_ladder.json for %d generators (1e-9)" % len(B))
    ts = list(TASKS); GB = {"open": [g for g in B if g not in CLOSED], "closed": [g for g in B if g in CLOSED], "all": list(B)}
    out["b"] = dict(tasks=ts, generators={g: dict(closed=g in CLOSED, tasks=sorted(B[g]), **{basis: {t: r3(B[g][t][basis]) for t in B[g]} for basis in BASES}) for g in B}, group={})
    for gk, gs in GB.items():
        e = {}
        for basis in BASES:
            for qi, q in enumerate(Q):
                lv = [[np.mean([B[g][t][basis][qi] for g in gs if t in B[g]])] for t in ts]
                gn = [[np.mean([B[g][t][basis][qi] - B[g][t]["all"][qi] for g in gs if t in B[g]])] for t in ts]
                e.setdefault(basis, {})[q] = dict(level=[x[0] for x in boot(lv).values()], gain=[x[0] for x in boot(gn).values()])
        out["b"]["group"][gk] = dict(n=len(gs), **e)
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT); print(*out["checks"], sep="\n")
    f = lambda e: "%+.2f (%+.2f to %+.2f)" % tuple(e)
    print("\nc, levels at each step and change from pretrained to final (95% bootstrap interval over tasks)")
    for basis in BASES + ("art_gain", "full_gain"):
        for gk in GR:
            e = C["group"][basis][gk]; ch = lambda q: f([e[q]["change"][k][-1] for k in ("est", "lo", "hi")])
            print("  %-9s %-5s articulated %s  change %s | tacit %s  change %s" % (basis, gk, " ".join("%+.2f" % x for x in e["a"]["level"]["est"]), ch("a"), " ".join("%+.2f" % x for x in e["tau"]["level"]["est"]), ch("tau")))
    print("  s.d. of the random-draw group means over %d draws:" % NDRAW, C["rand_sd"])
    print("\nb, group means over generators (level; and minus the mean of the six texts)")
    for gk in GB:
        for basis in BASES:
            e = out["b"]["group"][gk][basis]; print("  %-6s (%2d) %-5s level a %s tau %s | minus mean a %s tau %s" % (gk, out["b"]["group"][gk]["n"], basis, f(e["a"]["level"]), f(e["tau"]["level"]), f(e["a"]["gain"]), f(e["tau"]["gain"])))


if __name__ == "__main__":
    main()
