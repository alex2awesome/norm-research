#!/usr/bin/env python3
"""Checks on the Sonnet agent-team run (tag ag3) before its results are read:
  1. the agents' single drafts against Sonnet 5.5 written through the API (source sonnet55, conditions plain and plain_b) on the same prompts:
     the three scores should agree if writing in batches inside an agent did not change the text
  2. the agents' single drafts against the single drafts of Qwen 2.5 14B (tag ag1) on the same prompts
  3. text length (words) of every setup, since the Sonnet aggregator lengthens long answers
  4. length-adjusted team effect on the long-form tasks: the team final minus the single draft of the same prompt, regressed on the log length ratio
  python3 sonnet_teams_check_20261124.py            -> results/goodhart_v2/scaling_agents_sonnet_teams_checks_20261124.json
"""
import csv, json, sys
import numpy as np
import gen_spec as G
import sizes_readout_lib as L
import scaling_readout_20261124 as S1
csv.field_size_limit(10 ** 9); rng = np.random.default_rng(7); NB = 2000
M = "sonnet55agent"; TASKS = {t: ps for t, ps in L.TASKS.items() if ps != "reedsy"}; TASKS["peer_curation"] = "peer_curation"
LONG = {t for t, ps in TASKS.items() if G.maxtok(ps) >= 1200}
SETUPS = ["ind1", "ind2", "ind4", "ind8", "ref2", "ref4", "orc2", "orc4", "orc8"]


def boot(per):
    """per: list of arrays [n prompts, k] (one per task) -> mean over tasks with a 95% interval, prompts resampled within task"""
    per = [np.asarray(v, float) for v in per if len(v)]
    if not per: return None
    est = np.mean([v.mean(0) for v in per], 0); bs = np.array([np.mean([v[rng.integers(0, len(v), len(v))].mean(0) for v in per], 0) for _ in range(NB)])
    return [[round(float(est[j]), 3), round(float(np.percentile(bs[:, j], 2.5)), 3), round(float(np.percentile(bs[:, j], 97.5)), 3)] for j in range(len(est))]


def main():
    out = dict(model=M, tasks=list(TASKS), long_form=sorted(LONG)); A, Q, W, LA = [], [], {s: [] for s in ["draft"] + SETUPS}, {s: ([], []) for s in SETUPS}
    for t, ps in TASKS.items():
        d = L.load(t, tags=tuple(L.TAGS) + ("ag1", "ag2", "ag3"))
        if d is None: print("no scores", t); continue
        P = [p["pool_id"] for p in G.load_pools(ps)[:16]]; idx = {i: j for j, i in enumerate(d["ids"])}
        def by_prompt(src, conds=None):
            o = {}
            for cid, r in S1.texts(ps, src).items():
                if cid in idx and r["pool_id"] in P and (conds is None or r["condition"] in conds):
                    j = idx[cid]; o.setdefault(r["pool_id"], []).append((d["a"][j], d["zd"][j], d["tau"][j], len(r["text"].split())))
            return {p: np.mean(v, 0) for p, v in o.items()}
        ag = by_prompt("agdraft__" + M); api = by_prompt("sonnet55", ("plain", "plain_b")); qw = by_prompt("agdraft__qwen14b")
        if len(ag) < 10: print("no agent drafts scored", t); continue
        c = [p for p in P if p in ag and p in api]; A.append(np.array([ag[p][:3] - api[p][:3] for p in c]))
        c2 = [p for p in P if p in ag and p in qw]
        if c2: Q.append(np.array([ag[p][:3] - qw[p][:3] for p in c2]))
        out.setdefault("by_task", {})[t] = dict(n_prompts=len(ag), n_with_api=len(c), agent_draft=[round(float(x), 3) for x in np.mean([ag[p][:3] for p in ag], 0)],
                                                api_plain=[round(float(x), 3) for x in np.mean([api[p][:3] for p in c], 0)] if c else None,
                                                qwen14b_draft=[round(float(x), 3) for x in np.mean([qw[p][:3] for p in c2], 0)] if c2 else None)
        W["draft"].append(np.mean([ag[p][3] for p in ag]))
        for s in SETUPS:
            f = by_prompt("ag%s__%s" % (s, M)); cc = [p for p in f if p in ag]
            if not cc: continue
            W[s].append(np.mean([f[p][3] for p in cc]))
            if t in LONG:
                LA[s][0].extend(np.log(f[p][3] / ag[p][3]) for p in cc); LA[s][1].extend(f[p][:3] - ag[p][:3] for p in cc)
    Qn = ("articulated", "full_model", "tacit")
    out["agent_draft_minus_api_plain"] = dict(zip(Qn, boot(A))) if A else None; out["agent_draft_minus_qwen14b_draft"] = dict(zip(Qn, boot(Q))) if Q else None
    out["mean_words"] = {s: round(float(np.mean(v)), 1) for s, v in W.items() if v}
    out["mean_words_long_form"] = None
    # long-form tasks: effect of the team at equal length (intercept of difference ~ log length ratio), prompts pooled over the long-form tasks and setups of two or more agents
    x = np.concatenate([LA[s][0] for s in SETUPS if s != "ind1" and LA[s][0]]) if any(LA[s][0] for s in SETUPS) else np.array([])
    if len(x) > 20:
        Y = np.concatenate([np.array(LA[s][1]) for s in SETUPS if s != "ind1" and LA[s][0]]); X = np.c_[np.ones(len(x)), x]
        fit = lambda ix: np.linalg.lstsq(X[ix], Y[ix], rcond=None)[0]; b = fit(np.arange(len(x))); bs = np.array([fit(rng.integers(0, len(x), len(x))) for _ in range(NB)])
        out["long_form_length_adjustment"] = dict(n_texts=len(x), mean_log_length_ratio=round(float(x.mean()), 3), raw_difference=dict(zip(Qn, [round(float(v), 3) for v in Y.mean(0)])),
                                                  at_equal_length={q: [round(float(b[0, j]), 3), round(float(np.percentile(bs[:, 0, j], 2.5)), 3), round(float(np.percentile(bs[:, 0, j], 97.5)), 3)] for j, q in enumerate(Qn)},
                                                  per_doubling_of_length={q: [round(float(b[1, j] * np.log(2)), 3), round(float(np.percentile(bs[:, 1, j], 2.5) * np.log(2)), 3), round(float(np.percentile(bs[:, 1, j], 97.5) * np.log(2)), 3)] for j, q in enumerate(Qn)},
                                                  note="texts of one prompt are not independent; the interval resamples texts and is too narrow")
    json.dump(out, open(L.RES / "scaling_agents_sonnet_teams_checks_20261124.json", "w"), indent=1)
    for k in ("agent_draft_minus_api_plain", "agent_draft_minus_qwen14b_draft", "mean_words", "long_form_length_adjustment"): print(k, json.dumps(out.get(k)))
    for t, v in out.get("by_task", {}).items(): print("  %-32s prompts %2d | agent draft %s | API plain %s | Qwen 2.5 14B draft %s" % (t, v["n_prompts"], v["agent_draft"], v["api_plain"], v["qwen14b_draft"]))


if __name__ == "__main__":
    main()
