#!/usr/bin/env python3
"""Readout of the agent-team pilot and the reasoning-budget ladders (2026-11-24). Laptop, CPU only.

Same plane as sizes_readout.py (sizes_readout_lib.load): a = articulated score, full = full-model score, both in s.d. of the task's human
reference items; tacit value = full - b * a, standardised on the human items. First 50 prompts of each pool set.
  python3 scaling_readout_20261124.py [--tags ag1 rb1 rb2]
  -> results/goodhart_v2/scaling_agents_reasoning_20261124.json and .md

TEAMS (sources ag<protocol><n>__<model>, one final text per prompt; agdraft__<model> = four single drafts per prompt, averaged per prompt)
  level of the final text on the three quantities; difference from the single draft and from the one-agent control, paired by prompt; change
  per doubling of the team (least-squares slope of the prompt's value on log2 n, averaged over prompts and tasks). "ind1" is one draft followed
  by the same rewrite step: the control for the extra pass.
  Aggregator as a selector (independent teams of 2 and 4, whose drafts are the scored single drafts): the final text, the articulated model's
  pick and the full model's pick among the SAME drafts, each minus the mean of those drafts.
REASONING (sources <model>__rb<B>, six candidates per prompt as in the size ladder; B = 0 is the thinking-off source <model>)
  levels, the difference from thinking off paired by prompt, and the selection loss of sizes_readout.py: tacit value of the articulated
  model's pick minus the pool mean (tau_pick), with the realised reasoning tokens from think_trace_*.csv.
Candidates that reproduce the human original of their prompt (rule of ptx_copy_check.py) are dropped and counted.
Intervals: 95%, 2,000 bootstrap draws over prompts within task (units where the task groups prompts), then the mean over tasks.
"""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sizes_readout_lib as L
G, T2 = L.G, L.T2
csv.field_size_limit(10 ** 9)
rng = np.random.default_rng(20261124); NB = 2000
norm = lambda s: re.findall(r"[a-z0-9]+", s.lower()); grams = lambda w, n=6: {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
SHORT = {"hashtagwars_verdict", "bbc", "homepage"}
ci = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
Q = ("a", "zd", "tau")
f3 = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(x)
NAME = {"patent_outcome": "Patent claims", "homepage_curation_storygrouped": "Homepage headlines", "bbc_mostread": "BBC headlines", "reedsy_contest": "Reedsy stories", "so_votes": "Stack Overflow (votes)",
        "so_accepted": "Stack Overflow (accepted)", "hashtagwars_verdict": "Hashtag jokes", "mathse_bounty": "Math.SE answers", "peer_bestpaper": "Paper abstracts"}


def texts(poolset, src):
    f = HERE / f"candidates_{poolset}_{src}.csv"
    return {r["cand_id"]: r for r in csv.DictReader(open(f))} if f.exists() else {}


def is_copy(poolset, pool, text):
    src = pool.get("source")
    if not src or not text: return False
    w, sw = norm(text), norm(src)
    if poolset in SHORT: return w == sw
    g = grams(w); return bool(g) and len(g & grams(sw)) / len(g) >= .25


def boot(per_task):
    """per_task: list of (values per prompt [n, k], unit per prompt) -> mean over tasks of the task means [k], and its interval"""
    est = np.mean([v.mean(0) for v, _ in per_task], 0); bs = []
    for _ in range(NB):
        m = []
        for v, u in per_task:
            uu = np.unique(u); idx = np.concatenate([np.flatnonzero(u == x) for x in rng.choice(uu, len(uu))]); m.append(v[idx].mean(0))
        bs.append(np.mean(m, 0))
    bs = np.array(bs); return [[round(float(est[j]), 3)] + ci(bs[:, j]) for j in range(len(est))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", default=["ag1", "rb1", "rb2"]); ap.add_argument("--team-model", default="qwen14b")
    ap.add_argument("--base-tags", nargs="+", default=["ptx10"], help="tags that hold the thinking-off sources (Qwen 3 chat models: ptx10)")
    ap.add_argument("--think-models", nargs="+", default=["qwen3_14b", "qwen3_8b", "qwen3_4b"]); ap.add_argument("--budgets", nargs="+", type=int, default=[128, 512, 2048, 8192])
    a = ap.parse_args(); M = a.team_model
    NS = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}; PN = {"ind": "independent, then aggregate", "ref": "refine, then aggregate", "orc": "orchestrator and workers"}
    team, think, dropped = {}, {}, {}
    for task, ps in L.TASKS.items():
        d = L.load(task, tags=tuple(L.TAGS) + tuple(a.base_tags) + tuple(a.tags))
        if d is None: print("no scores:", task); continue
        pools = {p["pool_id"]: p for p in G.load_pools(ps)}; keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]
        uf = T2.get(task).get("unit") if task in T2.REG else None; unit = {p: (uf(p) if uf else p) for p in keep}
        idx = {i: j for j, i in enumerate(d["ids"])}
        def vals(src):
            """-> {prompt: [rows of (a, zd, tau, raw articulated score, characters, condition)]} for one source, copies of the human original dropped"""
            tx = texts(ps, src); out = {}
            for cid, r in tx.items():
                if r["pool_id"] not in unit or cid not in idx: continue
                if is_copy(ps, pools[r["pool_id"]], G.clean(ps, r["text"])): dropped[src] = dropped.get(src, 0) + 1; continue
                j = idx[cid]; out.setdefault(r["pool_id"], []).append((d["a"][j], d["zd"][j], d["tau"][j], d["A"][j], len(r["text"]), r["condition"]))
            return out
        base = vals("agdraft__" + M)
        if base: team[task] = dict(base=base, fin={(pr, n): vals(f"ag{pr}{n}__{M}") for pr in NS for n in NS[pr]}, unit=unit)
        for m in a.think_models:
            for B in [0] + a.budgets:
                src = m if B == 0 else f"{m}__rb{B}"; v = vals(src)
                if len(v) < 20: continue
                tf = HERE / f"think_trace_{ps}_{src}.csv"; rt = [(float(r["reasoning_tokens"]), float(r["closed"])) for r in csv.DictReader(open(tf))] if tf.exists() else []
                think.setdefault((m, B), {})[task] = dict(v=v, unit=unit, rt=rt)
    num = lambda rows: np.array([[x[0], x[1], x[2]] for x in rows], float)
    out = dict(tags=a.tags, teams={}, reasoning={}, dropped_copies=dropped)
    md = ["# Agent teams and reasoning budgets on the preference plane (2026-11-24)", "",
          "Scores are in s.d. of each task's human reference items; zero is the average human item. Mean over tasks, 95% bootstrap interval over prompts.", ""]
    # ================= teams
    if team:
        tasks = sorted(team); col = lambda rows: np.array([num(r).mean(0) for r in rows])
        def level(get, ts=tasks):
            per = []
            for t in ts:
                T = team[t]; g = get(T); P = [p for p in g if p in T["base"]]
                if len(P) >= 20: per.append((col([g[p] for p in P]), np.array([T["unit"][p] for p in P])))
            return (boot(per) if per else None), len(per)
        def diff(get, ref, ts=tasks):
            per = []
            for t in ts:
                T = team[t]; g = get(T); r0 = ref(T); P = [p for p in g if p in r0]
                if len(P) >= 20: per.append((col([g[p] for p in P]) - col([r0[p] for p in P]), np.array([T["unit"][p] for p in P])))
            return boot(per) if per else None
        O = out["teams"]; O["model"] = M; O["tasks"] = tasks
        O["single_draft"], _ = level(lambda T: T["base"])
        md += [f"## Teams of {M} ({len(tasks)} tasks)", "", "| Setup | Agents | Articulated score | Full-model score | Tacit value | Tacit value minus single draft | Tacit value minus one-agent control | Length relative to a single draft |", "|---|---|---|---|---|---|---|---|"]
        md.append("| single draft | 1 | " + " | ".join(f3(x) for x in O["single_draft"]) + " | 0 | | 1.00 |")
        for pr in NS:
            for n in NS[pr]:
                lv, nt = level(lambda T: T["fin"][(pr, n)])
                if lv is None: continue
                df = diff(lambda T: T["fin"][(pr, n)], lambda T: T["base"]); dc = diff(lambda T: T["fin"][(pr, n)], lambda T: T["fin"][("ind", 1)]) if (pr, n) != ("ind", 1) else None
                chars = np.mean([np.mean([r[0][4] for r in T["fin"][(pr, n)].values()]) / max(np.mean([np.mean([x[4] for x in r]) for r in T["base"].values()]), 1) for T in team.values() if T["fin"][(pr, n)]])
                O[f"{pr}{n}"] = dict(protocol=PN[pr], n=n, level=dict(zip(Q, lv)), minus_single_draft=dict(zip(Q, df)), minus_one_agent_control=dict(zip(Q, dc)) if dc else None, n_tasks=nt, length_ratio_to_single_draft=round(float(chars), 2))
                md.append(f"| {PN[pr]}" + (" (control: one draft, one rewrite)" if (pr, n) == ("ind", 1) else "") + f" | {n} | " + " | ".join(f3(x) for x in lv) + f" | {f3(df[2])} | {f3(dc[2]) if dc else ''} | {chars:.2f} |")
        md += ["", "| Setup | Change per doubling of the team: articulated score | Full-model score | Tacit value |", "|---|---|---|---|"]
        for pr in NS:
            ns = NS[pr]
            per = []
            for t in tasks:
                T = team[t]; P = [p for p in T["base"] if all(p in T["fin"][(pr, n)] for n in ns)]
                if len(P) < 20: continue
                Y = np.array([[num(T["fin"][(pr, n)][p])[0] for n in ns] for p in P]); x = np.log2(ns) - np.mean(np.log2(ns))
                per.append(((Y * x[None, :, None]).sum(1) / (x ** 2).sum(), np.array([T["unit"][p] for p in P])))
            if not per: continue
            s = boot(per); O[f"slope_{pr}"] = dict(protocol=PN[pr], ns=ns, per_doubling=dict(zip(Q, s)))
            md.append(f"| {PN[pr]} (n = {ns[0]} to {ns[-1]}) | " + " | ".join(f3(x) for x in s) + " |")
        # all teams of two or more agents pooled: against the single draft and against the control, overall and by task
        teams2 = [(pr, n) for pr in NS for n in NS[pr] if n >= 2]
        def pooled(ref, ts, setups=teams2):
            per = []
            for t in ts:
                T = team[t]; r0 = ref(T); P = [p for p in T["base"] if p in r0 and all(p in T["fin"][k] for k in setups)]
                if len(P) >= 20: per.append((np.array([np.mean([num(T["fin"][k][p])[0] for k in setups], 0) for p in P]) - col([r0[p] for p in P]), np.array([T["unit"][p] for p in P])))
            return boot(per) if per else None
        O["by_n_minus_single_draft"] = {str(n): dict(zip(Q, pooled(lambda T: T["base"], tasks, [(pr, n) for pr in NS if n in NS[pr]]))) for n in (1, 2, 4, 8, 16)}
        O["all_teams_minus_single_draft"] = dict(zip(Q, pooled(lambda T: T["base"], tasks))); O["all_teams_minus_control"] = dict(zip(Q, pooled(lambda T: T["fin"][("ind", 1)], tasks)))
        md += ["", "| Mean of the 11 teams of two or more agents | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|",
               "| minus the single draft | " + " | ".join(f3(O["all_teams_minus_single_draft"][q]) for q in Q) + " |", "| minus the one-agent control | " + " | ".join(f3(O["all_teams_minus_control"][q]) for q in Q) + " |"]
        md += ["", "| Task | Single draft: articulated | full | tacit | 11 teams minus single draft: articulated | full | tacit | minus control: tacit |", "|---|---|---|---|---|---|---|---|"]
        O["by_task"] = {}
        for t in tasks:
            lv, _ = level(lambda T: T["base"], [t]); d1 = pooled(lambda T: T["base"], [t]); d2 = pooled(lambda T: T["fin"][("ind", 1)], [t])
            if lv is None or d1 is None: continue
            O["by_task"][t] = dict(single_draft=dict(zip(Q, lv)), teams_minus_single_draft=dict(zip(Q, d1)), teams_minus_control=dict(zip(Q, d2)))
            md.append(f"| {NAME[t]} | " + " | ".join("%+.2f" % x[0] for x in lv) + " | " + " | ".join(f3(x) for x in d1) + f" | {f3(d2[2])} |")
        # the aggregator as a selector among the same drafts
        md += ["", "Independent teams whose drafts are all scored (2 and 4 agents): three ways of turning the same drafts into one text, each minus the mean of those drafts.", "",
               "| Agents | Choice | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|"]
        O["aggregator_as_selector"] = {}
        for n in (2, 4):
            per = {k: [] for k in ("team", "articulated", "full")}
            for t in tasks:
                T = team[t]; rows = {k: [] for k in per}; U = []
                for p, fin in T["fin"][("ind", n)].items():
                    dr = {x[5]: x for x in T["base"].get(p, [])}
                    if not all(f"s{i}" in dr for i in range(n)): continue
                    D = [dr[f"s{i}"] for i in range(n)]; X = num(D); mu = X.mean(0); A = np.array([x[3] for x in D])
                    rows["team"].append(num(fin)[0] - mu); rows["articulated"].append(X[A == A.max()].mean(0) - mu); rows["full"].append(X[X[:, 1] == X[:, 1].max()].mean(0) - mu); U.append(T["unit"][p])
                if len(U) >= 20:
                    for k in per: per[k].append((np.array(rows[k]), np.array(U)))
            for k, lab in (("team", "the team's final text"), ("articulated", "the articulated model's pick"), ("full", "the full model's pick")):
                if not per[k]: continue
                b = boot(per[k]); O["aggregator_as_selector"][f"n{n}_{k}"] = dict(zip(Q, b)); md.append(f"| {n} | {lab} | " + " | ".join(f3(x) for x in b) + " |")
        md.append("")
    # ================= reasoning
    if think:
        md += ["## Reasoning budget (cap on reasoning tokens; 0 = thinking off)", "", "| Model | Cap | Reasoning tokens used (mean) | Closed by the model | Articulated score | Full-model score | Tacit value | Tacit value of the articulated model's pick, minus pool mean | Tasks |", "|---|---|---|---|---|---|---|---|---|"]
        order = sorted(think.items(), key=lambda kv: (a.think_models.index(kv[0][0]), kv[0][1])); D2 = []; PERD = {}
        # long-form = tasks whose answer limit is 1,200 tokens or more (Stack Overflow twice, Math.SE, stories); the split was made after seeing the task table
        LONGT = {t for t, ps in L.TASKS.items() if G.maxtok(ps) >= 1200}; GROUPS = (("long", lambda t: t in LONGT), ("short", lambda t: t not in LONGT))
        for (m, B), E in order:
            per, perp, perd = [], [], []
            for t, e in E.items():
                P = [p for p in e["v"] if len(e["v"][p]) >= 4]
                if len(P) < 20: continue
                u = np.array([e["unit"][p] for p in P]); per.append((np.array([num(e["v"][p]).mean(0) for p in P]), u)); pk = []
                for p in P:
                    r = num(e["v"][p]); A = np.array([x[3] for x in e["v"][p]]); top = A == A.max(); pk.append([r[top, 2].mean() - r[:, 2].mean(), r[top, 0].mean() - r[:, 0].mean()])
                perp.append((np.array(pk), u))
                if B and (m, 0) in think and t in think[(m, 0)]:
                    v0 = think[(m, 0)][t]["v"]; P2 = [p for p in P if len(v0.get(p, [])) >= 4]
                    if len(P2) >= 20: perd.append((np.array([num(e["v"][p]).mean(0) - num(v0[p]).mean(0) for p in P2]), np.array([e["unit"][p] for p in P2]), t))
            if not per: continue
            lv = boot(per); pk = boot(perp); rt = np.array([x for e in E.values() for x in e["rt"]]) if B else np.zeros((0, 2))
            ent = dict(model=m, cap=B, level=dict(zip(Q, lv)), tau_pick=pk[0], a_pick=pk[1], n_tasks=len(per), reasoning_tokens_mean=round(float(rt[:, 0].mean()), 1) if len(rt) else 0.0, closed_by_model=round(float(rt[:, 1].mean()), 3) if len(rt) else None)
            if perd:
                dd = boot([(v, u) for v, u, _ in perd]); ent["minus_thinking_off"] = dict(zip(Q, dd))
                ent["minus_thinking_off_by_task"] = {t: dict(zip(Q, boot([(v, u)])), reasoning_tokens_mean=round(float(np.mean([x[0] for x in E[t]["rt"]])), 0)) for v, u, t in perd}
                D2.append((m, B, dd, sum(1 for v, _, _ in perd if v[:, 0].mean() > 0), sum(1 for v, _, _ in perd if v[:, 1].mean() > 0), sum(1 for v, _, _ in perd if v[:, 2].mean() > 0), len(perd)))
                PERD[(m, B)] = perd
                for gname, sel in GROUPS:
                    g = [(v, u) for v, u, t in perd if sel(t)]
                    if g: ent["minus_thinking_off_" + gname] = dict(zip(Q, boot(g)), n_tasks=len(g))
            out["reasoning"][f"{m}__rb{B}"] = ent
            md.append(f"| {m} | {B} | " + ("%.0f | %.0f%%" % (rt[:, 0].mean(), 100 * rt[:, 1].mean()) if len(rt) else "0 | ") + " | " + " | ".join(f3(x) for x in lv) + f" | {f3(pk[0])} | {len(per)} |")
        md += ["", "| Model | Cap | Minus thinking off, paired by prompt: articulated score (tasks up) | Full-model score (tasks up) | Tacit value (tasks up) |", "|---|---|---|---|---|"]
        md += [f"| {m} | {B} | {f3(dd[0])} ({ua} of {nt}) | {f3(dd[1])} ({uz} of {nt}) | {f3(dd[2])} ({ut} of {nt}) |" for m, B, dd, ua, uz, ut, nt in D2]
        out["reasoning_groups"] = dict(long_form_tasks=sorted(LONGT), rule="answer limit of 1,200 tokens or more; split made after seeing the task table", pooled_over_models={})
        md += ["", "Long-form tasks (answer limit of 1,200 tokens or more: " + ", ".join(NAME[t] for t in sorted(LONGT)) + ") against the other tasks; the split was made after seeing the task table.", "",
               "| Tasks | Model | Cap | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|---|"]
        for gname, sel in GROUPS:
            for m in a.think_models + ["all models"]:
                for B in a.budgets:
                    if m == "all models":
                        g = [(v, u) for (mm, BB), pd in PERD.items() if BB == B for v, u, t in pd if sel(t)]
                        if not g: continue
                        e = dict(zip(Q, boot(g))); out["reasoning_groups"]["pooled_over_models"][f"{gname}__rb{B}"] = e
                    else:
                        e = out["reasoning"].get(f"{m}__rb{B}", {}).get("minus_thinking_off_" + gname)
                        if not e: continue
                    md.append(f"| {'long-form' if gname == 'long' else 'other'} | {m} | {B} | " + " | ".join(f3(e[q]) for q in Q) + " |")
        for m in a.think_models:
            k = f"{m}__rb{max(a.budgets)}"
            if k not in out["reasoning"] or "minus_thinking_off_by_task" not in out["reasoning"][k]: continue
            md += ["", f"{m}, largest cap minus thinking off, by task:", "", "| Task | Reasoning tokens used (mean) | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|"]
            for t, e in sorted(out["reasoning"][k]["minus_thinking_off_by_task"].items(), key=lambda kv: kv[1]["reasoning_tokens_mean"]):
                md.append(f"| {NAME[t]} | {e['reasoning_tokens_mean']:.0f} | " + " | ".join(f3(e[q]) for q in Q) + " |")
        md.append("")
    if dropped: md += ["Dropped as copies of the prompt's human original: " + ", ".join(f"{k} {v}" for k, v in sorted(dropped.items())), ""]
    json.dump(out, open(L.RES / "scaling_agents_reasoning_20261124.json", "w"), indent=1); (L.RES / "scaling_agents_reasoning_20261124.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
