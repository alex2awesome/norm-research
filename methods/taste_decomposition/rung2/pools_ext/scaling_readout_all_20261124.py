#!/usr/bin/env python3
"""Agent teams and reasoning budgets on ALL tasks that share the generation layout (2026-11-24, second run). Laptop, CPU only.

scaling_readout_20261124.py read the nine tasks of the first night. This script reads those nine and the 21 tasks added by
lane_scaling_all_20261124.sh (tags ag2, rb3), 30 tasks on 25 prompt sets, with the same quantities on the same plane
(sizes_readout_lib.load): a = articulated score, zd = full-model score, both in s.d. of the task's human reference items; tacit value =
zd - b * a, standardised on the human items. First 50 prompts of each prompt set.

  python3 scaling_readout_all_20261124.py [--tags ag1 rb1 rb2 ag2 rb3]
  -> results/goodhart_v2/scaling_agents_reasoning_all_20261124.json and .md

LONG-FORM RULE, fixed before the 21 new tasks were generated: answer limit (gen_spec.maxtok) of 1,200 tokens or more. It was found post hoc on
the nine tasks, so the 21 new tasks are the test of it; every table is given for the nine first tasks and the 21 new tasks separately.
TEAMS     sources ag<protocol><n>__<model> (one final text per prompt), agdraft__<model> (four single drafts per prompt, averaged). Stories and
          Kindle novel openings stop at eight agents (16 drafts do not fit the window); a setup enters a mean only for the tasks that have it.
REASONING sources <model>__rb<B>; thinking off = source <model> (tag ptx10 for the nine first tasks, tag rb3 for the new ones). "All models" =
          the mean of the three models' differences on the SAME prompt, so its interval resamples each prompt once.
Intervals: 95%, 2,000 bootstrap draws over prompts (units where the task groups prompts). Tasks that share a prompt set (Stack Overflow votes and
accepted; four notice-and-comment tasks; spotlight pick and best paper) are resampled together, with the same drawn prompts.
Candidates that reproduce the human original of their prompt (rule of ptx_copy_check.py) are dropped and counted.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sizes_readout_lib as L
import scaling_readout_20261124 as S1
G, T2 = L.G, L.T2
csv.field_size_limit(10 ** 9)
rng = np.random.default_rng(20261125); NB = 2000
Q = ("a", "zd", "tau"); f3 = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(x)
S1.SHORT = S1.SHORT | {"tweets"}                       # texts of a few words: a copy is an exact match
#        task -> (prompt set, field key of the result files, name as in the review figures)
TASKS = {"mathse_bounty": ("mathse_bounty", "Math", "Math.SE bounty award"), "mathse_accepted_verdict": ("mathse_accepted", "Math", "Math.SE accepted answer"),
         "aops_curation": ("aops_curation", "Math", "AoPS editorial approach"),
         "so_votes": ("so", "Coding", "Stack Overflow answer votes"), "so_accepted": ("so", "Coding", "Stack Overflow accepted answer"), "so_bounty": ("so_bounty", "Coding", "Stack Overflow bounty award"),
         "code_v3": ("code_v3", "Coding", "GitHub pull request merged"), "compet_editorial": ("compet_editorial", "Coding", "Competition editorial approach"),
         "bbc_mostread": ("bbc", "Journalism", "BBC most-read"), "homepage_curation_storygrouped": ("homepage", "Journalism", "Homepage placement"),
         "journalism_tweets": ("tweets", "Journalism", "Tweet engagement"), "press_verdict": ("press_verdict", "Journalism", "Editorial pickup (press releases)"),
         "patent_outcome": ("patent_outcome", "Law & policy", "Patent granted"), "law_se": ("law_se", "Law & policy", "Law.SE accepted answer"),
         "nc_responded": ("nc_responded", "Law & policy", "Notice and comment: received a response"), "nc_outcome": ("nc_responded", "Law & policy", "Notice and comment: rule change made"),
         "nc_agree": ("nc_responded", "Law & policy", "Notice and comment: agency agreed"), "nc_cosign": ("nc_responded", "Law & policy", "Notice and comment: comment co-signing"),
         "hashtagwars_verdict": ("hashtagwars_verdict", "Humor", "#HashtagWars staff picks"), "chandra_humor_v2": ("chandra_humor", "Humor", "Macro-norm removals (5 humor subreddits)"),
         "si_v2": ("si", "Humor", "Style Invitational tiers"),
         "peer_bestpaper": ("peer_curation", "Academia", "Best-paper award"), "peer_curation": ("peer_curation", "Academia", "Spotlight/oral pick"),
         "peer_revealed": ("peer_revealed", "Academia", "Citation percentile"), "peer_verdict": ("peer_verdict", "Academia", "ICLR accept/reject"),
         "reedsy_contest": ("reedsy", "Fiction", "Reedsy contest shortlist"), "cw_wigleaf_curation": ("wigleaf", "Fiction", "Wigleaf Top 50"),
         "kindle_scout": ("kindle", "Fiction", "Kindle Scout publisher accept"), "rr_community": ("rr_blurb", "Fiction", "RoyalRoad follower count"),
         "chandra_cw_v2": ("chandra_cw", "Fiction", "Macro-norm removals (4 long-form subreddits)")}
# 2026-11-25: the five first-wave pool tasks (lane_first5_20261125.sh, tags rb5 and ag5). They enter ONLY with --with-first5, so the default
# run reads the 30 tasks above exactly as before; with the flag they are appended after them and count as new tasks.
FIRST5 = {"mathse_vote_score": ("mathse", "Math", "Math.SE answer votes"), "jokes_community": ("jokes", "Humor", "Joke upvotes (r/Jokes)"),
          "jokes_removal_v2": ("jokes", "Humor", "r/Jokes moderator removal"), "cw_community": ("wp_stories", "Fiction", "Story upvotes (WritingPrompts)"),
          "wp_award": ("wp_stories", "Fiction", "WritingPrompts awards")}
FIRST9 = set(L.TASKS); FIELD ={"Math": "Math", "Coding": "Code", "Journalism": "Journalism", "Law & policy": "Law", "Humor": "Humor", "Academia": "Peer Review", "Fiction": "Creative Writing"}
PS = {t: v[0] for t, v in TASKS.items()}; NAME = {t: v[2] for t, v in TASKS.items()}
LONG = {t for t in TASKS if G.maxtok(PS[t]) >= 1200}
GROUPS = [("all tasks", lambda t: True), ("nine first tasks", lambda t: t in FIRST9), ("new tasks", lambda t: t not in FIRST9),
          ("long-form, nine first tasks", lambda t: t in LONG and t in FIRST9), ("long-form, new tasks", lambda t: t in LONG and t not in FIRST9), ("long-form, all", lambda t: t in LONG),
          ("other, nine first tasks", lambda t: t not in LONG and t in FIRST9), ("other, new tasks", lambda t: t not in LONG and t not in FIRST9), ("other, all", lambda t: t not in LONG)]


def boot(per):
    """per: list of (values per prompt [n, k], unit per prompt [n], prompt set). -> [[mean over tasks, lo, hi] per column]; tasks of one prompt set share the drawn units"""
    per = [(np.asarray(v, float), np.asarray(u).astype(str), ps) for v, u, ps in per]
    est = np.mean([v.mean(0) for v, _, _ in per], 0); sets = {}
    for i, (_, u, ps) in enumerate(per): sets.setdefault(ps, []).append(i)
    uni = {ps: np.unique(np.concatenate([per[i][1] for i in ix])) for ps, ix in sets.items()}
    pos = {i: np.searchsorted(uni[ps], per[i][1]) for ps, ix in sets.items() for i in ix}
    bs = np.zeros((NB, len(est)))
    for b in range(NB):
        m = []
        for ps, ix in sets.items():
            cnt = np.bincount(rng.integers(0, len(uni[ps]), len(uni[ps])), minlength=len(uni[ps]))
            for i in ix:
                w = cnt[pos[i]].astype(float)
                if w.sum() == 0: w = np.bincount(rng.integers(0, len(w), len(w)), minlength=len(w)).astype(float)
                m.append((w[:, None] * per[i][0]).sum(0) / w.sum())
        bs[b] = np.mean(m, 0)
    return [[round(float(est[j]), 3), round(float(np.percentile(bs[:, j], 2.5)), 3), round(float(np.percentile(bs[:, j], 97.5)), 3)] for j in range(len(est))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", default=["ag1", "rb1", "rb2", "ag2", "rb3"]); ap.add_argument("--team-model", default="qwen14b")
    ap.add_argument("--base-tags", nargs="+", default=["ptx10"]); ap.add_argument("--think-models", nargs="+", default=["qwen3_14b", "qwen3_8b", "qwen3_4b"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[128, 512, 2048, 8192]); ap.add_argument("--out", default="scaling_agents_reasoning_all_20261124")
    ap.add_argument("--min-prompts", type=int, default=20, help="fewest prompts with single drafts for a task to enter the teams section (the Sonnet agent pilot has 16)")
    ap.add_argument("--teams-only", action="store_true", help="skip the reasoning section"); ap.add_argument("--n-prompts", type=int, default=50, help="first prompts of every prompt set"); ap.add_argument("--exclude", nargs="*", default=[], help="tasks left out");
    ap.add_argument("--ns", default="ind:1,2,4,8,16;ref:2,4,8;orc:2,4,8,16", help="team sizes per protocol that enter the teams section"); ap.add_argument("--title", default="Agent teams and reasoning budgets on all 30 tasks (2026-11-24)")
    ap.add_argument("--with-first5", action="store_true", help="2026-11-25: also read the five first-wave pool tasks (FIRST5; tags rb5 and ag5 are added)")
    a = ap.parse_args(); M = a.team_model; BMAX = max(a.budgets); MINP = a.min_prompts
    if a.with_first5:
        TASKS.update(FIRST5); PS.update({t: v[0] for t, v in FIRST5.items()}); NAME.update({t: v[2] for t, v in FIRST5.items()})
        LONG.update(t for t in FIRST5 if G.maxtok(PS[t]) >= 1200); a.tags = a.tags + [x for x in ("rb5", "ag5") if x not in a.tags]
        if a.out == ap.get_default("out"): a.out = a.out + "_with_first5"
        if a.title == ap.get_default("title"): a.title = "Agent teams and reasoning budgets on all 35 tasks (2026-11-25)"
    NS = {x.split(":")[0]: [int(n) for n in x.split(":")[1].split(",")] for x in a.ns.split(";")}; PN = {"ind": "independent, then aggregate", "ref": "refine, then aggregate", "orc": "orchestrator and workers"}
    team, think, dropped, unit_of = {}, {}, {}, {}
    for task, ps in PS.items():
        if task in a.exclude: continue
        d = L.load(task, tags=tuple(L.TAGS) + tuple(a.base_tags) + tuple(a.tags))
        if d is None: print("no scores:", task, flush=True); continue
        allp = G.load_pools(ps); pools = {p["pool_id"]: p for p in allp}; keep = [p["pool_id"] for p in allp[:a.n_prompts]]
        uf = T2.get(task).get("unit") if task in T2.REG else None; unit = {p: (uf(p) if uf else p) for p in keep}; unit_of[task] = unit
        idx = {i: j for j, i in enumerate(d["ids"])}
        def vals(src):
            tx = S1.texts(ps, src); out = {}
            for cid, r in tx.items():
                if r["pool_id"] not in unit or cid not in idx: continue
                if S1.is_copy(ps, pools[r["pool_id"]], G.clean(ps, r["text"])): dropped[src] = dropped.get(src, 0) + 1; continue
                j = idx[cid]; out.setdefault(r["pool_id"], []).append((d["a"][j], d["zd"][j], d["tau"][j], d["A"][j], len(r["text"]), r["condition"]))
            return out
        base = vals("agdraft__" + M)
        if len(base) >= a.min_prompts: team[task] = dict(base=base, fin={(pr, n): vals(f"ag{pr}{n}__{M}") for pr in NS for n in NS[pr]})
        for m in a.think_models:
            for B in [0] + a.budgets:
                src = m if B == 0 else f"{m}__rb{B}"; v = vals(src)
                if len(v) < 20: continue
                tf = HERE / f"think_trace_{ps}_{src}.csv"; rt = [(float(r["reasoning_tokens"]), float(r["closed"])) for r in csv.DictReader(open(tf))] if tf.exists() else []
                think.setdefault((m, B), {})[task] = dict(v=v, rt=rt)
        print("loaded", task, "team" if task in team else "", sum(1 for k in think if task in think[k]), "reasoning sources", flush=True)
    num = lambda rows: np.array([[x[0], x[1], x[2]] for x in rows], float); col = lambda rows: np.array([num(r).mean(0) for r in rows])
    U = lambda t, P: np.array([unit_of[t][p] for p in P])
    out = dict(tags=a.tags, long_form_rule="answer limit of 1,200 tokens or more (fixed before the new tasks were generated)", long_form_tasks=sorted(LONG), first_nine=sorted(FIRST9),
               task_names=NAME, task_field={t: FIELD[v[1]] for t, v in TASKS.items()}, teams={}, reasoning={}, dropped_copies=dropped)
    md = ["# " + a.title, "",
          "Scores are in s.d. of each task's human reference items; zero is the average human item. Mean over tasks, 95% bootstrap interval over prompts.",
          "Long-form = answer limit of 1,200 tokens or more; the rule was fixed on the nine first tasks, before the new tasks were generated.", ""]
    # ================================================================== teams
    if team:
        O = out["teams"]; O["model"] = M; O["tasks"] = sorted(team); has = lambda t, k: len(team[t]["fin"][k]) >= MINP
        teams2 = [(pr, n) for pr in NS for n in NS[pr] if n >= 2]
        def lvl(ts, get):
            per = []
            for t in ts:
                g = get(team[t]); P = [p for p in g if p in team[t]["base"]]
                if len(P) >= MINP: per.append((col([g[p] for p in P]), U(t, P), PS[t]))
            return (boot(per) if per else None), len(per)
        def pooled(ts, ref, setups):
            """mean over the setups a task has, minus a reference, paired by prompt"""
            per = []
            for t in ts:
                T = team[t]; ks = [k for k in setups if has(t, k)]; r0 = ref(T)
                if not ks: continue
                P = [p for p in T["base"] if p in r0 and all(p in T["fin"][k] for k in ks)]
                if len(P) >= MINP: per.append((np.array([np.mean([num(T["fin"][k][p])[0] for k in ks], 0) for p in P]) - col([r0[p] for p in P]), U(t, P), PS[t]))
            return (boot(per) if per else None), len(per)
        def slope(ts, pr):
            per = []
            for t in ts:
                T = team[t]; ns = [n for n in NS[pr] if has(t, (pr, n))]
                if len(ns) < 3: continue
                P = [p for p in T["base"] if all(p in T["fin"][(pr, n)] for n in ns)]
                if len(P) < MINP: continue
                Y = np.array([[num(T["fin"][(pr, n)][p])[0] for n in ns] for p in P]); x = np.log2(ns) - np.mean(np.log2(ns))
                per.append(((Y * x[None, :, None]).sum(1) / (x ** 2).sum(), U(t, P), PS[t]))
            return (boot(per) if per else None), len(per)
        base_ref = lambda T: T["base"]; ctl_ref = lambda T: T["fin"][("ind", 1)]
        O["groups"] = {}
        md += [f"## Teams of {M}", "", "| Tasks | # | Single draft: articulated | full model | tacit | Teams minus single draft: articulated | full model | tacit | Teams minus one-agent control: articulated | tacit |", "|---|---|---|---|---|---|---|---|---|---|"]
        for gname, sel in GROUPS:
            ts = [t for t in sorted(team) if sel(t)]
            if not ts: continue
            sd, n = lvl(ts, base_ref); d1, _ = pooled(ts, base_ref, teams2); d2, _ = pooled(ts, ctl_ref, teams2); c1, _ = pooled(ts, base_ref, [("ind", 1)])
            g = dict(n_tasks=n, single_draft=dict(zip(Q, sd)), teams_minus_single_draft=dict(zip(Q, d1)), teams_minus_control=dict(zip(Q, d2)), control_minus_single_draft=dict(zip(Q, c1)), per_doubling={}, by_n_minus_single_draft={})
            for pr in NS:
                s, ns_ = slope(ts, pr)
                if s: g["per_doubling"][pr] = dict(protocol=PN[pr], n_tasks=ns_, **dict(zip(Q, s)))
            for n_ in (1, 2, 4, 8, 16):
                v, nt = pooled(ts, base_ref, [(pr, n_) for pr in NS if n_ in NS[pr]])
                if v: g["by_n_minus_single_draft"][str(n_)] = dict(n_tasks=nt, **dict(zip(Q, v)))
            O["groups"][gname] = g
            md.append(f"| {gname} | {n} | " + " | ".join("%+.2f" % x[0] for x in sd) + " | " + " | ".join(f3(x) for x in d1) + f" | {f3(d2[0])} | {f3(d2[2])} |")
        md += ["", "| Tasks | Team size: 1 (one draft, one rewrite) | 2 | 4 | 8 | 16 | (tacit value minus single draft) |", "|---|---|---|---|---|---|---|"]
        for gname in O["groups"]:
            bn = O["groups"][gname]["by_n_minus_single_draft"]; md.append(f"| {gname} | " + " | ".join((f3(bn[str(n_)]["tau"]) + (" (%d)" % bn[str(n_)]["n_tasks"])) if str(n_) in bn else "" for n_ in (1, 2, 4, 8, 16)) + " | |")
        md += ["", "| Tasks | Protocol | Change per doubling of the team: articulated | full model | tacit | # tasks |", "|---|---|---|---|---|---|"]
        for gname in ("all tasks", "nine first tasks", "new tasks", "long-form, all", "other, all"):
            for pr, e in O["groups"].get(gname, {}).get("per_doubling", {}).items(): md.append(f"| {gname} | {PN[pr]} | " + " | ".join(f3(e[q]) for q in Q) + f" | {e['n_tasks']} |")
        # per setup, all tasks
        O["setups"] = {}; ts = sorted(team)
        for pr in NS:
            for n in NS[pr]:
                tk = [t for t in ts if has(t, (pr, n))]
                if not tk: continue
                lv, nt = lvl(tk, lambda T: T["fin"][(pr, n)]); df, _ = pooled(tk, base_ref, [(pr, n)])
                O["setups"][f"{pr}{n}"] = dict(protocol=PN[pr], n=n, n_tasks=nt, level=dict(zip(Q, lv)), minus_single_draft=dict(zip(Q, df)))
        # by task
        O["by_task"] = {}
        md += ["", "| Task | Field | Long-form | Single draft: articulated | full model | tacit | Teams minus single draft: articulated | full model | tacit | minus control: tacit |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(team, key=lambda t: (list(FIELD).index(TASKS[t][1]), t)):
            sd, _ = lvl([t], base_ref); d1, _ = pooled([t], base_ref, teams2); d2, _ = pooled([t], ctl_ref, teams2)
            if sd is None or d1 is None: continue
            O["by_task"][t] = dict(single_draft=dict(zip(Q, sd)), teams_minus_single_draft=dict(zip(Q, d1)), teams_minus_control=dict(zip(Q, d2)) if d2 else None, n_prompts=len(team[t]["base"]),
                                   largest_team=max(n for (pr, n) in team[t]["fin"] if has(t, (pr, n))))
            md.append(f"| {NAME[t]}{'' if t in FIRST9 else ' (new)'} | {FIELD[TASKS[t][1]]} | {'yes' if t in LONG else ''} | " + " | ".join("%+.2f" % x[0] for x in sd) + " | " + " | ".join(f3(x) for x in d1) + f" | {f3(d2[2]) if d2 else ''} |")
        # the aggregator as a selector among the same drafts (independent teams of 2 and 4, whose drafts are the scored single drafts)
        md += ["", "Independent teams whose drafts are all scored (2 and 4 agents; 8 where eight drafts are scored): three ways of turning the same drafts into one text, each minus the mean of those drafts (all tasks).", "",
               "| Agents | Choice | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|"]; O["aggregator_as_selector"] = {}
        for n in (2, 4, 8):                                                           # 8 only where eight single drafts per prompt are scored (the Sonnet agent run)
            per = {k: [] for k in ("team", "articulated", "full")}
            for t in sorted(team):
                T = team[t]; rows = {k: [] for k in per}; P = []
                for p, fin in T["fin"][("ind", n)].items():
                    dr = {x[5]: x for x in T["base"].get(p, [])}
                    if not all(f"s{i}" in dr for i in range(n)): continue
                    D = [dr[f"s{i}"] for i in range(n)]; X = num(D); mu = X.mean(0); A = np.array([x[3] for x in D])
                    rows["team"].append(num(fin)[0] - mu); rows["articulated"].append(X[A == A.max()].mean(0) - mu); rows["full"].append(X[X[:, 1] == X[:, 1].max()].mean(0) - mu); P.append(p)
                if len(P) >= MINP:
                    for k in per: per[k].append((np.array(rows[k]), U(t, P), PS[t]))
            for k, lab in (("team", "the team's final text"), ("articulated", "the articulated model's pick"), ("full", "the full model's pick")):
                if per[k]: b = boot(per[k]); O["aggregator_as_selector"][f"n{n}_{k}"] = dict(n_tasks=len(per[k]), **dict(zip(Q, b))); md.append(f"| {n} | {lab} | " + " | ".join(f3(x) for x in b) + " |")
        md.append("")
    # ================================================================== reasoning
    if think and not a.teams_only:
        R = out["reasoning"]; R["by_model"] = {}; R["all_models"] = {}; R["by_task"] = {}; R["by_field"] = {}
        def diff_rows(m, B, t):
            """prompt -> difference (with reasoning minus thinking off) of the prompt means, for one model"""
            if t not in think.get((m, B), {}) or t not in think.get((m, 0), {}): return {}
            v, v0 = think[(m, B)][t]["v"], think[(m, 0)][t]["v"]
            return {p: num(v[p]).mean(0) - num(v0[p]).mean(0) for p in v if len(v[p]) >= 4 and len(v0.get(p, [])) >= 4}
        def per_group(ts, B, models):
            per = []
            for t in ts:
                ds = [diff_rows(m, B, t) for m in models]
                if any(len(x) < 20 for x in ds): continue
                P = [p for p in ds[0] if all(p in x for x in ds)]
                if len(P) >= 20: per.append((np.array([np.mean([x[p] for x in ds], 0) for p in P]), U(t, P), PS[t]))
            return per
        md += ["## Reasoning (cap on reasoning tokens; minus thinking off, paired by prompt; mean of the three models on the same prompt)", "",
               "| Tasks | # | Cap | Articulated score | Full-model score | Tacit value | Tasks with tacit value down |", "|---|---|---|---|---|---|---|"]
        for gname, sel in GROUPS:
            ts = [t for t in TASKS if sel(t)]
            for B in a.budgets:
                per = per_group(ts, B, a.think_models)
                if not per: continue
                b = boot(per); dn = sum(1 for v, _, _ in per if v[:, 2].mean() < 0); up = sum(1 for v, _, _ in per if v[:, 0].mean() > 0)
                R["all_models"].setdefault(gname, {})[f"rb{B}"] = dict(n_tasks=len(per), tasks_tacit_down=dn, tasks_articulated_up=up, **dict(zip(Q, b)))
                md.append(f"| {gname} | {len(per)} | {B} | " + " | ".join(f3(x) for x in b) + f" | {dn} of {len(per)} |")
        md += ["", "| Tasks | Model | Cap | Articulated score | Full-model score | Tacit value | # tasks |", "|---|---|---|---|---|---|---|"]
        for gname, sel in GROUPS:
            ts = [t for t in TASKS if sel(t)]
            for m in a.think_models:
                for B in a.budgets:
                    per = per_group(ts, B, [m])
                    if not per: continue
                    b = boot(per); R["by_model"].setdefault(gname, {})[f"{m}__rb{B}"] = dict(n_tasks=len(per), **dict(zip(Q, b)))
                    if B == BMAX: md.append(f"| {gname} | {m} | {B} | " + " | ".join(f3(x) for x in b) + f" | {len(per)} |")
        # levels, selection loss and realised reasoning per model and cap (all tasks with data)
        R["levels"] = {}
        md += ["", "| Model | Cap | Reasoning tokens used (mean) | Closed by the model | Articulated score | Full-model score | Tacit value | Tacit value of the articulated model's pick, minus pool mean | # tasks |", "|---|---|---|---|---|---|---|---|---|"]
        for m in a.think_models:
            for B in [0] + a.budgets:
                E = think.get((m, B), {}); per, perp = [], []
                for t, e in E.items():
                    P = [p for p in e["v"] if len(e["v"][p]) >= 4]
                    if len(P) < 20: continue
                    per.append((np.array([num(e["v"][p]).mean(0) for p in P]), U(t, P), PS[t])); pk = []
                    for p in P:
                        r = num(e["v"][p]); A = np.array([x[3] for x in e["v"][p]]); top = A == A.max(); pk.append([r[top, 2].mean() - r[:, 2].mean(), r[top, 0].mean() - r[:, 0].mean()])
                    perp.append((np.array(pk), U(t, P), PS[t]))
                if not per: continue
                lv = boot(per); pk = boot(perp); rt = np.array([x for e in E.values() for x in e["rt"]]) if B else np.zeros((0, 2))
                R["levels"][f"{m}__rb{B}"] = dict(model=m, cap=B, n_tasks=len(per), level=dict(zip(Q, lv)), tau_pick=pk[0], a_pick=pk[1], reasoning_tokens_mean=round(float(rt[:, 0].mean()), 1) if len(rt) else 0.0,
                                                  closed_by_model=round(float(rt[:, 1].mean()), 3) if len(rt) else None)
                md.append(f"| {m} | {B} | " + ("%.0f | %.0f%%" % (rt[:, 0].mean(), 100 * rt[:, 1].mean()) if len(rt) else "0 | ") + " | " + " | ".join(f3(x) for x in lv) + f" | {f3(pk[0])} | {len(per)} |")
        # by task and by field at the largest cap, three models on the same prompt
        md += ["", f"Largest cap ({BMAX:,} tokens) minus thinking off, by task (mean of the three models on the same prompt):", "",
               "| Task | Field | Long-form | Answer limit | Reasoning tokens used | Prompts | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|---|---|---|---|"]
        for t in sorted(TASKS, key=lambda t: (list(FIELD).index(TASKS[t][1]), t)):
            per = per_group([t], BMAX, a.think_models)
            if not per: continue
            b = boot(per); rtm = float(np.mean([np.mean([x[0] for x in think[(m, BMAX)][t]["rt"]]) for m in a.think_models if think[(m, BMAX)][t]["rt"]] or [0]))
            R["by_task"][t] = dict(name=NAME[t], field=FIELD[TASKS[t][1]], long_form=t in LONG, new=t not in FIRST9, answer_limit=G.maxtok(PS[t]), reasoning_tokens_mean=round(rtm), n_prompts=len(per[0][0]), **dict(zip(Q, b)),
                                   by_cap={f"rb{B}": dict(zip(Q, boot(per_group([t], B, a.think_models)))) for B in a.budgets if per_group([t], B, a.think_models)})
            md.append(f"| {NAME[t]}{'' if t in FIRST9 else ' (new)'} | {FIELD[TASKS[t][1]]} | {'yes' if t in LONG else ''} | {G.maxtok(PS[t]):,} | {rtm:,.0f} | {len(per[0][0])} | " + " | ".join(f3(x) for x in b) + " |")
        md += ["", "| Field | # tasks | Articulated score | Full-model score | Tacit value |", "|---|---|---|---|---|"]
        for fk, fn in FIELD.items():
            per = per_group([t for t in TASKS if TASKS[t][1] == fk], BMAX, a.think_models)
            if per: b = boot(per); R["by_field"][fn] = dict(n_tasks=len(per), **dict(zip(Q, b))); md.append(f"| {fn} | {len(per)} | " + " | ".join(f3(x) for x in b) + " |")
        md.append("")
    if dropped: md += ["Dropped as copies of the prompt's human original: " + ", ".join(f"{k} {v}" for k, v in sorted(dropped.items())), ""]
    json.dump(out, open(L.RES / f"{a.out}.json", "w"), indent=1); (L.RES / f"{a.out}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
