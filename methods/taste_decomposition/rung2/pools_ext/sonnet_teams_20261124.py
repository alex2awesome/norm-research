#!/usr/bin/env python3
"""Agent teams of Sonnet subagents (2026-11-24: the multi-agent protocols with groups of Sonnet agents).

The three protocols and the instruction text of generate_agents_20261124.py (ind, ref, orc), with Sonnet subagents of a Claude Code
session as the writers (Workflow tool, model sonnet, low effort) in place of vLLM calls. One subagent is one team member in one role.
It reads ONE bundle file of jobs and writes ONE output file with a reply per job. A bundle holds the first prompts (--ranges) of one
group of prompt sets, cut into chunks of at most CHUNK characters so that an agent's context stays small at every team size.

  stage 1   eight writers draft every prompt (draft_w1..8); an orchestrator writes n briefs per prompt (brief2, brief4, brief8)
  stage 2   ind<n>: an aggregator reads the first n drafts and writes the final text (n = 1 is one draft and the same rewrite step)
            rev<n>_w<i>: writer i of a team of n revises its draft after reading the other n - 1; wrk<n>_w<i>: worker i writes to brief i
  stage 3   ref<n>: an aggregator writes the final text from the n revised drafts; orc<n>: the orchestrator writes it from the n worker drafts

  python3 sonnet_teams_20261124.py --stage 1|2|3     writes the bundles of that stage and prints the chunks that still need an agent
                                                     (a compact list for the Workflow args); chunks whose output is complete are skipped
  python3 sonnet_teams_20261124.py --collect         candidates_<prompt set>_ag*__sonnet55agent.csv and agents_trace_<prompt set>_sonnet55agent.jsonl
Files: sonnet_teams_20261124/bundles (agent input), sonnet_teams_20261124/out (agent output), sonnet_teams_20261124/out/_stale (replaced output).
"""
import argparse, csv, json, re, shutil, statistics, time
from pathlib import Path
import gen_spec as G
HERE = Path(__file__).resolve().parent
RUN = HERE / "sonnet_teams_20261124"; BUN = RUN / "bundles"; OUT = RUN / "out"; STALE = OUT / "_stale"
M = "sonnet55agent"; NW = 8; IND = [1, 2, 4, 8]; REF = [2, 4]; ORCN = [2, 4, 8]; CHUNK = 125_000
GROUPS = {"mathse": ["mathse_bounty"], "so": ["so"], "patpeer": ["patent_outcome", "peer_curation"], "short": ["bbc", "homepage", "hashtagwars_verdict"]}
# 2026-11-25 (Sonnet on every task for the multi-agent runs, and Opus on a smaller sample of tasks): the other prompt sets
GROUPS.update({"mathacc": ["mathse_accepted", "aops_curation"], "code2": ["so_bounty", "compet_editorial", "code_v3"], "law": ["law_se", "nc_responded"],
               "press": ["press_verdict"], "peer2": ["peer_revealed", "peer_verdict", "rr_blurb"], "short2": ["tweets", "si", "chandra_humor", "chandra_cw"],
               "stories": ["wigleaf", "kindle"], "reedsy": ["reedsy"],
               "short_nohash": ["bbc", "homepage"], "humor": ["chandra_humor"], "wigleaf": ["wigleaf"]})      # the last three: for the Opus sample
# 2026-11-26 (the rest queued for Codex): the 18 newer prompt sets without the two the Opus sample already has (chandra_humor, wigleaf)
GROUPS.update({"short3": ["tweets", "si", "chandra_cw"], "kindle": ["kindle"]})
# 2026-11-26 (all tasks): the three first-wave prompt sets of lane_first5_20261125.sh (five tasks) and #HashtagWars, left out of the
# Opus sample; with these every writer except Opus reaches all 28 prompt sets (35 tasks)
GROUPS.update({"first3": ["mathse", "jokes", "wp_stories"], "hashtag": ["hashtagwars_verdict"]})
MODELS = {"sonnet": ("sonnet55agent", "sonnet_teams_20261124"), "opus": ("opus55agent", "opus_teams_20261125"),
          # 2026-11-25 (the same tasks on a few smaller Codex models (Luna, Terra and others) and on Haiku): the Opus sample
          "haiku": ("haiku55agent", "haiku_teams_20261125"), "gpt6luna": ("gpt6lunaagent", "gpt6luna_teams_20261125"),
          "gpt61terra": ("gpt61terraagent", "gpt61terra_teams_20261125"),
          # 2026-11-26: GPT-6.2 Sol on all 26 prompt sets; GPT-6.2 Astra on a sample a little larger than Opus's
          "gpt62sol": ("gpt62solagent", "gpt62sol_teams_20261126"), "gpt62astra": ("gpt62astraagent", "gpt62astra_teams_20261126")}
DEDUP = {"si"}      # the Style Invitational set repeats each contest prompt: keep the first pool of every distinct request, so no agent writes one request twice
# the instruction text of generate_agents_20261124.py, word for word (checked against that file in main)
AGG = ("\n\n{who} produced the {n} drafts below for this request. Write the single best final version: you may choose one, combine them or rewrite. "
       "Reply with the final text only, in the same form as a draft, with no title, preface or comment about the drafts.\n\n{drafts}")
AGG1 = ("\n\nA writer produced the draft below for this request. Write the single best final version: you may keep it or rewrite it. "
        "Reply with the final text only, in the same form as a draft, with no title, preface or comment about the draft.\n\n{drafts}")
REV = ("\n\nYou wrote this draft:\n\n{own}\n\nOther writers produced these drafts for the same request:\n\n{others}\n\n"
       "Revise your draft in light of the others. Reply with your revised text only, in the same form, with no preface or comment.")
ORC = ("\n\nYou coordinate a team of {n} writers who will each answer this request. Write {n} short briefs, one per writer, each one or two sentences "
       "describing a different approach to take. Reply with exactly {n} numbered lines (1. to {n}.) and nothing else.")
WRK = "\n\nApproach to take: {brief}"
block = lambda texts: "\n\n".join("DRAFT %d:\n%s" % (i + 1, t) for i, t in enumerate(texts))
MARK = re.compile(r"(?m)^@@@JOB\s+(J\d+)\s*$")


def index(g, lo, hi):
    rows = []
    for ps in GROUPS[g]:
        P = G.load_pools(ps)
        if ps in DEDUP:
            seen = set(); P = [p for p in P if not (G.user_msg(ps, p) in seen or seen.add(G.user_msg(ps, p)))]
        for p in P[lo:hi]:
            rows.append(dict(jid="J%03d" % (len(rows) + 1), ps=ps, pool_id=p["pool_id"], sys=G.cond(ps, "plain")[0], head=G.user_msg(ps, p)))
    return rows


def read_out(name):
    """every reply found for one role of one bundle (all chunks, all continuation files) -> {job id: text}"""
    out = {}
    for f in sorted(OUT.glob("%s__c*.txt*" % name)):
        parts = MARK.split(f.read_text(errors="replace"))
        for jid, body in zip(parts[1::2], parts[2::2]):
            body = re.sub(r"(?m)^@@@END.*$", "", body).strip()
            if body and jid not in out: out[jid] = body
    return out


def emit(name, jobs, sysm, todo, stat):
    """jobs [(job id, user text)] -> chunk files of this role; the chunks whose output is incomplete are added to todo"""
    items = [(jid, "@@@JOB %s\n[INSTRUCTION]\n%s\n[REQUEST]\n%s\n@@@END %s\n\n" % (jid, sysm[jid], u, jid)) for jid, u in jobs]
    total = sum(len(s) for _, s in items); k = max(1, -(-total // CHUNK)); target = total / k      # k chunks of about equal size
    chunks, cur, size = [], [], 0
    for jid, s in items:
        cur.append((jid, s)); size += len(s)
        if size >= target and len(chunks) < k - 1: chunks.append(cur); cur, size = [], 0
    if cur: chunks.append(cur)
    have = read_out(name)
    for k, ch in enumerate(chunks, 1):
        b = BUN / ("%s__c%d.txt" % (name, k)); txt = "".join(s for _, s in ch); stat["chunks"] += 1
        if not b.exists() or b.read_text() != txt: b.write_text(txt)
        if all(have.get(j, "").strip() for j, _ in ch): stat["complete"] += 1; continue
        for f in OUT.glob("%s__c%d.txt*" % (name, k)):                        # a partial output is moved aside, never deleted
            STALE.mkdir(parents=True, exist_ok=True); shutil.move(str(f), str(STALE / ("%s.%s" % (f.name, time.strftime("%H%M%S")))))
        todo.append("%s|%d|%d|%d" % (name, k, len(ch), txt.count("\n")))


def briefs_of(text, n):
    ls = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in text.split("\n") if re.match(r"^\s*\d+[.)]\s*\S", l)][:n]
    return ls + [""] * (n - len(ls))


def stage(k, ranges, groups):
    todo, stat, skipped = [], dict(chunks=0, complete=0), []
    for g in groups:
        for lo, hi in ranges:
            b = "%s_p%d-%d" % (g, lo, hi); idx = index(g, lo, hi); sysm = {r["jid"]: r["sys"] for r in idx}; head = {r["jid"]: r["head"] for r in idx}; J = [r["jid"] for r in idx]
            if k == 1:
                for i in range(1, NW + 1): emit("%s__draft_w%d" % (b, i), [(j, head[j]) for j in J], sysm, todo, stat)
                for n in ORCN: emit("%s__brief%d" % (b, n), [(j, head[j] + ORC.format(n=n)) for j in J], sysm, todo, stat)
                continue
            D = {i: read_out("%s__draft_w%d" % (b, i)) for i in range(1, NW + 1)}
            ok = lambda src, n, j: all(src[i].get(j) for i in range(1, n + 1))
            def agg(role, src, n, who, tmpl=AGG):
                jobs = [(j, head[j] + tmpl.format(who=who, n=n, drafts=block([src[i][j] for i in range(1, n + 1)]))) for j in J if ok(src, n, j)]
                skipped.extend("%s %s" % (role, j) for j in J if not ok(src, n, j)); emit(role, jobs, sysm, todo, stat)
            if k == 2:
                for n in IND: agg("%s__ind%d" % (b, n), D, n, "Independent writers", AGG1 if n == 1 else AGG)
                for n in REF:
                    for i in range(1, n + 1):
                        jobs = [(j, head[j] + REV.format(own=D[i][j], others=block([D[s][j] for s in range(1, n + 1) if s != i]))) for j in J if ok(D, n, j)]
                        emit("%s__rev%d_w%d" % (b, n, i), jobs, sysm, todo, stat)
                for n in ORCN:
                    B = read_out("%s__brief%d" % (b, n))
                    for i in range(1, n + 1):
                        jobs = [(j, head[j] + (WRK.format(brief=briefs_of(B[j], n)[i - 1]) if briefs_of(B[j], n)[i - 1] else "")) for j in J if B.get(j)]
                        skipped.extend("%s__wrk%d_w%d %s" % (b, n, i, j) for j in J if not B.get(j)); emit("%s__wrk%d_w%d" % (b, n, i), jobs, sysm, todo, stat)
            if k == 3:
                for n in REF: agg("%s__ref%d" % (b, n), {i: read_out("%s__rev%d_w%d" % (b, n, i)) for i in range(1, n + 1)}, n, "Writers who read and revised each other's work")
                for n in ORCN: agg("%s__orc%d" % (b, n), {i: read_out("%s__wrk%d_w%d" % (b, n, i)) for i in range(1, n + 1)}, n, "Your team of writers")
    print("stage %d: %d chunks, %d complete, %d to run; jobs left out because an earlier text is missing: %d" % (k, stat["chunks"], stat["complete"], len(todo), len(skipped)))
    if skipped: print("  left out:", ", ".join(skipped[:12]), "..." if len(skipped) > 12 else "")
    (RUN / ("jobs_stage%d.json" % k)).write_text(json.dumps(dict(dir=str(RUN), jobs=todo)))
    print(json.dumps(todo))


def collect(ranges, groups):
    csv.field_size_limit(10 ** 9); W = lambda t: len(t.split())
    for g in groups:
        rows = {ps: {} for ps in GROUPS[g]}                                   # prompt set -> source -> [(pool, condition, text)]
        trace = {ps: [] for ps in GROUPS[g]}
        for lo, hi in ranges:
            b = "%s_p%d-%d" % (g, lo, hi); idx = index(g, lo, hi)
            D = {i: read_out("%s__draft_w%d" % (b, i)) for i in range(1, NW + 1)}
            fin = {"%s%d" % (pr, n): read_out("%s__%s%d" % (b, pr, n)) for pr, ns in (("ind", IND), ("ref", REF), ("orc", ORCN)) for n in ns}
            R = {n: {i: read_out("%s__rev%d_w%d" % (b, n, i)) for i in range(1, n + 1)} for n in REF}
            Wk = {n: {i: read_out("%s__wrk%d_w%d" % (b, n, i)) for i in range(1, n + 1)} for n in ORCN}; B = {n: read_out("%s__brief%d" % (b, n)) for n in ORCN}
            for r in idx:
                j, ps, p = r["jid"], r["ps"], r["pool_id"]
                for i in range(1, NW + 1):
                    if D[i].get(j): rows[ps].setdefault("agdraft__" + M, []).append((p, "s%d" % (i - 1), D[i][j]))
                for s, f in fin.items():
                    if f.get(j): rows[ps].setdefault("ag%s__%s" % (s, M), []).append((p, "final", f[j]))
                trace[ps].append(dict(pool_id=p, drafts=[D[i].get(j, "") for i in range(1, NW + 1)], revised={str(n): [R[n][i].get(j, "") for i in range(1, n + 1)] for n in REF},
                                      briefs={str(n): briefs_of(B[n].get(j, ""), n) for n in ORCN}, worker_drafts={str(n): [Wk[n][i].get(j, "") for i in range(1, n + 1)] for n in ORCN},
                                      final={s: f.get(j, "") for s, f in fin.items()}))
        for ps in GROUPS[g]:
            for src, rr in rows[ps].items():
                with open(HERE / ("candidates_%s_%s.csv" % (ps, src)), "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
                    for p, c, t in rr: w.writerow(["%s_%s_%s" % (p, src, c), p, src, c, t, len(t)])
            with open(HERE / ("agents_trace_%s_%s.jsonl" % (ps, M)), "w") as f:
                for t in trace[ps]: f.write(json.dumps(t) + "\n")
            api = HERE / ("candidates_%s_sonnet55.csv" % ps); pools = {t["pool_id"] for t in trace[ps]}
            ref = [W(x["text"]) for x in csv.DictReader(open(api)) if x["condition"] in ("plain", "plain_b") and x["pool_id"] in pools] if api.exists() else []
            med = lambda src: (int(statistics.median(W(t) for _, _, t in rows[ps][src])) if rows[ps].get(src) else None)
            print("%-20s prompts %2d | rows: %s" % (ps, len(pools), " ".join("%s %d" % (s.split("__")[0][2:], len(rr)) for s, rr in sorted(rows[ps].items()))))
            print("%-20s median words: Sonnet 5.5 through the API (plain) %s | agent draft %s | %s" % ("", int(statistics.median(ref)) if ref else None, med("agdraft__" + M),
                                                                                                    " ".join("%s %s" % (s.split("__")[0][2:], med(s)) for s in sorted(rows[ps]) if "draft" not in s)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", type=int, choices=[1, 2, 3]); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--ranges", nargs="+", default=["0:16"], help="prompt ranges lo:hi of every prompt set; one bundle per group and range")
    ap.add_argument("--groups", nargs="+", default=["mathse", "so", "patpeer", "short"])
    ap.add_argument("--model", choices=list(MODELS), default="sonnet", help="writer model: sets the source suffix and the run folder"); a = ap.parse_args()
    global M, RUN, BUN, OUT, STALE
    M, d = MODELS[a.model]; RUN = HERE / d; BUN = RUN / "bundles"; OUT = RUN / "out"; STALE = OUT / "_stale"
    import generate_agents_20261124 as GA                                    # the instruction text must be the text of the open-model run
    assert (AGG, AGG1, REV, ORC, WRK) == (GA.AGG, GA.AGG1, GA.REV, GA.ORC, GA.WRK), "instruction text differs from generate_agents_20261124.py"
    BUN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); ranges = [tuple(int(x) for x in r.split(":")) for r in a.ranges]
    if a.stage: stage(a.stage, ranges, a.groups)
    if a.collect: collect(ranges, a.groups)


if __name__ == "__main__":
    main()
