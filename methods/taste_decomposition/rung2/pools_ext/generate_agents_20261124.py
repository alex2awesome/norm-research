#!/usr/bin/env python3
"""Agent-team pilot (2026-11-24: a few easy protocols from MoCo and Kim et al., to show some degree of scaling,
i.e. what happens when agents are added).

A team of n copies of ONE open-weight model writes one text per prompt under three simple protocols, n = 2, 4, 8, 16:
  ind  independent, then aggregate    n agents draft alone; an aggregator reads the n drafts and writes the final text
                                      (n = 1 is the control for the extra pass: one draft, then the same rewrite step)
                                      (Kim et al. 2512.08296 "independent"; the aggregation step of MoCo's text-level methods)
  ref  refine, then aggregate         n agents draft; each reads the others' drafts and revises once; an aggregator writes the final
                                      text from the n revised drafts (MoCo "multi-agent refine", Kim et al. "decentralized"); n up to 8
  orc  orchestrator and workers       an orchestrator writes n different briefs; n workers draft one each; the orchestrator reads the
                                      drafts and writes the final text (Kim et al. "centralized")
The single-agent level is the plain draft. Every call uses the task's own system instruction (gen_spec.cond(task, "plain")) at temperature 1.0.

  python generate_agents_20261124.py --model qwen14b --tasks so_accepted bbc_mostread ... [--n-pools 50] [--test]
One offline vLLM batch engine for all tasks (loaded once). Writes per task, in the candidate format of generate_ext.py:
  candidates_<task>_agdraft__<model>.csv          four plain drafts per prompt (conditions s0..s3): the single-agent level
  candidates_<task>_ag<proto><n>__<model>.csv     one final text per prompt (condition "final")
  agents_trace_<task>_<model>.jsonl               every draft, revision and brief, and how many drafts fitted the context
A draft set that does not fit the context window loses drafts from the end; n_used is in the trace. Finished tasks are skipped.

2026-11-26: more writers, the same protocols and instruction text. Gemma 4 (gemma4_*_it: thinking off, generate_ext.CHAT_KW) and OLMo 3
Instruct (olmo7b_inst, olmo32b_inst = Olmo-3.1-32B-Instruct) go through the chat call below as Qwen 2.5 does. gpt-oss (gptoss_20b,
gptoss_120b) has no thinking-off mode: every call runs at --effort (default low) through open_rsn_20261126.team_calls (analysis channel up
to TEAM_RB tokens, then the final channel, whose text is kept); its files and seeds carry the writer name <model>_<effort>
(candidates_<task>_agdraft__gptoss_20b_low.csv). The window keeps TEAM_RB tokens free for that reasoning.
"""
import argparse, csv, hashlib, json, os, re, time
from pathlib import Path
import gen_spec as G
import generate_ext as GE
HERE = Path(__file__).resolve().parent
ALLNS = {"ind": [1, 2, 4, 8, 16], "ref": [2, 4, 8], "orc": [2, 4, 8, 16]}; NMAX = 16      # NS (inside main) = the team sizes of the task at hand
AGG = ("\n\n{who} produced the {n} drafts below for this request. Write the single best final version: you may choose one, combine them or rewrite. "
       "Reply with the final text only, in the same form as a draft, with no title, preface or comment about the drafts.\n\n{drafts}")
AGG1 = ("\n\nA writer produced the draft below for this request. Write the single best final version: you may keep it or rewrite it. "
        "Reply with the final text only, in the same form as a draft, with no title, preface or comment about the draft.\n\n{drafts}")
REV = ("\n\nYou wrote this draft:\n\n{own}\n\nOther writers produced these drafts for the same request:\n\n{others}\n\n"
       "Revise your draft in light of the others. Reply with your revised text only, in the same form, with no preface or comment.")
ORC = ("\n\nYou coordinate a team of {n} writers who will each answer this request. Write {n} short briefs, one per writer, each one or two sentences "
       "describing a different approach to take. Reply with exactly {n} numbered lines (1. to {n}.) and nothing else.")
WRK = "\n\nApproach to take: {brief}"
seed = lambda *k: int(hashlib.md5(":".join(map(str, (GE.SEED, "agents") + k)).encode()).hexdigest(), 16) % (2 ** 31)
block = lambda texts: "\n\n".join("DRAFT %d:\n%s" % (i + 1, t) for i, t in enumerate(texts))


def main():
    import open_rsn_20261126 as OR                                                    # 2026-11-26: gpt-oss writers, Olmo-3.1-32B-Instruct
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen14b", choices=list(GE.FAMILIES) + [k for k in OR.NEW_REPOS if k not in GE.FAMILIES]); ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("--max-model-len", type=int, default=32768); ap.add_argument("--test", action="store_true")
    ap.add_argument("--cap-n", nargs="*", default=[], help="largest team per task, as task=n (2026-11-24: reedsy=8 kindle=8, where 16 drafts do not fit the window); default 16")
    ap.add_argument("--effort", default="low", choices=list(OR.EFFORTS), help="gpt-oss writers only: the reasoning effort of every call")
    a = ap.parse_args(); CAP = {x.split("=")[0]: int(x.split("=")[1]) for x in a.cap_n}
    HARM = OR.KIND.get(a.model) == "harmony"; M = OR.writer_name(a.model, a.effort); R0 = OR.TEAM_RB if HARM else 0     # M = the writer's file and seed name
    assert OR.KIND.get(a.model) != "olmo_think", "OLMo 3 Think has no thinking-off mode: its team writer is the Instruct sibling (olmo7b_inst / olmo32b_inst)"
    from vllm import LLM, SamplingParams
    llm = LLM(model=OR.model_dir(a.model) if a.model in OR.NEW_REPOS else GE.snapshot(GE.FAMILIES[a.model]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.30")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); kw = {"chat_template_kwargs": GE.CHAT_KW[M]} if M in GE.CHAT_KW else {}

    def run(task, jobs, maxtok, stage):
        """jobs: list of (key, user text) -> {key: text}; system = the task's plain instruction"""
        sysmsg, temp = G.cond(task, "plain"); out = {}; t0 = time.time()
        if HARM:                                                                     # gpt-oss: reasoning at --effort, then the final channel
            convs = [[{"role": "system", "content": sysmsg}, {"role": "user", "content": u}] for _, u in jobs]
            texts, summ = OR.team_calls(llm, tok, SamplingParams, convs, [dict(temperature=temp, top_p=0.95, max_tokens=maxtok, seed=seed(task, M, stage, *k)) for k, _ in jobs], a.effort)
            for (k, _), t in zip(jobs, texts): out[k] = t
            print("  %s %s: %d calls in %.0fs; %s" % (task, stage, len(jobs), time.time() - t0, summ), flush=True); return out
        for c0 in range(0, len(jobs), 400):
            ch = jobs[c0:c0 + 400]
            convs = [[{"role": "system", "content": sysmsg}, {"role": "user", "content": u}] for _, u in ch]
            sps = [SamplingParams(temperature=temp, top_p=0.95, max_tokens=maxtok, seed=seed(task, M, stage, *k)) for k, _ in ch]
            for (k, _), o in zip(ch, llm.chat(convs, sps, use_tqdm=False, **kw)): out[k] = o.outputs[0].text.strip()
        print("  %s %s: %d calls in %.0fs" % (task, stage, len(jobs), time.time() - t0), flush=True); return out

    def fit(task, head, texts, tmpl, **f):
        """the longest prefix of texts whose prompt fits the window -> (user text, number used)"""
        room = a.max_model_len - G.maxtok(task) - 400 - R0; n = len(texts)
        while True:
            u = head + tmpl.format(n=n, drafts=block(texts[:n]), **f)
            if n <= 1 or len(tok(u, add_special_tokens=False)["input_ids"]) <= room: return u, n
            n -= 1

    for task in a.tasks:
        done = HERE / ("agents_done_%s_%s%s" % (task, M, "_test" if a.test else ""))
        if done.exists(): print("skip", task, flush=True); continue
        NS = {pr: [n for n in ALLNS[pr] if n <= CAP.get(task, NMAX)] for pr in ALLNS}; nmax = max(n for v in NS.values() for n in v)   # this task's team sizes
        pools = G.load_pools(task)[: (2 if a.test else a.n_pools)]; mt = G.maxtok(task); head = {p["pool_id"]: G.user_msg(task, p) for p in pools}; P = [p["pool_id"] for p in pools]
        print("[%s/%s] %d prompts" % (task, M, len(P)), flush=True); trace = []
        D = run(task, [((p, s), head[p]) for p in P for s in range(nmax)], mt, "draft")                                     # (prompt, s) -> draft
        fin = {}                                                                                                             # (proto, n, prompt) -> final
        jobs, used = [], {}
        for n in NS["ind"]:
            for p in P: u, k = fit(task, head[p], [D[(p, s)] for s in range(n)], AGG1 if n == 1 else AGG, who="Independent writers"); jobs.append(((n, p), u)); used[("ind", n, p)] = k
        for (n, p), t in run(task, jobs, mt, "ind").items(): fin[("ind", n, p)] = t
        jobs = []
        for n in NS["ref"]:
            for p in P:
                for i in range(n):
                    oth = [D[(p, s)] for s in range(n) if s != i]; room = a.max_model_len - mt - 400 - R0
                    while len(oth) > 1 and len(tok(head[p] + REV.format(own=D[(p, i)], others=block(oth)), add_special_tokens=False)["input_ids"]) > room: oth = oth[:-1]
                    jobs.append(((n, p, i), head[p] + REV.format(own=D[(p, i)], others=block(oth))))
        R = run(task, jobs, mt, "revise"); jobs = []
        for n in NS["ref"]:
            for p in P: u, k = fit(task, head[p], [R[(n, p, i)] for i in range(n)], AGG, who="Writers who read and revised each other's work"); jobs.append(((n, p), u)); used[("ref", n, p)] = k
        for (n, p), t in run(task, jobs, mt, "ref").items(): fin[("ref", n, p)] = t
        B = run(task, [((n, p), head[p] + ORC.format(n=n)) for n in NS["orc"] for p in P], 60 * NMAX, "briefs"); briefs = {}; jobs = []
        for (n, p), t in B.items():
            ls = [re.sub(r"^\s*\d+[.)]\s*", "", l).strip() for l in t.split("\n") if re.match(r"^\s*\d+[.)]\s*\S", l)][:n]
            briefs[(n, p)] = ls + [""] * (n - len(ls)); jobs += [((n, p, i), head[p] + (WRK.format(brief=b) if b else "")) for i, b in enumerate(briefs[(n, p)])]
        W = run(task, jobs, mt, "workers"); jobs = []
        for n in NS["orc"]:
            for p in P: u, k = fit(task, head[p], [W[(n, p, i)] for i in range(n)], AGG, who="Your team of writers"); jobs.append(((n, p), u)); used[("orc", n, p)] = k
        for (n, p), t in run(task, jobs, mt, "orc").items(): fin[("orc", n, p)] = t

        sfx = "_test" if a.test else ""
        def write(src, rows):
            with open(HERE / ("candidates_%s_%s%s.csv" % (task, src, sfx)), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
                for p, c, t in rows: w.writerow(["%s_%s_%s" % (p, src, c), p, src, c, t, len(t)])
        write("agdraft__" + M, [(p, "s%d" % s, D[(p, s)]) for p in P for s in range(4)])
        for proto in NS:
            for n in NS[proto]: write("ag%s%d__%s" % (proto, n, M), [(p, "final", fin[(proto, n, p)]) for p in P])
        with open(HERE / ("agents_trace_%s_%s%s.jsonl" % (task, M, sfx)), "w") as f:
            for p in P:
                f.write(json.dumps(dict(pool_id=p, drafts=[D[(p, s)] for s in range(nmax)], revised={str(n): [R[(n, p, i)] for i in range(n)] for n in NS["ref"]},
                                        briefs={str(n): briefs[(n, p)] for n in NS["orc"]}, worker_drafts={str(n): [W[(n, p, i)] for i in range(n)] for n in NS["orc"]},
                                        n_used={"%s%d" % (pr, n): used[(pr, n, p)] for pr in NS for n in NS[pr]}, final={"%s%d" % (pr, n): fin[(pr, n, p)] for pr in NS for n in NS[pr]})) + "\n")
        short = sum(used[(pr, n, p)] < n for pr in NS for n in NS[pr] for p in P); empty = sum(not t for t in fin.values())
        print("AGENTS_TASK_DONE %s %s: %d finals, %d empty, %d built from fewer drafts than n" % (task, M, len(fin), empty, short), flush=True); done.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    print("AGENTS_GEN_DONE %s" % M, flush=True)


if __name__ == "__main__":
    main()
