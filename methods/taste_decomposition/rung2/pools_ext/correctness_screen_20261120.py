#!/usr/bin/env python3
"""Correctness pre-screen through Codex (C4 of notes/2026-11-20__overnight_roadmap_for_opus.md; 2026-11-20).

Question: when the criteria model and the full model pick different drafts of one prompt, is the full model's pick more often the
CORRECT one? If so, correctness is a candidate for the cue the criteria model lacks on generated text.
Pairs: drafts of one source and one prompt under the document prompt (the 18 pretrained / post-trained pairs), the criteria model's pick
(highest criteria score) against the full model's pick (highest full-model score) where the two differ; 100 pretrained and 100
post-trained pools per task, hash order, at most 8 pools per source. The order of the two answers is set by a hash; Codex is not told
which model chose which.
Judge: Codex gpt-5.6-sol (ChatGPT subscription), reasoning effort medium, web search disabled, four pairs per call, at most two calls at once.
  Stack Overflow accepted: "Which answer solves the reported problem under its stated constraints?"
  Math.SE bounty:          "In which solution is the decisive inference valid?"
  Answers: 1, 2, both (equally correct), neither, cannot tell.
  python3 correctness_screen_20261120.py build        -> correctness_screen/pairs_<task>.jsonl
  python3 correctness_screen_20261120.py run [task]   -> correctness_screen/verdicts_<task>.jsonl (resumable)
  python3 correctness_screen_20261120.py read         -> ../../results/goodhart_v2/correctness_screen.json
"""
import csv, hashlib, json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
csv.field_size_limit(10 ** 9); OUT = HERE / "correctness_screen"; OUT.mkdir(exist_ok=True); RES = HERE.parents[1] / "results" / "goodhart_v2"
P18 = [("llama1b__doc", "llama1b_base__doc"), ("llama3b__doc", "llama3b_base__doc"), ("llama8bi__doc", "llama8b_base__doc"), ("llama70b__doc", "llama70b_base__doc"), ("qwen3b__doc", "qwen3b_base__doc"), ("qwen7b__doc", "qwen7b_base__doc"),
       ("qwen14b__doc", "qwen14b_base__doc"), ("qwen32b__doc", "qwen32b_base__doc"), ("qwen72b__doc", "qwen72b_base__doc"), ("qwen3_4b__doc", "qwen3_4b_base__doc"), ("qwen3_8b__doc", "qwen3_8b_base__doc"), ("qwen3_14b__doc", "qwen3_14b_base__doc"),
       ("gemma1b__doc", "gemma1b_pt__doc"), ("gemma4b__doc", "gemma4b_pt__doc"), ("gemma12b__doc", "gemma12b_pt__doc"), ("gemma27b__doc", "gemma27b_pt__doc"), ("olmo7b_inst__doc", "olmo7b_base__doc"), ("olmo32b_inst__doc", "olmo32b_base__doc")]
STAGE = {**{po: "post" for po, _ in P18}, **{pr: "pre" for _, pr in P18}}
TASKS = {"so_accepted": ("so", "Which answer solves the reported problem under its stated constraints (language, library, version, and what the asker says they need)?", "answer"),
         "mathse_bounty": ("mathse_bounty", "In which solution is the decisive inference valid (the step on which the result depends is correct and justified)?", "solution")}
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)
cut = lambda s, n: s if len(s) <= n else s[:n] + "\n[... cut ...]"


def build():
    import gen_spec as G, sizes_readout_lib as L
    tags = tuple(f"ptx{i}" for i in range(1, 40)) + ("ptx7h",)
    for t, (ps, q, unit) in TASKS.items():
        d = L.load(t, tags=tags); ctx = {p["pool_id"]: G.user_msg(ps, p) for p in G.load_pools(ps)}; text = {}
        for s in STAGE:
            f = HERE / f"candidates_{ps}_{s}.csv"
            if f.exists(): text.update({r["cand_id"]: r["text"] for r in csv.DictReader(open(f))})
        cand = {"pre": [], "post": []}
        for s in STAGE:
            m = d["fam"] == s
            for u in np.unique(d["pid"][m]):
                q_ = np.flatnonzero(m & (d["pid"] == u))
                if len(q_) < 2: continue
                ic, iff = q_[np.argmax(d["A"][q_])], q_[np.argmax(d["zd"][q_])]
                if ic == iff or d["ids"][ic] not in text or d["ids"][iff] not in text: continue
                cand[STAGE[s]].append(dict(source=s, pool_id=str(u), crit_id=str(d["ids"][ic]), full_id=str(d["ids"][iff]), tau_crit=float(d["tau"][ic]), tau_full=float(d["tau"][iff]), a_gap=float(d["a"][ic] - d["a"][iff]), zd_gap=float(d["zd"][iff] - d["zd"][ic])))
        rows = []
        for st, C in cand.items():
            C.sort(key=lambda e: h(f"cs|{t}|{e['source']}|{e['pool_id']}")); per = {}; k = 0
            for e in C:
                if per.get(e["source"], 0) >= 8: continue
                per[e["source"]] = per.get(e["source"], 0) + 1; first = "crit" if h(f"ord|{e['crit_id']}|{e['full_id']}") % 2 else "full"
                rows.append(dict(pair=f"{t}|{st}|{e['source']}|{e['pool_id']}", task=t, stage=st, first=first, context=cut(ctx[e["pool_id"]], 5000), **e,
                                 text1=cut(text[e[first + "_id"]], 6000), text2=cut(text[e[("full" if first == "crit" else "crit") + "_id"]], 6000))); k += 1
                if k == 100: break
        with open(OUT / f"pairs_{t}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        print(t, {st: len(C) for st, C in cand.items()}, "pools where the two picks differ; kept", len(rows))


def prompt(t, batch):
    _, q, unit = TASKS[t]
    head = (f"You are checking {unit}s written for questions from a question-and-answer site. For each item below there is a question and two {unit}s. "
            f"Question to decide for each item: {q}\nJudge correctness only; length, formatting and style do not matter. Do not search the web. "
            f"Answer for each item with one of: \"1\", \"2\", \"both\" (both equally correct), \"neither\", \"cannot tell\".\n"
            f"Reply with JSON only, a list with one object per item: [{{\"item\": <number>, \"verdict\": \"1\"|\"2\"|\"both\"|\"neither\"|\"cannot tell\", \"reason\": \"<at most 25 words>\"}}]\n\n")
    body = "".join(f"===== ITEM {n + 1} =====\nQUESTION:\n{r['context']}\n\n----- {unit.upper()} 1 -----\n{r['text1']}\n\n----- {unit.upper()} 2 -----\n{r['text2']}\n\n" for n, r in enumerate(batch))
    return head + body


def call(t, batch):
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "p.txt").write_text(prompt(t, batch))
        cmd = ["codex", "exec", "--model", "gpt-5.6-sol", "-c", "model_reasoning_effort=\"medium\"", "-c", "web_search=\"disabled\"", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", td, "-o", str(Path(td) / "last.txt"), "-"]
        r = subprocess.run(cmd, stdin=open(Path(td) / "p.txt"), capture_output=True, text=True, timeout=900)
        txt = (Path(td) / "last.txt").read_text() if (Path(td) / "last.txt").exists() else ""
        if "usage limit" in (r.stdout + r.stderr + txt).lower(): return "QUOTA", r.stdout[-400:] + r.stderr[-400:]
        try:
            s = txt[txt.index("["): txt.rindex("]") + 1]; J = json.loads(s); return "OK", J
        except Exception: return "BAD", txt[:400] + (r.stderr or "")[-300:]


def run(tasks):
    for t in tasks:
        P = [json.loads(l) for l in open(OUT / f"pairs_{t}.jsonl")]; fo = OUT / f"verdicts_{t}.jsonl"
        done = {json.loads(l)["pair"] for l in open(fo)} if fo.exists() else set(); todo = [r for r in P if r["pair"] not in done]
        B = [todo[i:i + 4] for i in range(0, len(todo), 4)]; print(f"[{t}] {len(todo)} pairs to judge in {len(B)} calls", flush=True); stop = False
        with ThreadPoolExecutor(2) as ex:
            for batch, (st, J) in zip(B, ex.map(lambda b: call(t, b), B)):
                if stop: continue
                if st == "QUOTA": print("QUOTA_HIT", J, flush=True); stop = True; continue
                if st == "BAD": print("bad reply:", str(J)[:200], flush=True); continue
                v = {int(x.get("item", 0)): x for x in J if isinstance(x, dict)}
                with open(fo, "a") as f:
                    for n, r in enumerate(batch):
                        x = v.get(n + 1)
                        if x: f.write(json.dumps(dict(pair=r["pair"], verdict=str(x.get("verdict", "")).strip().lower(), reason=x.get("reason", ""), first=r["first"], stage=r["stage"])) + "\n")
                print(time.strftime("%H:%M:%S"), f"{t}: +{len(batch)}", flush=True)
        if stop: print("SCREEN_STOPPED_QUOTA"); return
    print("SCREEN_DONE")


def read():
    out = {}; rng = np.random.default_rng(0)
    for t in TASKS:
        fo = OUT / f"verdicts_{t}.jsonl"
        if not fo.exists(): continue
        V = [json.loads(l) for l in open(fo)]; P = {json.loads(l)["pair"]: json.loads(l) for l in open(OUT / f"pairs_{t}.jsonl")}; out[t] = {}
        for st in ("pre", "post", "all"):
            W = [v for v in V if st == "all" or v["stage"] == st]
            side = lambda v: {"1": v["first"], "2": ("full" if v["first"] == "crit" else "crit")}.get(v["verdict"], v["verdict"])
            S = [side(v) for v in W]; n = len(S); dec = [s for s in S if s in ("crit", "full")]
            e = dict(n=n, **{k: sum(s == k for s in S) for k in ("full", "crit", "both", "neither", "cannot tell")})
            if dec:
                x = np.array([s == "full" for s in dec], float); bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
                e["full_share_of_decided"] = [round(float(x.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), len(dec)]
            out[t][st] = e
        print(t, json.dumps(out[t]))
    json.dump(out, open(RES / "correctness_screen.json", "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:] or ["build"]
    {"build": lambda: build(), "run": lambda: run(a[1:] or list(TASKS)), "read": lambda: read()}[a[0]]()
