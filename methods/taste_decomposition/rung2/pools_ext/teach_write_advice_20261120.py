#!/usr/bin/env python3
"""Teach experiment, step 2 (GPU, one offline vLLM batch engine per checkpoint, 2026-11-20): each checkpoint writes advice from example pairs.

The checkpoint reads a DOCUMENT (no chat template; the same input for pretrained and post-trained checkpoints): the venue, the decision,
the example pairs of teach/examples_<task>.json (set k) with each text marked CHOSEN or NOT CHOSEN (order inside a pair by hash), and a
last line that opens a numbered list of notes. Four samples per (task, set) at temperature .8, top-p .95; the first valid one is kept.
Valid = at least three numbered notes of 4 to 80 words that do not copy example text. Kept: the first five notes, each cut to 45 words.

  python teach_write_advice_20261120.py --model tulu8b_sft  ->  teach/advice_<model>.json
     {task: {"k0": {lines, raw, sample, n_valid}, "k1": ...}}
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import generate_doc as GD  # noqa: E402
TASKS = {"so_accepted": ("Stack Overflow", "answers", "question", "accepted by the asker"),
         "mathse_bounty": ("Mathematics Stack Exchange", "answers", "bounty question", "awarded the bounty"),
         "reedsy_contest": ("Reedsy Prompts weekly short story contest", "stories", "contest prompt", "shortlisted by the judges")}
h = lambda s: hashlib.sha256(s.encode()).hexdigest()


def doc(task, pairs):
    venue, units, ctxu, dec = TASKS[task]; unit = units[:-1]
    out = [f"{venue}. Below are pairs of {units} written for the same {ctxu}. In each pair one {unit} was {dec} (marked CHOSEN) and the other was not (marked NOT CHOSEN).\n"]
    for i, p in enumerate(pairs):
        a = [("CHOSEN", p["chosen"]), ("NOT CHOSEN", p["other"])]
        if int(h(f"{task}|{p['ids'][0]}")[:8], 16) % 2: a = a[::-1]
        out.append(f"===== Pair {i + 1} =====\n{p['context']}\n\n----- {unit.upper()} ({a[0][0]}) -----\n{a[0][1]}\n\n----- {unit.upper()} ({a[1][0]}) -----\n{a[1][1]}\n")
    out.append(f"=====\nNotes from the editors on what separates the {units} that were {dec} from those that were not:\n1.")
    return "\n".join(out)


def parse(cont, src):
    text = "1." + cont; items = []
    for m in re.finditer(r"(?m)^\s*(\d+)[.)]\s+(.+?)\s*$", text):
        if int(m.group(1)) != len(items) + 1: break
        items.append(m.group(2).strip())
    ok = [x for x in items if 4 <= len(x.split()) <= 80 and not (len(x) >= 60 and x[:60] in src)]
    if len(ok) < 3 or len(ok) < len(items[:5]) - 1: return None

    def cut(t):
        w = t.split()
        if len(w) <= 45: return t
        s = " ".join(w[:45]); k = max(s.rfind(". "), s.rfind("; "))
        return (s[:k + 1] if k > 60 else s.rstrip(",;:") + ".")
    return [cut(x) for x in ok[:5]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(GD.MODELS)); ap.add_argument("--max-model-len", type=int, default=16384)
    a = ap.parse_args(); out_f = HERE / "teach" / f"advice_{a.model}.json"; jobs = []
    for task in TASKS:
        E = json.load(open(HERE / "teach" / f"examples_{task}.json"))
        for k, pairs in enumerate(E["sets"]):
            if pairs: jobs.append((task, k, doc(task, pairs), " ".join(x["chosen"] + " " + x["other"] for x in pairs)))
    from vllm import LLM, SamplingParams
    llm = LLM(model=GD.snapshot(GD.MODELS[a.model][0]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.24")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); prompts, sps, meta = [], [], []
    for task, k, d, src in jobs:
        n = len(tok(d)["input_ids"]); assert n < a.max_model_len - 500, (task, k, n)
        for s in range(4):
            prompts.append(d); meta.append((task, k, s, src, n))
            sps.append(SamplingParams(temperature=0.8, top_p=0.95, max_tokens=450, stop=["=====", "\n\n\n"], seed=int(h(f"teach|{a.model}|{task}|{k}|{s}")[:8], 16)))
    outs = llm.generate(prompts, sps); res = {}
    for (task, k, s, src, n), o in zip(meta, outs):
        e = res.setdefault(task, {}).setdefault(f"k{k}", dict(lines=None, raw=None, sample=None, n_valid=0, prompt_tokens=n, all_raw=[]))
        raw = o.outputs[0].text; e["all_raw"].append(raw); L = parse(raw, src)
        if L: e["n_valid"] += 1
        if L and e["lines"] is None: e.update(lines=L, raw=raw, sample=s)
    json.dump(res, open(out_f, "w"), indent=1, ensure_ascii=False)
    for task, v in res.items():
        for k, e in v.items(): print(f"{a.model} {task} {k}: prompt {e['prompt_tokens']} tokens, valid {e['n_valid']} of 4; " + (" | ".join(e["lines"])[:300] if e["lines"] else "NO VALID ADVICE"), flush=True)
    print("TEACH_ADVICE_DONE", a.model, flush=True)


if __name__ == "__main__":
    main()
