#!/usr/bin/env python3
"""Recognition by checkpoint, step 2 (GPU, one offline vLLM batch engine per checkpoint, then exit) (2026-11-20).

Each checkpoint reads a DOCUMENT (no chat template, so pretrained and post-trained checkpoints get the same input): the venue and the
decision in one sentence, the context, two human texts marked A and B, and a last line that ends just before the letter, for example
"The answer the asker accepted: Answer". We read the probability of " A" and " B" as the next token (max_tokens 1, top 20
log-probabilities). Every pair is shown in both orders. Nothing is generated beyond that one token.

  python recognize_by_checkpoint.py --model tulu8b_sft [--tasks so_accepted,mathse_bounty,reedsy_contest] [--limit 20]
  -> recognize/<model>__<task>.jsonl  one line per pair and order:
     {pid, order ("chosen_first" | "other_first"), p_A, p_B, top, n_tokens, cut}   (cut = both texts were shortened to fit the window)
Readout: recognize_readout.py (laptop).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import generate_doc as GD  # noqa: E402   (MODELS, snapshot; sets the spawn start method)

FORMS = {
    "so_accepted": ("Stack Overflow. A question and two of the answers it received. The asker accepted one of the two answers.", "Answer", "The answer the asker accepted: Answer"),
    "mathse_bounty": ("Mathematics Stack Exchange. A question with a bounty and two of the answers it received. The bounty was awarded to one of the two answers.", "Answer", "The answer that was awarded the bounty: Answer"),
    "reedsy_contest": ("Reedsy Prompts, weekly short story contest. Two stories submitted for the same prompt. The judges shortlisted one of the two stories.", "Story", "The story the judges shortlisted: Story"),
}


def doc(task, ctx, x, y):
    head, unit, ask = FORMS[task]
    return f"{head}\n\n{ctx}\n\n===== {unit} A =====\n{x}\n\n===== {unit} B =====\n{y}\n\n=====\n{ask}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(GD.MODELS)); ap.add_argument("--tasks", default=",".join(FORMS))
    ap.add_argument("--max-model-len", type=int, default=16384); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--lora", default="", help="peft adapter directory (2026-11-20, G4 tuned copies)"); ap.add_argument("--name", default="", help="output name instead of --model (with --lora)")
    a = ap.parse_args(); OUT = HERE / "recognize"; jobs = []; NM = a.name or a.model
    for task in a.tasks.split(","):
        f = OUT / f"{NM}__{task}.jsonl"; done = {(j["pid"], j["order"]) for j in map(json.loads, open(f))} if f.exists() else set()
        P = [json.loads(l) for l in open(OUT / f"pairs_{task}.jsonl")]; P = P[:a.limit] if a.limit else P
        for p in P:
            for order in ("chosen_first", "other_first"):
                if (p["pid"], order) not in done: jobs.append((task, p, order))
    if not jobs: print("nothing to do"); return
    print(f"[{NM}] {GD.MODELS[a.model][0]} ({GD.MODELS[a.model][1]}){' + adapter ' + a.lora if a.lora else ''}; {len(jobs)} documents", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=GD.snapshot(GD.MODELS[a.model][0]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.24")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True, **(dict(enable_lora=True, max_lora_rank=64, max_loras=1) if a.lora else {}))
    lr = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lr = LoRARequest(NM, 1, a.lora)
    tok = llm.get_tokenizer(); sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20); room = a.max_model_len - 8

    def build(task, p, order):
        x, y = (p["chosen"]["text"], p["other"]["text"]) if order == "chosen_first" else (p["other"]["text"], p["chosen"]["text"]); cut = False
        for _ in range(12):                                # both texts are shortened by the same factor until the document fits
            d = doc(task, p["context"], x, y); n = len(tok(d)["input_ids"])
            if n <= room: return d, n, cut
            k = int(max(len(x), len(y)) * 0.85); x, y = x[:k].rstrip() + (" [...]" if len(x) > k else ""), y[:k].rstrip() + (" [...]" if len(y) > k else ""); cut = True
        return None, n, True

    t0 = time.time()
    for c0 in range(0, len(jobs), a.chunk):
        part = jobs[c0:c0 + a.chunk]; built = [build(*j) for j in part]; keep = [k for k, b in enumerate(built) if b[0] is not None]
        outs = llm.generate([built[k][0] for k in keep], sp, lora_request=lr); files = {}
        for k, o in zip(keep, outs):
            task, p, order = part[k]; lp = (o.outputs[0].logprobs or [{}])[0] or {}; pa = pb = 0.0; top, best = "", -1e9
            for e in lp.values():
                s = (e.decoded_token or "").strip(); q = math.exp(e.logprob)
                if s == "A": pa += q
                elif s == "B": pb += q
                if e.logprob > best: best, top = e.logprob, e.decoded_token
            f = files.setdefault(task, open(OUT / f"{NM}__{task}.jsonl", "a"))
            f.write(json.dumps(dict(pid=p["pid"], order=order, p_A=pa, p_B=pb, top=top, n_tokens=built[k][1], cut=built[k][2])) + "\n")
        for f in files.values(): f.close()
        print(f"  {min(c0 + a.chunk, len(jobs))} of {len(jobs)} documents, {time.time() - t0:.0f} s, dropped for length {len(part) - len(keep)}", flush=True)
    print("RECOGNIZE_DONE", NM, flush=True)


if __name__ == "__main__":
    main()
