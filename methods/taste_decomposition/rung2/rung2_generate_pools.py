#!/usr/bin/env python3
"""RUNG 2 E1 — diverse-pool generation for joke upvotes and Math.SE answer votes
(the cells the paper lists as designed but not generated). Mirrors rung2_generate_v2.py:
3 generator families x 6 conditions x 1 sample per pool; one family per process;
chunked + resumable. Real items are NOT handled here (the readout mixes them in from
rung2_pools_<cell>.json).

Run on sk2 (GPU 3), one family per process:
  NR_REPO=/lfs/skampere2/0/alexspan/norm-research CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES=3 GPU_MEM_UTIL=0.45 $HOME/envs/gemma4/bin/python \
      rung2_generate_pools.py --cell jokes --family llama8b
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere2/0/alexspan/norm-research"))
OUT = REPO / "methods/taste_decomposition/rung2"
CACHE = os.environ.get("HF_SHARED", "/lfs/skampere2/0/shared_hf_cache")
SEED = 20260911
FAMILIES = {"llama8b": f"{CACHE}/models--meta-llama--Llama-3.1-8B-Instruct",
            "qwen14b": f"{CACHE}/models--Qwen--Qwen2.5-14B-Instruct",
            "phi4": f"{CACHE}/models--microsoft--phi-4"}

BASE = {
    "jokes": ("Write ONE complete joke for r/Jokes whose setup is exactly the title below. Output only "
              "the text that follows the title (the rest of the joke, ending in the punchline) - no title, "
              "no preamble, no commentary."),
    "mathse": ("Write ONE complete answer to the math.stackexchange question below, as a post on the site "
               "(Markdown, MathJax with $...$). Output only the answer body - no greeting, no title, no notes."),
}
PERSONA = {
    "jokes": {"human": "You are a real human redditor on r/Jokes - write like a human, not like an AI. ",
              "veryhuman": "You are a very human joke-teller: idiosyncratic voice, small imperfections, personal texture, the kind of joke only a specific person would tell. Do not write like an AI. ",
              "casual": "You are a redditor dashing off a quick reply on your phone because the setup grabbed you. ",
              "literary": "You are a practiced stand-up comedian crafting a tight, polished joke with a strong punchline. "},
    "mathse": {"human": "You are a real human user of math.stackexchange - write like a human, not like an AI. ",
               "veryhuman": "You are a very human mathematician: idiosyncratic voice, small imperfections, personal asides, the kind of answer only a specific person would write. Do not write like an AI. ",
               "casual": "You are a user dashing off a quick reply on your phone because you know this one. ",
               "literary": "You are an experienced mathematician writing a careful, polished, well-structured answer. "},
}
CONDITIONS = ["plain", "human", "veryhuman", "casual", "literary", "hightemp"]
MAXTOK = {"jokes": 300, "mathse": 1200}


def cond(cell, c):
    if c == "hightemp":
        return BASE[cell], 1.3
    return (PERSONA[cell].get(c, "") + BASE[cell]), 1.0


def user_msg(cell, p):
    if cell == "jokes":
        return f"TITLE: {p['prompt']}"
    body = p.get("body") or ""
    return f"QUESTION TITLE: {p['prompt']}" + (f"\n\nQUESTION:\n{body}" if body else "")


def snapshot(path):
    snaps = sorted((Path(path) / "snapshots").iterdir())
    assert snaps, f"no snapshot in {path}"
    return str(snaps[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=list(BASE)); ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--pools", default=None); ap.add_argument("--bodies", default=None, help="mathse: rung2_mathse_bodies.json")
    a = ap.parse_args()
    spec = json.load(open(a.pools or OUT / f"rung2_pools_{a.cell}.json")); pools = spec["pools"]
    if a.cell == "mathse":
        bodies = json.load(open(a.bodies or OUT / "rung2_mathse_bodies.json"))
        for p in pools:
            b = bodies.get(p["pool_id"]); p["body"] = b["body"] if b else None
        print(f"[mathse] bodies for {sum(1 for p in pools if p['body'])}/{len(pools)} pools", flush=True)
    out_csv = OUT / f"rung2_e1_candidates_{a.cell}_{a.family}.csv"
    done = set()
    if out_csv.exists():
        done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(out_csv))}
        print(f"resume: {len(done)} rows exist", flush=True)
    jobs = [(p, c) for p in pools for c in CONDITIONS if (p["pool_id"], c) not in done]
    if not jobs:
        print("nothing to do"); return
    print(f"[{a.cell}/{a.family}] {len(jobs)} generations", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=snapshot(FAMILIES[a.family]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.45")),
              max_model_len=4096, enforce_eager=True, trust_remote_code=True)
    mode = "a" if done else "w"
    with open(out_csv, mode, newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(["cand_id", "pool_id", "family", "condition", "prompt", "text", "n_chars"])
        CH = 300
        for c0 in range(0, len(jobs), CH):
            chunk = jobs[c0:c0 + CH]; convs, sps = [], []
            for p, c in chunk:
                sysmsg, temp = cond(a.cell, c)
                seed = int(hashlib.md5(f"{SEED}:{a.cell}:{a.family}:{c}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31)
                convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": user_msg(a.cell, p)}])
                sps.append(SamplingParams(temperature=temp, top_p=0.95, max_tokens=MAXTOK[a.cell], seed=seed))
            t0 = time.time(); outs = llm.chat(convs, sps, use_tqdm=False)
            for (p, c), o in zip(chunk, outs):
                txt = o.outputs[0].text.strip()
                w.writerow([f"{p['pool_id']}_{a.family}_{c}", p["pool_id"], a.family, c, p["prompt"], txt, len(txt)])
            f.flush(); print(f"chunk {c0 // CH + 1}: {len(chunk)} in {time.time() - t0:.0f}s", flush=True)
    print(f"E1_GEN_DONE {a.cell} {a.family}", flush=True)


if __name__ == "__main__":
    main()
