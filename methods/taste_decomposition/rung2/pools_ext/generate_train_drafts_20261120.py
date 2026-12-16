#!/usr/bin/env python3
"""Training-cause experiment (G4), drafts (GPU, one offline vLLM batch engine, 2026-11-20).

One chat model writes six drafts per prompt under the PLAIN instruction of gen_spec (no examples, no criteria), temperature 1.0, top-p .95.
Used twice:
  1. drafts of the starting checkpoint (Tulu 3 8B after supervised tuning) on prompts 1 to 150 of three pool sets: prompts 51 to 150 give
     the preference pairs, prompts 1 to 50 the untuned baseline;
  2. drafts of each tuned copy (a LoRA adapter on the same checkpoint) on prompts 1 to 50.
  CUDA_VISIBLE_DEVICES=<card> GPU_MEM_UTIL=.24 python generate_train_drafts_20261120.py --family tulu8b_sft --name tr --pools 0:150
  CUDA_VISIBLE_DEVICES=<card> GPU_MEM_UTIL=.24 python generate_train_drafts_20261120.py --family tulu8b_sft --lora <adapter dir> --name dpoA_s1 --pools 0:50
  -> candidates_<poolset>_<family>__<name>.csv  (conditions s0..s5; resumable)
"""
from __future__ import annotations
import argparse, csv, hashlib, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
SEED = 20261120
POOLSETS = ["so", "mathse_bounty", "bbc"]


def main():
    import generate_ext as GE, gen_spec as G
    ap = argparse.ArgumentParser(); ap.add_argument("--family", default="tulu8b_sft", choices=list(GE.FAMILIES)); ap.add_argument("--name", required=True)
    ap.add_argument("--lora", default=""); ap.add_argument("--pools", default="0:150"); ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--poolsets", default=",".join(POOLSETS)); ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args(); fam = f"{a.family}__{a.name}"; lo, hi = (int(x) for x in a.pools.split(":")); sets = a.poolsets.split(","); jobs = {}
    for ps in sets:
        f = HERE / f"candidates_{ps}_{fam}.csv"; done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(f))} if f.exists() else set()
        jobs[ps] = [(p, s) for p in G.load_pools(ps)[lo:hi] for s in range(a.samples) if (p["pool_id"], f"s{s}") not in done]
    n = sum(len(v) for v in jobs.values())
    if not n: print("nothing to do"); return
    print(f"[{fam}] {n} generations over {len(sets)} pool sets, pools {lo}:{hi}" + (f", adapter {a.lora}" if a.lora else ""), flush=True)
    from vllm import LLM, SamplingParams
    kw_llm = dict(enable_lora=True, max_lora_rank=64, max_loras=1) if a.lora else {}
    llm = LLM(model=GE.snapshot(GE.FAMILIES[a.family]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.24")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True, **kw_llm)
    tok = llm.get_tokenizer(); lr = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lr = LoRARequest(a.name, 1, a.lora)
    for ps in sets:
        if not jobs[ps]: continue
        prompts, sps, t0 = [], [], time.time()
        for p, s in jobs[ps]:
            conv = [{"role": "system", "content": G.cond(ps, "plain")[0]}, {"role": "user", "content": G.user_msg(ps, p)}]
            ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True)
            if hasattr(ids, "keys"): ids = ids["input_ids"]     # newer tokenizers return an encoding object, not a list of ids
            ids = [int(x) for x in ids]
            mt = min(G.maxtok(ps), max(64, a.max_model_len - len(ids) - 16))
            seed = int(hashlib.md5(f"{SEED}:{ps}:{fam}:{s}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31)
            prompts.append({"prompt_token_ids": ids}); sps.append(SamplingParams(temperature=1.0, top_p=0.95, max_tokens=mt, seed=seed))
        outs = llm.generate(prompts, sps, use_tqdm=False, lora_request=lr); f = HERE / f"candidates_{ps}_{fam}.csv"; new = not f.exists()
        with open(f, "a", newline="") as o:
            w = csv.writer(o)
            if new: w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
            for (p, s), out in zip(jobs[ps], outs):
                txt = out.outputs[0].text.strip()
                w.writerow([f"{p['pool_id']}_{fam}_s{s}", p["pool_id"], fam, f"s{s}", txt, len(txt)])
        print(f"{ps}: {len(jobs[ps])} in {time.time() - t0:.0f}s", flush=True)
    print(f"TRAIN_DRAFTS_DONE {fam}", flush=True)


if __name__ == "__main__":
    main()
