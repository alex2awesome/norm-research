#!/usr/bin/env python3
"""Stated-criteria experiment (2026-11-19): chat generation for one open model over all pool sets, one offline vLLM batch engine.
One draft per prompt and condition (stated_spec.conds), first 50 pools, temperature 1.0, top-p .95. Resumable.
  CUDA_VISIBLE_DEVICES=<card> GPU_MEM_UTIL=.24 <vllm env>/bin/python generate_stated.py --family llama8bi
  -> candidates_<poolset>_<family>__sc.csv   (family column "<family>__sc"; conditions sc_neutral, sc_criteria, sc_emph, and for "so" the two *_acc)
"""
from __future__ import annotations
import argparse, csv, hashlib, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
SEED = 20261119


def main():
    import generate_ext as GE, gen_spec as G, stated_spec as SS
    ap = argparse.ArgumentParser(); ap.add_argument("--family", required=True, choices=list(GE.FAMILIES)); ap.add_argument("--poolsets", default="")
    ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("--max-model-len", type=int, default=12288)
    a = ap.parse_args(); fam = f"{a.family}__sc"; sets = a.poolsets.split(",") if a.poolsets else SS.POOLSETS; jobs = {}
    for ps in sets:
        f = HERE / f"candidates_{ps}_{fam}.csv"; done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(f))} if f.exists() else set()
        jobs[ps] = [(p, c) for p in G.load_pools(ps)[:a.n_pools] for c, _ in SS.conds(ps) if (p["pool_id"], c) not in done]
    n = sum(len(v) for v in jobs.values())
    if not n: print("nothing to do"); return
    print(f"[{fam}] {n} generations over {len(sets)} pool sets", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=GE.snapshot(GE.FAMILIES[a.family]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.24")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); kw = {"chat_template_kwargs": GE.CHAT_KW[a.family]} if a.family in GE.CHAT_KW else {}
    for ps in sets:
        if not jobs[ps]: continue
        convs, sps, t0 = [], [], time.time()
        for p, c in jobs[ps]:
            conv = [{"role": "system", "content": SS.system(ps, c)}, {"role": "user", "content": G.user_msg(ps, p)}]
            try: conv_len = len(tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True))
            except Exception: conv_len = len(tok(conv[0]["content"] + conv[1]["content"])["input_ids"]) + 64
            mt = min(G.maxtok(ps), max(64, a.max_model_len - conv_len - 16))
            seed = int(hashlib.md5(f"{SEED}:{ps}:{a.family}:{c}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31)
            convs.append(conv); sps.append(SamplingParams(temperature=1.0, top_p=0.95, max_tokens=mt, seed=seed))
        outs = llm.chat(convs, sps, use_tqdm=False, **kw); f = HERE / f"candidates_{ps}_{fam}.csv"; new = not f.exists()
        with open(f, "a", newline="") as o:
            w = csv.writer(o)
            if new: w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
            for (p, c), out in zip(jobs[ps], outs):
                txt = out.outputs[0].text.strip()
                if "</think>" in txt: txt = txt.split("</think>")[-1].strip()
                w.writerow([f"{p['pool_id']}_{fam}_{c}", p["pool_id"], fam, c, txt, len(txt)])
        print(f"{ps}: {len(jobs[ps])} in {time.time() - t0:.0f}s", flush=True)
    print(f"STATED_GEN_DONE {fam}", flush=True)


if __name__ == "__main__":
    main()
