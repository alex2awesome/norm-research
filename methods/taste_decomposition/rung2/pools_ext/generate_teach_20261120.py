#!/usr/bin/env python3
"""Teach experiment, step 3 (GPU, 2026-11-20; patched copy of generate_stated.py): one recipient writes under each checkpoint's advice.

Recipient: one chat model (default Llama 3.1 70B Instruct), the first 50 prompts of three pool sets (so, mathse_bounty, reedsy), one draft
per prompt and condition. The system instruction is the plain instruction of gen_spec.py plus ONE block, exactly as stated_spec.system
builds it, with the block replaced by the advice of teach/advice_<checkpoint>.json:
    tc_<checkpoint>_k<k>   "Notes from editors of this venue on what separates the texts they chose from those they did not:" + the notes
The baselines are the recipient's existing stated-criteria drafts (candidates_<poolset>_<family>__sc.csv): sc_neutral (a neutral note of
the same length), sc_criteria(_acc) (the five heaviest criteria of the articulated model), sc_emph(_acc).
  CUDA_VISIBLE_DEVICES=<card> GPU_MEM_UTIL=.88 <vllm env>/bin/python generate_teach_20261120.py --family llama70b
  -> candidates_<poolset>_<family>__tc.csv
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
SEED = 20261120
PS_TASK = {"so": "so_accepted", "mathse_bounty": "mathse_bounty", "reedsy": "reedsy_contest"}
CHECKPOINTS = ["llama8b_base", "tulu8b_sft", "tulu8b_dpo", "tulu8b"]
HEAD = "Notes from editors of this venue on what separates the texts they chose from those they did not:"


def conds(ps):
    """-> [(condition, notes)] for every checkpoint and example set with valid advice"""
    out = []
    for m in CHECKPOINTS:
        f = HERE / "teach" / f"advice_{m}.json"
        if not f.exists(): continue
        for k, e in sorted(json.load(open(f)).get(PS_TASK[ps], {}).items()):
            if e.get("lines"): out.append((f"tc_{m}_{k}", e["lines"]))
    return out


def system(ps, lines):
    import gen_spec as G, stated_spec as SS
    return G.cond(ps, "plain")[0] + "\n\n" + HEAD + "\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(lines)) + "\n\n" + SS.CLOSE


def main():
    import generate_ext as GE, gen_spec as G
    ap = argparse.ArgumentParser(); ap.add_argument("--family", default="llama70b", choices=list(GE.FAMILIES)); ap.add_argument("--poolsets", default=",".join(PS_TASK))
    ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("--max-model-len", type=int, default=12288)
    a = ap.parse_args(); fam = f"{a.family}__tc"; sets = a.poolsets.split(","); jobs = {}
    for ps in sets:
        f = HERE / f"candidates_{ps}_{fam}.csv"; done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(f))} if f.exists() else set()
        jobs[ps] = [(p, c, L) for p in G.load_pools(ps)[:a.n_pools] for c, L in conds(ps) if (p["pool_id"], c) not in done]
    n = sum(len(v) for v in jobs.values())
    if not n: print("nothing to do"); return
    print(f"[{fam}] {n} generations over {len(sets)} pool sets; conditions {[c for c, _ in conds(sets[0])]}", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=GE.snapshot(GE.FAMILIES[a.family]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.24")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); kw = {"chat_template_kwargs": GE.CHAT_KW[a.family]} if a.family in GE.CHAT_KW else {}
    for ps in sets:
        if not jobs[ps]: continue
        convs, sps, t0 = [], [], time.time()
        for p, c, L in jobs[ps]:
            conv = [{"role": "system", "content": system(ps, L)}, {"role": "user", "content": G.user_msg(ps, p)}]
            try: conv_len = len(tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True))
            except Exception: conv_len = len(tok(conv[0]["content"] + conv[1]["content"])["input_ids"]) + 64
            mt = min(G.maxtok(ps), max(64, a.max_model_len - conv_len - 16))
            seed = int(hashlib.md5(f"{SEED}:{ps}:{a.family}:{c}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31)
            convs.append(conv); sps.append(SamplingParams(temperature=1.0, top_p=0.95, max_tokens=mt, seed=seed))
        outs = llm.chat(convs, sps, use_tqdm=False, **kw); f = HERE / f"candidates_{ps}_{fam}.csv"; new = not f.exists()
        with open(f, "a", newline="") as o:
            w = csv.writer(o)
            if new: w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
            for (p, c, L), out in zip(jobs[ps], outs):
                txt = out.outputs[0].text.strip()
                if "</think>" in txt: txt = txt.split("</think>")[-1].strip()
                w.writerow([f"{p['pool_id']}_{fam}_{c}", p["pool_id"], fam, c, txt, len(txt)])
        print(f"{ps}: {len(jobs[ps])} in {time.time() - t0:.0f}s", flush=True)
    print(f"TEACH_GEN_DONE {fam}", flush=True)


if __name__ == "__main__":
    main()
