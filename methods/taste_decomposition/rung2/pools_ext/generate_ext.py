#!/usr/bin/env python3
"""Pool extension: open-model generation for the five new tasks. Mirrors rung2_generate_pools.py:
one generator family per process, six conditions, one sample per pool and condition, chunked and
resumable. Families exclude the judge's (Gemma) and the dense model's (Llama) families.

Run on a GPU box, one family per process:
  NR_REPO=<repo> CUDA_VISIBLE_DEVICES=<card> GPU_MEM_UTIL=0.45 <vllm env>/bin/python \
      generate_ext.py --task press_verdict --family qwen14b
-> candidates_<task>_<family>.csv
"""
from __future__ import annotations

import argparse, csv, hashlib, os, sys, time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_spec as G  # noqa: E402

CACHE = os.environ.get("HF_SHARED", "/lfs/skampere2/0/shared_hf_cache")
SEED = 20261111
FAMILIES = {"qwen14b": f"{CACHE}/models--Qwen--Qwen2.5-14B-Instruct", "phi4": f"{CACHE}/models--microsoft--phi-4"}
# 2026-11-17, generator size ladder (one family, Qwen2.5-Instruct, at five sizes with the 14B above): a size that is not in the shared
# cache is looked up in the user's own cache, where qsize_download.py puts it.
OWN = os.path.join(os.environ.get("HF_HOME", "/lfs/skampere3/0/shared_hf_cache"), "hub")
SIZE_LADDER = {"qwen3b": "Qwen--Qwen2.5-3B-Instruct", "qwen7b": "Qwen--Qwen2.5-7B-Instruct", "qwen32b": "Qwen--Qwen2.5-32B-Instruct", "qwen72b": "Qwen--Qwen2.5-72B-Instruct",
               # 2026-11-17: two more families. The dense model is a tuned Llama-3.1-8B and the judge is Gemma-4, so each of these
               # shares a family with one of the two scorers: read them next to the Qwen ladder, never pooled into the "open" set.
               "llama1b": "meta-llama--Llama-3.2-1B-Instruct", "llama3b": "meta-llama--Llama-3.2-3B-Instruct", "llama8bi": "meta-llama--Llama-3.1-8B-Instruct",
               "llama70b": "meta-llama--Llama-3.1-70B-Instruct", "gemma4b": "google--gemma-3-4b-it", "gemma12b": "google--gemma-3-12b-it", "gemma27b": "google--gemma-3-27b-it",
               # 2026-11-18, pre- vs post-training comparison: post-trained checkpoints in chat mode (their pretrained partners run through generate_doc.py)
               "tulu8b_sft": "allenai--Llama-3.1-Tulu-3-8B-SFT", "tulu8b_dpo": "allenai--Llama-3.1-Tulu-3-8B-DPO", "tulu8b": "allenai--Llama-3.1-Tulu-3-8B",
               "olmo7b_inst_sft": "allenai--Olmo-3-7B-Instruct-SFT", "olmo7b_inst_dpo": "allenai--Olmo-3-7B-Instruct-DPO", "olmo7b_inst": "allenai--Olmo-3-7B-Instruct",
               "olmo7b_think_sft": "allenai--Olmo-3-7B-Think-SFT", "olmo7b_think_dpo": "allenai--Olmo-3-7B-Think-DPO", "olmo7b_think": "allenai--Olmo-3-7B-Think",
               "qwen3_4b": "Qwen--Qwen3-4B", "qwen3_8b": "Qwen--Qwen3-8B", "qwen3_14b": "Qwen--Qwen3-14B"}
CHAT_KW = {f: {"enable_thinking": False} for f in ("qwen3_4b", "qwen3_8b", "qwen3_14b")}         # hybrid thinkers: write the answer directly
THINKERS = {"olmo7b_think_sft", "olmo7b_think_dpo", "olmo7b_think"}                               # always reason first: more room, reasoning removed from the candidate
# 2026-11-19: the three THINKERS sources above are NOT usable (3,000 extra tokens: the reasoning takes a median of 2,500 to 8,000 tokens, so the
# reply was cut inside it; at temperature 1.3 the reasoning turns into noise). The "_rb16k" names are the same checkpoints generated in two steps
# (think_two_stage): reasoning up to RB tokens at min(condition temperature, 1.0) until "</think>" (plain text in these models, not a special
# token), up to three draws; then the answer at the condition's temperature, continued from prompt + reasoning + "</think>".
THINK_LONG = {"olmo7b_think_sft_rb16k": "allenai--Olmo-3-7B-Think-SFT", "olmo7b_think_dpo_rb16k": "allenai--Olmo-3-7B-Think-DPO", "olmo7b_think_rb16k": "allenai--Olmo-3-7B-Think"}
SIZE_LADDER.update(THINK_LONG); RB = 16000
# 2026-11-19: Gemma 4 chat checkpoints in plain chat mode (thinking off). Gemma 4 is also the criteria judge's family (the 31B is the judge itself).
GEMMA4_IT = {"gemma4_e2b_it": "google--gemma-4-E2B-it", "gemma4_e4b_it": "google--gemma-4-E4B-it", "gemma4_12b_it": "google--gemma-4-12B-it",
             "gemma4_26b_it": "google--gemma-4-26B-A4B-it", "gemma4_31b_it": "google--gemma-4-31b-it"}
SIZE_LADDER.update(GEMMA4_IT); CHAT_KW.update({f: {"enable_thinking": False} for f in GEMMA4_IT})
for _fam, _repo in SIZE_LADDER.items():
    _name = f"models--{_repo}"
    # a cache entry counts only if its newest snapshot holds a config (the shared cache has an empty snapshot folder for Llama-3.2-1B)
    # (and a tokenizer: the shared copy of Qwen2.5-32B-Instruct has 7 of 17 weight shards and no tokenizer files)
    _ok = lambda c: os.path.isdir(f"{c}/{_name}/snapshots") and any(os.path.exists(f"{c}/{_name}/snapshots/{s_}/config.json") and
                    any(os.path.exists(f"{c}/{_name}/snapshots/{s_}/{t_}") for t_ in ("tokenizer.json", "tokenizer.model", "vocab.json"))
                    for s_ in sorted(os.listdir(f"{c}/{_name}/snapshots"))[-1:])
    FAMILIES[_fam] = next((f"{c}/{_name}" for c in (CACHE, OWN) if _ok(c)), f"{OWN}/{_name}")


def snapshot(path):
    snaps = sorted((Path(path) / "snapshots").iterdir())
    assert snaps, f"no snapshot in {path}"
    return str(snaps[-1])


def think_two_stage(llm, tok, SamplingParams, task, family, chunk):
    """reasoning models (THINK_LONG): -> (answers, number of prompts whose reasoning never closed). An unfinished reasoning leaves an empty candidate."""
    convs, temps, seeds = [], [], []
    for p, c in chunk:
        sysmsg, temp = G.cond(task, c); convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(task, p)}]); temps.append(temp)
        seeds.append(int(hashlib.md5(f"{SEED}:{task}:{family}:{c}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31))
    pids = [tok.apply_chat_template(cv, add_generation_prompt=True, tokenize=True) for cv in convs]
    pids = [list(x["input_ids"]) if hasattr(x, "keys") else list(x) for x in pids]
    reason = [None] * len(chunk); todo = list(range(len(chunk)))
    for attempt in range(3):
        if not todo: break
        sps = [SamplingParams(temperature=min(temps[i], 1.0), top_p=0.95, max_tokens=RB, seed=(seeds[i] + 7919 * attempt) % (2 ** 31), stop=["</think>"]) for i in todo]
        outs = llm.generate([{"prompt_token_ids": pids[i]} for i in todo], sps, use_tqdm=False); nxt = []
        for i, o in zip(todo, outs):
            if o.outputs[0].finish_reason == "stop" and o.outputs[0].stop_reason == "</think>": reason[i] = o.outputs[0].text
            else: nxt.append(i)
        todo = nxt
    ok = [i for i in range(len(chunk)) if reason[i] is not None]
    sps = [SamplingParams(temperature=temps[i], top_p=0.95, max_tokens=G.maxtok(task), seed=seeds[i]) for i in ok]
    outs = llm.generate([{"prompt_token_ids": pids[i] + list(tok(reason[i] + "</think>", add_special_tokens=False)["input_ids"])} for i in ok], sps, use_tqdm=False) if ok else []
    ans = {i: o.outputs[0].text.strip() for i, o in zip(ok, outs)}
    return [ans.get(i, "") for i in range(len(chunk))], len(chunk) - len(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True); ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--n-pools", type=int, default=0, help="only the first n pools (the pools of the closed-model jobs); 0 = all")
    a = ap.parse_args()
    pools = G.load_pools(a.task)
    if a.n_pools: pools = pools[:a.n_pools]
    out_csv = HERE / f"candidates_{a.task}_{a.family}.csv"
    done = set()
    if out_csv.exists():
        done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(out_csv))}
        print(f"resume: {len(done)} rows exist", flush=True)
    jobs = [(p, c) for p in pools for c in G.CONDITIONS if (p["pool_id"], c) not in done]
    if not jobs:
        print("nothing to do"); return
    print(f"[{a.task}/{a.family}] {len(pools)} pools, {len(jobs)} generations", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=snapshot(FAMILIES[a.family]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.45")),
              max_model_len=max(a.max_model_len, 32768) if a.family in THINK_LONG else a.max_model_len, enforce_eager=True, trust_remote_code=True)
    mode = "a" if done else "w"
    with open(out_csv, mode, newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
        CH = 300
        for c0 in range(0, len(jobs), CH):
            chunk = jobs[c0:c0 + CH]; convs, sps = [], []
            if a.family in THINK_LONG:
                t0 = time.time(); texts, n_open = think_two_stage(llm, llm.get_tokenizer(), SamplingParams, a.task, a.family, chunk)
                for (p, c), txt in zip(chunk, texts): w.writerow([f"{p['pool_id']}_{a.family}_{c}", p["pool_id"], a.family, c, txt, len(txt)])
                f.flush(); print(f"chunk {c0 // CH + 1}: {len(chunk)} in {time.time() - t0:.0f}s; reasoning never closed: {n_open}", flush=True); continue
            for p, c in chunk:
                sysmsg, temp = G.cond(a.task, c)
                seed = int(hashlib.md5(f"{SEED}:{a.task}:{a.family}:{c}:{p['pool_id']}".encode()).hexdigest(), 16) % (2 ** 31)
                convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(a.task, p)}])
                sps.append(SamplingParams(temperature=temp, top_p=0.95, max_tokens=G.maxtok(a.task) + (3000 if a.family in THINKERS else 0), seed=seed))
            t0 = time.time(); outs = llm.chat(convs, sps, use_tqdm=False, **({"chat_template_kwargs": CHAT_KW[a.family]} if a.family in CHAT_KW else {}))
            for (p, c), o in zip(chunk, outs):
                txt = o.outputs[0].text.strip()
                if a.family in THINKERS or "</think>" in txt:           # keep what follows the reasoning; an unfinished reasoning block leaves no candidate
                    txt = txt.split("</think>")[-1].strip() if "</think>" in txt else ("" if "<think>" in txt else txt)
                w.writerow([f"{p['pool_id']}_{a.family}_{c}", p["pool_id"], a.family, c, txt, len(txt)])
            f.flush(); print(f"chunk {c0 // CH + 1}: {len(chunk)} in {time.time() - t0:.0f}s", flush=True)
    print(f"EXT_GEN_DONE {a.task} {a.family}", flush=True)


if __name__ == "__main__":
    main()
