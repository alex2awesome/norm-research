#!/usr/bin/env python3
"""Experiment D PILOT, generation step: label-blind, criteria-blind fixed-length descriptions of
every story in outputs/residual_battery/dpilot_cw/rows.csv, written by the judge of record
(Gemma-4-31B-it) with quotation forbidden and audited by word 6-gram overlap.

Two budgets in the pilot: 60 and 250 words (a ~600-word story median).  The story is placed
BEFORE the instruction so the item prefix is shared across budgets (prefix caching).
Chunked + resumable (parts/desc_<N>_<i>.json).  Output: desc_<N>.jsonl with
  id, desc, n_words, overlap6 (fraction of the description's word 6-grams found in the story)
Launch via launch_sk3.sh <gpu> dgen_cw d_pilot_gen.py --gpu-mem <util>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import pandas as pd  # noqa: E402

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
OUT = REPO / "outputs" / "residual_battery" / "dpilot_cw"
GEMMA4 = os.environ.get(
    "GEMMA4_PATH",
    "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/"
    "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")
SEED = 20260919
BUDGETS = (60, 250)
TRUNC_SRC, TRUNC_HEAD, TRUNC_TAIL = 6000, 3600, 2400      # the bank's own story view
MARK = "\n\n[... DETERMINISTIC MIDDLE OMISSION ...]\n\n"

INSTR = ("TASK: Describe this story in about {n} words for someone who will judge its quality "
         "without reading it. Include whatever you consider relevant to that judgment. Do not quote "
         "sentences or reproduce passages from the story; describe them in your own words. Do not "
         "guess how popular the story was or who wrote it. Output only the description.")


def trunc(s):
    s = (s or "").strip()
    return s if len(s) <= TRUNC_SRC else s[:TRUNC_HEAD] + MARK + s[-TRUNC_TAIL:]


WORD = re.compile(r"[a-z0-9']+")


def ngrams(s, n=6):
    w = WORD.findall((s or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=1500, help="items per checkpointed chunk")
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    a = ap.parse_args()
    budgets = [int(b) for b in a.budgets.split(",")]
    rows = pd.read_csv(OUT / "rows.csv")
    rows["prompt"] = rows.prompt.fillna(""); rows["story"] = rows.story.fillna("")
    print(f"[dgen] {len(rows)} items x budgets {budgets}", flush=True)
    (OUT / "parts").mkdir(exist_ok=True)

    from vllm import LLM, SamplingParams
    kw = dict(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
              enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=4096)
    try:
        llm = LLM(limit_mm_per_prompt={"image": 0, "audio": 0}, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"[engine] limit_mm_per_prompt rejected ({type(e).__name__}); retrying without", flush=True)
        llm = LLM(**kw)

    for n in budgets:
        sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=int(n * 2.6) + 40, seed=SEED)
        outp = OUT / f"desc_{n}.jsonl"
        done = set()
        if outp.exists():
            done = {json.loads(l)["id"] for l in open(outp)}
        todo = rows[~rows.id.isin(done)].reset_index(drop=True)
        print(f"[dgen] budget {n}: {len(done)} done, {len(todo)} to do", flush=True)
        with open(outp, "a") as fh:
            for i in range(0, len(todo), a.chunk):
                ch = todo.iloc[i:i + a.chunk]
                t0 = time.time()
                convs = [[{"role": "user", "content": f"WRITING PROMPT: {str(r.prompt)[:1200]}\n\nSTORY:\n{trunc(r.story)}\n\n{INSTR.format(n=n)}"}]
                         for r in ch.itertuples()]
                outs = llm.chat(convs, sp)
                for r, o in zip(ch.itertuples(), outs):
                    d = o.outputs[0].text.strip()
                    g = ngrams(d); gs = ngrams(r.story)
                    ov = (len(g & gs) / len(g)) if g else 0.0
                    fh.write(json.dumps({"id": r.id, "desc": d, "n_words": len(d.split()), "overlap6": round(ov, 4),
                                         "finish": o.outputs[0].finish_reason}) + "\n")
                fh.flush()
                print(f"  [dgen {n}] {min(i + a.chunk, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        recs = [json.loads(l) for l in open(outp)]
        nw = [r["n_words"] for r in recs]; ov = [r["overlap6"] for r in recs]
        rep = {"budget": n, "n": len(recs), "words_median": float(pd.Series(nw).median()), "words_p10_p90": [float(pd.Series(nw).quantile(.1)), float(pd.Series(nw).quantile(.9))],
               "overlap6_median": float(pd.Series(ov).median()), "overlap6_frac_gt_0.15": float(pd.Series(ov).gt(.15).mean()),
               "truncated_by_max_tokens": float(pd.Series([r["finish"] for r in recs]).eq("length").mean())}
        (OUT / f"desc_{n}.report.json").write_text(json.dumps(rep, indent=1))
        print(f"[dgen] budget {n} report {json.dumps(rep)}", flush=True)
    print("DGEN_DONE", flush=True)


if __name__ == "__main__":
    main()
