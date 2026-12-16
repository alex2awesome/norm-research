#!/usr/bin/env python3
"""Gemma 4 31B judge (offline vLLM batch, temperature 0, one token) over a relational jobs file.
  CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python judge_jobs.py --jobs jobs_<cell>.jsonl --out scores_<cell>.jsonl [--util .45]
Writes {id, raw, value} per job (value: 1.0 / 0.5 / 0.0, NaN for NA or unparsable); resumable; prints JUDGE_DONE."""
import argparse, json, math, os, re, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
import multiprocessing as _mp
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass


def parse(t):
    t = t.strip().split()[0].strip(".,:;\"'") if t.strip() else ""
    if t.upper().startswith("NA"): return float("nan")
    try: v = float(t)
    except ValueError: return float("nan")
    return v if v in (0.0, 0.5, 1.0) else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--util", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=8192); ap.add_argument("--chunk", type=int, default=20000); a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]; done = set()
    if Path(a.out).exists(): done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    todo = [j for j in jobs if j["id"] not in done]; print(f"{a.jobs}: {len(jobs)} jobs, {len(todo)} to run", flush=True)
    if todo:
        p_ = Path(os.environ.get("GEMMA4_PATH", "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it"))
        model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=a.max_model_len, enable_prefix_caching=True, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
        sp = SamplingParams(temperature=0.0, max_tokens=6)
        for s in range(0, len(todo), a.chunk):
            b = todo[s:s + a.chunk]; t0 = time.time(); outs = llm.chat([[{"role": "user", "content": j["prompt"]}] for j in b], sp, use_tqdm=False)
            with open(a.out, "a") as f:
                for j, o in zip(b, outs): v = parse(o.outputs[0].text); f.write(json.dumps({"id": j["id"], "raw": o.outputs[0].text[:12], "value": None if math.isnan(v) else v}) + "\n")
            print(f"[judge] {s + len(b)}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print("JUDGE_DONE", a.jobs, flush=True)


if __name__ == "__main__":
    main()
