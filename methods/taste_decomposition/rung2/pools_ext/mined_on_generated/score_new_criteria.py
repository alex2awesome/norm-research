#!/usr/bin/env python3
"""Judge scores of the criteria of one mining round (see README.md): Gemma 4 31B, offline vLLM batch, temperature 0, each task's own
base-criteria prompt and answer parser (score_bank_ext.spec), so a new criterion is judged exactly as the task's existing base criteria.
Items: the 400 held-out human rows of the task and the document-prompt drafts of the eight sources of build_mining_inputs.py.
Results per chunk in round<r>/parts_<task>/ (resumable); nothing is written outside this folder.
  CUDA_VISIBLE_DEVICES=<card> <gemma4 env>/bin/python mined_on_generated/score_new_criteria.py --task bbc_mostread --round 1 [--util .45]
  -> mined_on_generated/round<r>/scores_<task>.npz  (X_new items x criteria, ids, kind, family, condition, pool_ids, crit_ids, names)"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass
MG = Path(__file__).resolve().parent; HERE = MG.parent; sys.path.insert(0, str(HERE))
SOURCES = ["llama8bi__doc", "llama8b_base__doc", "qwen14b__doc", "qwen14b_base__doc", "gemma27b__doc", "gemma27b_pt__doc", "olmo32b_inst__doc", "olmo32b_base__doc"]


def main():
    import numpy as np
    import score_bank_ext as SB
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--round", type=int, required=True); ap.add_argument("--util", type=float, default=0.45)
    ap.add_argument("--max-num-seqs", type=int, default=128); ap.add_argument("--chunk", type=int, default=20000); ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(); R = MG / f"round{a.round}"; out = R / f"scores_{a.task}.npz"
    if out.exists(): print("exists:", out); return
    sp = SB.spec("so_accepted_baseonly" if a.task == "so_accepted" else a.task); crit = json.load(open(R / f"criteria_{a.task}.json")); items = SB.load_items(a.task, SOURCES)
    blocks = [SB.BLOCK_D(dict(name=c["name"], description=c["description"])) for c in crit]; prompts = [sp["p_base"](it, b) for it in items for b in blocks]
    from collections import Counter
    print(f"[{a.task} round {a.round}] items {len(items)} {dict(Counter(i['kind'] for i in items))}; new criteria {len(crit)}; prompts {len(prompts)}", flush=True)
    if a.build_only:
        g = next(i for i, it in enumerate(items) if it["kind"] == "gen"); print(prompts[g * len(blocks)][:2500]); return
    parts = R / f"parts_{a.task}"; parts.mkdir(exist_ok=True); idf = parts / "ids.json"; ids_now = [i["id"] for i in items] + [c["id"] for c in crit]
    assert not idf.exists() or json.loads(idf.read_text()) == ids_now, "items or criteria changed since the parts were written"; idf.write_text(json.dumps(ids_now))
    p_ = Path(SB.GEMMA4); model = str(sorted((p_ / "snapshots").iterdir())[-1]) if (p_ / "snapshots").exists() else str(p_)
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=a.util, max_model_len=sp["max_model_len"], enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs,
              limit_mm_per_prompt={"image": 0, "video": 0})
    spar = SamplingParams(temperature=0.0, max_tokens=6); vals = []
    for s in range(0, len(prompts), a.chunk):
        f = parts / f"new_{s}.npy"
        if f.exists(): vals.append(np.load(f)); continue
        t0 = time.time(); outs = llm.chat([[{"role": "user", "content": c}] for c in prompts[s:s + a.chunk]], spar, use_tqdm=False)
        v = np.array([sp["parse_base"](o.outputs[0].text) for o in outs], dtype=float); np.save(f, v); vals.append(v)
        print(f"[new] {min(s + a.chunk, len(prompts))}/{len(prompts)} {time.time() - t0:.0f}s na={np.isnan(v).mean():.3f}", flush=True)
    X = np.concatenate(vals).reshape(len(items), len(crit)); O = lambda k: np.array([i[k] for i in items], dtype=object)
    np.savez_compressed(out, X_new=X, ids=O("id"), pool_ids=O("pool_id"), kind=O("kind"), family=O("family"), condition=O("condition"), crit_ids=np.array([c["id"] for c in crit], dtype=object),
                        names=np.array([c["name"] for c in crit], dtype=object))
    print("MG_SCORE_DONE", a.task, a.round, X.shape, "na %.3f" % float(np.isnan(X).mean()), flush=True)


if __name__ == "__main__":
    main()
