#!/usr/bin/env python3
"""ROB-1d — quantization-loss test (reviewer's 'information loss' alternative).

Same judge (Gemma-4-31B record), same rows/banks/prompts as the frozen scorer;
ONLY the readout changes: instead of the argmax single token (1.0/0.5/0.0/NA),
read the top-logprobs at the first generated position and form a SOFT score
  s = [P(1.0)*1 + P(0.5)*0.5 + P(0.0)*0] / [P(1.0)+P(0.5)+P(0.0)]
(NA when the three scored options carry <5% of top-20 mass). If the VA ladder
on soft scores matches the 4-token ladder, quantization loss is bounded.
Cell: mathse_bounty. Output -> outputs/rob1d_soft_banks_mathse_bounty/.
"""
import os, sys
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_bounty_banks as B
import score_va_gemma_banks as S

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args()
    b = B.BUILDERS["mathse_bounty"]()
    from vllm import LLM, SamplingParams
    llm = LLM(model=S.GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util,
              max_model_len=a.max_model_len, enable_prefix_caching=True,
              trust_remote_code=True, max_num_seqs=512)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    out = B.REPO / "outputs/rob1d_soft_banks_mathse_bounty"
    out.mkdir(parents=True, exist_ok=True)
    items, blocks = b["items"], b["blocks"]
    CH = 3000  # items per shard
    import math
    for si in range(math.ceil(len(items) / CH)):
        f = out / f"mathse_bounty_shard{si}.npz"
        if f.exists():
            print(f"shard {si} exists, skip", flush=True); continue
        rows = items[si*CH:(si+1)*CH]
        convs = [[{"role": "user", "content": f"{b['sys']}\n\n{b['ctx'](r)}\n\n{blk}"}]
                 for r in rows for blk in blocks]
        outs = llm.chat(convs, sp)
        vals = []
        for o in outs:
            lps = o.outputs[0].logprobs
            p = {"1": 0.0, "0.5": 0.0, "0": 0.0}
            if lps:
                for tok, lp in lps[0].items():
                    t = (lp.decoded_token or "").strip()
                    pr = float(np.exp(lp.logprob))
                    if t in ("1", "1.0"): p["1"] += pr
                    elif t in ("0.5", ".5"): p["0.5"] += pr
                    elif t in ("0", "0.0"): p["0"] += pr
            tot = sum(p.values())
            vals.append((p["1"] + 0.5*p["0.5"]) / tot if tot > .05 else np.nan)
        X = np.array(vals, dtype=float).reshape(len(rows), len(blocks))
        vv = np.array([[r.get("v", {}).get(n, np.nan) for n in b.get("v_names", [])] for r in rows]) \
            if b.get("v_names") else np.zeros((len(rows), 0))
        np.savez_compressed(f, X=X,
                            ids=np.array([r["id"] for r in rows], dtype=object),
                            groups=np.array([str(r["group"]) for r in rows], dtype=object),
                            a_names=np.array([m["name"] for m in b["rubrics"]], dtype=object),
                            na_rate=float(np.isnan(X).mean()))
        print(f"shard {si}: NA {np.isnan(X).mean():.3f} mean {np.nanmean(X):.3f}", flush=True)
    print("SOFT_READOUT_DONE", flush=True)

if __name__ == "__main__":
    main()
