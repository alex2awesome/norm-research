#!/usr/bin/env python3
"""sk3 one-off (2026-11-19, second diagnostic). Finding of diag_gemma4_20261119.py + a tokenizer check: the tokenizers of the Gemma 4 CHAT
checkpoints do not put <bos> in front of plain text (their chat template supplies it); the pretrained Gemma 4 tokenizers do. The document-prompt
runs of the post-trained Gemma 4 models were therefore made without the start token. Does adding it remove the collapse?
   python diag_gemma4_bos_20261119.py <model name of generate_doc.MODELS> [pools per set, default 4] [samples per pool, default 3]
Settings (same prompts and seeds as the first diagnostic): raw = as made (no <bos>); raw_bos = the same tokens with <bos> in front."""
import hashlib, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
SETS = ("bbc", "so", "peer_curation", "reedsy", "mathse_bounty", "patent_outcome")


def main():
    import numpy as np
    import doc_spec as DS, generate_doc as GD
    from vllm import LLM, SamplingParams
    m = sys.argv[1]; npool = int(sys.argv[2]) if len(sys.argv) > 2 else 4; nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    llm = LLM(model=GD.snapshot(GD.MODELS[m][0]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.32")), max_model_len=16384, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); BOS = tok.bos_token_id
    jobs = [(ps, p, s) for ps in SETS for p in DS.pools(ps)[:npool] for s in range(nsamp)]; built = []
    for ps, p, s in jobs:
        pr, stops, mt = DS.build(ps, p, s, "D")
        if len(tok(pr, add_special_tokens=True)["input_ids"]) + mt + 300 > 16384 - 8: pr, stops, mt = DS.build(ps, p, s, "B")
        built.append((pr, stops, mt))
    ids0 = tok(built[0][0], add_special_tokens=True)["input_ids"]; print("tokenizer puts <bos> first by itself:", ids0[0] == BOS, "| bos id", BOS, flush=True)
    seed = lambda ps, p, s: int(hashlib.md5(f"diag:{m}:{ps}:{p['pool_id']}:{s}".encode()).hexdigest(), 16) % (2 ** 31)
    summary = {}
    for name in ("raw", "raw_bos"):
        sps = [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=mt, seed=seed(*j), stop=stops) for j, (pr, stops, mt) in zip(jobs, built)]
        prompts = []
        for pr, _s, _m in built:
            ids = tok(pr, add_special_tokens=False)["input_ids"]
            prompts.append({"prompt_token_ids": ([BOS] if name == "raw_bos" else []) + list(ids)})
        outs = llm.generate(prompts, sps, use_tqdm=False); shown = set(); print(f"\n################ setting {name}", flush=True)
        for (ps, p, s), o in zip(jobs, outs):
            raw = o.outputs[0].text; ids = list(o.outputs[0].token_ids); fin = o.outputs[0].finish_reason; c = DS.check(ps, p, raw, fin)
            summary.setdefault((name, ps), []).append((c["valid"], c["loop"], c["empty"], c["n_words"], fin))
            if ps not in shown:
                shown.add(ps); t = DS.clean(ps, raw); print(f"--- {ps} s{s} | valid {c['valid']} loop {c['loop']} words {c['n_words']} (target {c['target']}) | tokens {len(ids)} finish {fin}"); print("   HEAD:", repr(t[:240])); print("   TAIL:", repr(t[-140:]))
    print("\n################ SUMMARY (valid / n; loops; median words; finish=stop share)")
    for name in ("raw", "raw_bos"):
        row = "%-9s" % name; tot = [0, 0]
        for ps in SETS:
            r = summary[(name, ps)]; v = sum(x[0] for x in r); tot[0] += v; tot[1] += len(r)
            row += "%s %2d/%-2d loop %2d med %4d stop %3.0f%% | " % (ps[:6], v, len(r), sum(x[1] for x in r), int(np.median([x[3] for x in r])), 100 * np.mean([x[4] == "stop" for x in r]))
        print(row + " all %d/%d" % tuple(tot))
    print("\nDIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
