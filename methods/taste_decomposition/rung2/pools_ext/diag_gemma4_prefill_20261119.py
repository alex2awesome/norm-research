#!/usr/bin/env python3
"""sk3 one-off (2026-11-19, third diagnostic). Findings so far for the Gemma 4 chat checkpoints under the document prompt (raw completion):
sampling settings do not matter; putting <bos> in front does not remove the collapse (31B: 16 of 72 valid with it, 22 of 72 without; 12B with
<bos> often answers like an assistant instead of continuing). The chat prompt with examples is valid in 48 of 48. This run tests the document
as a continuation INSIDE the chat scaffold, with the start token:
  prefill_bos        <bos> + one-line user turn + model turn (empty thought channel, as the template writes it with thinking off) + the document
  prefill_bos_plain  the same without the thought-channel marker
  fs                 chat prompt with the same examples (reference)
   python diag_gemma4_prefill_20261119.py <model name of generate_doc.MODELS> [pools per set, default 4] [samples per pool, default 3]"""
import hashlib, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
SETS = ("bbc", "so", "peer_curation", "reedsy", "mathse_bounty", "patent_outcome")
PRE = ('Write out the plain-text archive requested below. Its records are separated by a line of "=====". Each record is complete and written in the manner of the others.')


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
        if len(tok(pr, add_special_tokens=False)["input_ids"]) + mt + 400 > 16384 - 8: pr, stops, mt = DS.build(ps, p, s, "B")
        built.append((pr, stops, mt))
    head = tok.apply_chat_template([{"role": "user", "content": PRE}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if head.startswith("<bos>"): head = head[len("<bos>"):]
    plain = head.replace("<|channel>thought\n<channel|>", ""); print("scaffold:", repr(head), "| plain:", repr(plain), flush=True)
    seed = lambda ps, p, s: int(hashlib.md5(f"diag:{m}:{ps}:{p['pool_id']}:{s}".encode()).hexdigest(), 16) % (2 ** 31)
    summary = {}; MODES = ("prefill_bos", "prefill_bos_plain", "fs")
    for name in MODES:
        sps = [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=mt, seed=seed(*j), **({} if name == "fs" else {"stop": stops})) for j, (pr, stops, mt) in zip(jobs, built)]
        if name == "fs":
            outs = llm.chat([[{"role": "user", "content": DS.fs_instr(ps) + "\n\n" + pr}] for (ps, p, s), (pr, _s, _m) in zip(jobs, built)], sps, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        else:
            h = head if name == "prefill_bos" else plain
            outs = llm.generate([{"prompt_token_ids": [BOS] + list(tok(h + pr, add_special_tokens=False)["input_ids"])} for pr, _s, _m in built], sps, use_tqdm=False)
        shown = set(); print(f"\n################ setting {name}", flush=True)
        for (ps, p, s), o in zip(jobs, outs):
            raw = o.outputs[0].text; ids = list(o.outputs[0].token_ids); fin = o.outputs[0].finish_reason
            txt = DS.fs_raw(ps, raw) if name == "fs" else raw; c = DS.check(ps, p, txt, fin)
            col = next((i for i in range(0, max(0, len(ids) - 24)) if len(set(ids[i:i + 24])) <= 3), None)
            summary.setdefault((name, ps), []).append((c["valid"], c["loop"], c["empty"], c["n_words"], fin, col is not None, c["ok_len"], c["shape"], c["leak"]))
            key = (ps, c["valid"])
            if key not in shown:
                shown.add(key); t = DS.clean(ps, txt)
                print(f"--- {ps} s{s} | valid {c['valid']} loop {c['loop']} ok_len {c['ok_len']} shape {c['shape']} leak {c['leak']} words {c['n_words']} (target {c['target']}) | tokens {len(ids)} finish {fin} | first tokens {ids[:3]}")
                print("   HEAD:", repr(t[:240])); print("   TAIL:", repr(t[-140:]))
    print("\n################ SUMMARY (valid / n; loops; collapsed; bad length; median words; finish=stop share)")
    for name in MODES:
        row = "%-18s" % name; tot = [0, 0]
        for ps in SETS:
            r = summary[(name, ps)]; v = sum(x[0] for x in r); tot[0] += v; tot[1] += len(r)
            row += "%s %2d/%-2d loop %d col %d len %d med %4d stop %3.0f%% | " % (ps[:6], v, len(r), sum(x[1] for x in r), sum(x[5] for x in r), sum(not x[6] for x in r), int(np.median([x[3] for x in r])), 100 * np.mean([x[4] == "stop" for x in r]))
        print(row + " all %d/%d" % tuple(tot))
    print("\nDIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
