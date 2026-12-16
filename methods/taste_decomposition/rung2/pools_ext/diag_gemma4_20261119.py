#!/usr/bin/env python3
"""sk3 one-off (2026-11-19): the Gemma 4 post-trained checkpoints collapse into repeated tokens under the document prompt (raw completion):
valid stories 4 of 300 for the 31B model. Which setting gives usable text? One engine, the same prompts and seeds under several settings.
Prints the share of valid texts (doc_spec.check) per setting and prompt set, one example per setting, and the tokens just before a collapse.
   python diag_gemma4_20261119.py <model name of generate_doc.MODELS> [pools per set, default 4] [samples per pool, default 3]
Settings:
  raw          the run as it was made: document prompt, raw completion, temperature 1.0, top_p 0.95
  raw_k64      + top_k 64 (the vendor's generation_config)
  raw_k64_sup  + the vendor's suppress_tokens (as a logit bias)
  raw_t07      temperature 0.7, top_p 0.95, top_k 64
  prefill      chat template with a one-line user turn; the SAME document opens the model turn and is continued (raw completion after it)
  fs           chat prompt plus the same examples (the document inside one user message), thinking off
"""
import hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
SETS = ("bbc", "so", "peer_curation", "reedsy")
PRE = ('Write out the plain-text archive requested below. Its records are separated by a line of "=====". Each record is complete and written in the manner of the others.')


def main():
    import numpy as np
    import doc_spec as DS, generate_doc as GD
    from vllm import LLM, SamplingParams
    m = sys.argv[1]; npool = int(sys.argv[2]) if len(sys.argv) > 2 else 4; nsamp = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    path = GD.snapshot(GD.MODELS[m][0])
    llm = LLM(model=path, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.32")), max_model_len=16384, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()
    gc = json.load(open(os.path.join(path, "generation_config.json"))) if os.path.exists(os.path.join(path, "generation_config.json")) else {}
    sup = {int(i): -100.0 for i in gc.get("suppress_tokens", [])}
    print("generation_config:", {k: gc.get(k) for k in ("temperature", "top_p", "top_k", "eos_token_id", "suppress_tokens")}, flush=True)
    jobs = [(ps, p, s) for ps in SETS for p in DS.pools(ps)[:npool] for s in range(nsamp)]
    built = []
    for ps, p, s in jobs:
        pr, stops, mt = DS.build(ps, p, s, "D")
        if len(tok(pr, add_special_tokens=True)["input_ids"]) + mt + 300 > 16384 - 8: pr, stops, mt = DS.build(ps, p, s, "B")
        built.append((pr, stops, mt))
    seed = lambda ps, p, s: int(hashlib.md5(f"diag:{m}:{ps}:{p['pool_id']}:{s}".encode()).hexdigest(), 16) % (2 ** 31)
    head = tok.apply_chat_template([{"role": "user", "content": PRE}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    if head.startswith("<bos>"): head = head[len("<bos>"):]                      # generate() adds the start token itself
    print("chat scaffold of the prefill setting:", repr(head), flush=True)
    MODES = [("raw", "raw", dict(temperature=1.0, top_p=0.95)), ("raw_k64", "raw", dict(temperature=1.0, top_p=0.95, top_k=64))]
    if sup: MODES.append(("raw_k64_sup", "raw", dict(temperature=1.0, top_p=0.95, top_k=64, logit_bias=sup)))
    MODES += [("raw_t07", "raw", dict(temperature=0.7, top_p=0.95, top_k=64)), ("prefill", "prefill", dict(temperature=1.0, top_p=0.95, top_k=64)),
              ("fs", "fs", dict(temperature=1.0, top_p=0.95, top_k=64))]
    special = set(tok.all_special_ids) | {i for i in range(0, 256)} if hasattr(tok, "all_special_ids") else set()
    summary = {}
    for name, kind, kw in MODES:
        sps = [SamplingParams(max_tokens=mt, seed=seed(*j), **({} if kind == "fs" else {"stop": stops}), **kw) for j, (pr, stops, mt) in zip(jobs, built)]
        if kind == "fs":
            outs = llm.chat([[{"role": "user", "content": DS.fs_instr(ps) + "\n\n" + pr}] for (ps, p, s), (pr, _s, _m) in zip(jobs, built)], sps, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        else:
            outs = llm.generate([(head if kind == "prefill" else "") + pr for pr, _s, _m in built], sps, use_tqdm=False)
        shown = set(); print(f"\n################ setting {name}  {kw}", flush=True)
        for (ps, p, s), o in zip(jobs, outs):
            raw = o.outputs[0].text; ids = list(o.outputs[0].token_ids); fin = o.outputs[0].finish_reason
            txt = DS.fs_raw(ps, raw) if kind == "fs" else raw; c = DS.check(ps, p, txt, fin)
            summary.setdefault((name, ps), []).append((c["valid"], c["loop"], c["empty"], c["n_words"], c["ok_len"], len(ids), fin))
            # start of a collapse: the first window of 24 tokens holding at most 3 different tokens
            col = next((i for i in range(0, max(0, len(ids) - 24)) if len(set(ids[i:i + 24])) <= 3), None)
            if ps not in shown or (col is not None and (ps, "col") not in shown):
                tag = "col" if col is not None else "ok"
                if (ps, tag) in shown: continue
                shown.add(ps); shown.add((ps, tag)); t = DS.clean(ps, txt)
                print(f"--- {ps} s{s} | valid {c['valid']} loop {c['loop']} words {c['n_words']} (target {c['target']}) | tokens {len(ids)} finish {fin} | prompt tokens {len(o.prompt_token_ids or [])}")
                print("   HEAD:", repr(t[:260])); print("   TAIL:", repr(t[-160:]))
                if col is not None:
                    a = max(0, col - 28); pcs = tok.convert_ids_to_tokens(ids[a:col + 8])
                    print(f"   collapse starts at token {col} of {len(ids)}; tokens before it:", " ".join(f"{x}" for x in pcs))
                    print("   special ids in the output before the collapse:", [(i, tok.convert_ids_to_tokens([i])[0]) for i in ids[:col + 8] if i in special][:12])
    print("\n################ SUMMARY (valid / n; loops; empty; median words; finish=stop share)")
    print("%-13s" % "setting" + "".join("%-34s" % ps for ps in SETS) + " all")
    for name, _k, _kw in MODES:
        row = "%-13s" % name; tot = [0, 0]
        for ps in SETS:
            r = summary[(name, ps)]; v = sum(x[0] for x in r); tot[0] += v; tot[1] += len(r)
            row += "%-34s" % ("%2d/%-2d loop %2d empty %2d med %4d stop %.0f%%" % (v, len(r), sum(x[1] for x in r), sum(x[2] for x in r), int(np.median([x[3] for x in r])), 100 * np.mean([x[6] == "stop" for x in r])))
        print(row + " %d/%d" % tuple(tot))
    print("\nDIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
