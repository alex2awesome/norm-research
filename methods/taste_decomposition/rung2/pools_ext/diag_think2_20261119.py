#!/usr/bin/env python3
"""sk3 one-off (2026-11-19): OLMo Think under the PLAIN CHAT prompt (generate_ext.py's prompt). The first run (temperature of the condition,
1.0 or 1.3, 3,000 extra tokens, special tokens dropped) gave unfinished reasoning that turned into noise. The vendor's generation_config says
temperature 0.6, top_p 0.95. Which setting closes the reasoning and leaves a usable answer?
   python diag_think2_20261119.py <family of generate_ext.FAMILIES> [reasoning budget in tokens, default 12000] [pools per task, default 3]
Settings (the same prompts and seeds):
  one_cond   one pass at the condition's temperature (1.0; 1.3 for hightemp), budget = answer + reasoning budget
  one_t06    one pass at temperature 0.6
  two_stage  reasoning at 0.6 until </think>; then the answer at the condition's temperature, continued from prompt + reasoning + </think>
"""
import hashlib, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
TASKS = ("bbc", "so", "patent_outcome", "reedsy"); CONDS = ("plain", "literary", "hightemp")


def main():
    import numpy as np
    import gen_spec as G, generate_ext as GE
    from vllm import LLM, SamplingParams
    m = sys.argv[1]; budget = int(sys.argv[2]) if len(sys.argv) > 2 else 12000; npool = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    llm = LLM(model=GE.snapshot(GE.FAMILIES[m]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.30")), max_model_len=32768, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); END = tok.convert_tokens_to_ids("</think>"); print("id of </think>:", END, flush=True)
    jobs = [(t, p, c) for t in TASKS for p in G.load_pools(t)[:npool] for c in CONDS]
    convs, temps, mts = [], [], []
    for t, p, c in jobs:
        sysmsg, temp = G.cond(t, c); convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(t, p)}]); temps.append(temp); mts.append(G.maxtok(t))
    pids = [tok.apply_chat_template(cv, add_generation_prompt=True, tokenize=True) for cv in convs]
    pids = [list(x["input_ids"]) if isinstance(x, dict) or hasattr(x, "keys") else list(x) for x in pids]
    print("end of the templated prompt:", repr(tok.decode(pids[0][-12:])), flush=True)
    seed = lambda j: int(hashlib.md5(f"diag2:{m}:{j[0]}:{j[1]['pool_id']}:{j[2]}".encode()).hexdigest(), 16) % (2 ** 31)
    res = {}

    def report(name, rows):
        print(f"\n################ setting {name}")
        for t in TASKS:
            r = [x for (tt, _p, _c), x in zip(jobs, rows) if tt == t]
            print("  %-15s reasoning closed %2d/%-2d | median reasoning tokens %5d | answers with text %2d | median answer words %4d" % (
                t, sum(x[0] for x in r), len(r), int(np.median([x[1] for x in r])), sum(bool(x[2].strip()) for x in r), int(np.median([len(x[2].split()) for x in r if x[2].strip()] or [0]))))
        for c in CONDS:
            r = [x for (_t, _p, cc), x in zip(jobs, rows) if cc == c]; print("  condition %-9s reasoning closed %2d/%-2d" % (c, sum(x[0] for x in r), len(r)))
        seen = set()
        for (t, p, c), x in zip(jobs, rows):
            if (t, x[0]) in seen: continue
            seen.add((t, x[0])); print(f"  --- {t} / {c} | closed {x[0]} | reasoning tokens {x[1]}"); print("      REASONING TAIL:", repr(x[3][-200:])); print("      ANSWER HEAD:", repr(x[2][:300]))
        res[name] = rows

    for name, tfun in (("one_cond", lambda i: temps[i]), ("one_t06", lambda i: 0.6)):
        sps = [SamplingParams(temperature=tfun(i), top_p=0.95, max_tokens=mts[i] + budget, seed=seed(j), skip_special_tokens=False) for i, j in enumerate(jobs)]
        outs = llm.generate([{"prompt_token_ids": x} for x in pids], sps, use_tqdm=False); rows = []
        for o in outs:
            ids = list(o.outputs[0].token_ids); closed = END in ids; k = ids.index(END) if closed else len(ids)
            rows.append((closed, k, tok.decode(ids[k + 1:], skip_special_tokens=True).strip() if closed else "", tok.decode(ids[:k], skip_special_tokens=True)))
        report(name, rows)

    sps = [SamplingParams(temperature=0.6, top_p=0.95, max_tokens=budget, seed=seed(j), stop_token_ids=[END], skip_special_tokens=False) for j in jobs]
    outs = llm.generate([{"prompt_token_ids": x} for x in pids], sps, use_tqdm=False)
    st1 = []
    for o in outs:
        ids = list(o.outputs[0].token_ids); closed = o.outputs[0].finish_reason == "stop"
        if ids and ids[-1] == END: ids = ids[:-1]
        st1.append((closed, ids))
    todo = [i for i, (cl, _ids) in enumerate(st1) if cl]
    sps = [SamplingParams(temperature=temps[i], top_p=0.95, max_tokens=mts[i], seed=seed(jobs[i]) + 1) for i in todo]
    outs = llm.generate([{"prompt_token_ids": pids[i] + st1[i][1] + [END]} for i in todo], sps, use_tqdm=False) if todo else []
    ans = {i: o.outputs[0].text.strip() for i, o in zip(todo, outs)}; fin = {i: o.outputs[0].finish_reason for i, o in zip(todo, outs)}
    report("two_stage", [(cl, len(ids), ans.get(i, ""), tok.decode(ids, skip_special_tokens=True)) for i, (cl, ids) in enumerate(st1)])
    print("  answers that ended by themselves (finish = stop): %d of %d" % (sum(v == "stop" for v in fin.values()), len(fin)))
    print("\nDIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
