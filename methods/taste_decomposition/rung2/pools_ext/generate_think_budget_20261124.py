#!/usr/bin/env python3
"""Reasoning-budget ladder for open-weight hybrid thinkers (2026-11-24: a large range of reasoning budgets,
starting with open-source models).

The same prompts and six instruction conditions as generate_ext.py, with the model's reasoning switched ON and capped at B tokens:
  stage 1  the reply is opened by the model's own chat template with thinking enabled; the model reasons for at most B tokens
           (temperature 0.6, the vendor's setting for reasoning; stop at "</think>")
  stage 2  the reasoning block is closed (by the model, or by us when the cap is reached) and the answer is written at the condition's own
           temperature, continued from prompt + reasoning + "</think>"
Budget 0 (thinking off) is the existing source <model> of generate_ext.py. The candidate is the answer only.

  python generate_think_budget_20261124.py --model qwen3_14b --budgets 128 512 2048 8192 --tasks so_accepted ... [--n-pools 50] [--test]
One offline vLLM batch engine for all tasks and budgets. Writes per task and budget, source name <model>__rb<B>:
  candidates_<task>_<model>__rb<B>.csv     candidate format of generate_ext.py (cand_id, pool_id, family, condition, text, n_chars)
  think_trace_<task>_<model>__rb<B>.csv    cand_id, reasoning_tokens (used), closed (1 = the model closed its reasoning itself), answer_tokens
Finished (task, budget) pairs are skipped.

2026-11-26: more families (gpt-oss 20B / 120B, Gemma 4 E2B..31B, OLMo 3 Think 7B / 32B and their Instruct siblings) go to
open_rsn_20261126.ladder_main, which reads each one's own reasoning switch and markers (see that file); the Qwen 3 path below is unchanged.
  --model gptoss_20b --efforts low medium high [--budgets 128 512 2048 8192] [--rb-ceiling 16384]   sources <m>__eff_<e>, <m>__eff_high_rb<B>
  --model gemma4_12b_it --with-off --budgets 128 512 2048 8192                                       sources <m> (off), <m>__rb<B>
  --model olmo7b_think --budgets 128 512 2048 8192 ;  --model olmo7b_inst --with-off                 OLMo Think has no off: its sibling is Instruct
  --dry: render the prompts with the snapshot's tokenizer and exit (CPU)
"""
import argparse, csv, hashlib, os, time
from pathlib import Path
import gen_spec as G
import generate_ext as GE
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    import open_rsn_20261126 as OR                                                    # 2026-11-26: families with their own reasoning markers
    ap.add_argument("--model", default="qwen3_14b", choices=list(GE.CHAT_KW) + [k for k in OR.KIND if k not in GE.CHAT_KW]); ap.add_argument("--tasks", nargs="+", required=True); ap.add_argument("--budgets", nargs="*", type=int, default=[])
    ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("--test", action="store_true")
    ap.add_argument("--with-off", action="store_true", help="also write the thinking-off source candidates_<task>_<model>.csv where it is missing (the call of generate_ext.py: same seeds, limits and chat template)")
    ap.add_argument("--efforts", nargs="+", default=list(OR.EFFORTS), choices=list(OR.EFFORTS), help="gpt-oss only: reasoning effort levels (sources <model>__eff_<level>)")
    ap.add_argument("--cap-effort", default="high", choices=list(OR.EFFORTS), help="gpt-oss only: the effort level at which --budgets caps the reasoning")
    ap.add_argument("--rb-ceiling", type=int, default=16384, help="gpt-oss only: reasoning tokens allowed at an effort level (closed there if reached)")
    ap.add_argument("--dry", action="store_true", help="new families only: render the prompts with the snapshot's tokenizer and exit (CPU)")
    a = ap.parse_args(); M = a.model; sfx = "_test" if a.test else ""
    if M in OR.KIND: return OR.ladder_main(a)                                         # gpt-oss / Gemma 4 / OLMo 3 (the Qwen 3 path below is unchanged)
    if not a.budgets: ap.error("--budgets is required")
    from vllm import LLM, SamplingParams
    llm = LLM(model=GE.snapshot(GE.FAMILIES[M]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.30")), max_model_len=max(a.budgets) + 12288, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); ids = lambda s: list(tok(s, add_special_tokens=False)["input_ids"])
    for task in a.tasks:
        pools = G.load_pools(task)[: (2 if a.test else a.n_pools)]; jobs = [(p, c) for p in pools for c in G.CONDITIONS]; mt = G.maxtok(task)
        convs, temps, seeds = [], [], []
        for p, c in jobs:
            sysmsg, temp = G.cond(task, c); convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(task, p)}]); temps.append(temp)
            seeds.append(int(hashlib.md5(("%s:%s:%s:%s:%s" % (GE.SEED, task, M, c, p["pool_id"])).encode()).hexdigest(), 16) % (2 ** 31))
        pids = [tok.apply_chat_template(cv, add_generation_prompt=True, tokenize=True, enable_thinking=True) for cv in convs]
        pids = [list(x["input_ids"]) if hasattr(x, "keys") else list(x) for x in pids]
        off_csv = HERE / ("candidates_%s_%s%s.csv" % (task, M, sfx))
        if a.with_off and not off_csv.exists():                                      # 2026-11-24 (all tasks): thinking off, as generate_ext.py writes it
            t0 = time.time(); off = []
            for c0 in range(0, len(jobs), 300):
                sl = range(c0, min(c0 + 300, len(jobs)))
                for o in llm.chat([convs[i] for i in sl], [SamplingParams(temperature=temps[i], top_p=0.95, max_tokens=mt, seed=seeds[i]) for i in sl], use_tqdm=False, chat_template_kwargs=GE.CHAT_KW[M]):
                    t = o.outputs[0].text.strip(); off.append(t.split("</think>")[-1].strip() if "</think>" in t else t)
            tmp = Path(str(off_csv) + ".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
                for (p, c), t in zip(jobs, off): w.writerow(["%s_%s_%s" % (p["pool_id"], M, c), p["pool_id"], M, c, t, len(t)])
            os.replace(tmp, off_csv)
            print("THINK_OFF_DONE %s %s: %d texts in %.0fs; empty answers %d" % (task, M, len(off), time.time() - t0, sum(not t for t in off)), flush=True)
        for B in a.budgets:
            src = "%s__rb%d" % (M, B); out_csv = HERE / ("candidates_%s_%s%s.csv" % (task, src, sfx))
            if out_csv.exists() and not a.test: print("skip", task, src, flush=True); continue
            t0 = time.time(); reason, closed, rtok = [], [], []
            for c0 in range(0, len(jobs), 300):
                sl = range(c0, min(c0 + 300, len(jobs)))
                sps = [SamplingParams(temperature=0.6, top_p=0.95, max_tokens=B, seed=(seeds[i] + 104729 * B) % (2 ** 31), stop=["</think>"], skip_special_tokens=False) for i in sl]
                for o in llm.generate([{"prompt_token_ids": pids[i]} for i in sl], sps, use_tqdm=False):
                    x = o.outputs[0]; txt = x.text
                    for end in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>"): txt = txt.split(end)[0]
                    reason.append(txt); closed.append(int(x.finish_reason == "stop" and x.stop_reason == "</think>")); rtok.append(len(x.token_ids))
            ans, atok = [], []
            for c0 in range(0, len(jobs), 300):
                sl = range(c0, min(c0 + 300, len(jobs)))
                sps = [SamplingParams(temperature=temps[i], top_p=0.95, max_tokens=mt, seed=seeds[i]) for i in sl]
                pr = [{"prompt_token_ids": pids[i] + ids((reason[i] if reason[i].lstrip().startswith("<think>") else "<think>\n" + reason[i]).rstrip() + "\n</think>\n\n")} for i in sl]
                for o in llm.generate(pr, sps, use_tqdm=False):
                    t = o.outputs[0].text; t = t.split("</think>")[-1].strip(); ans.append(t); atok.append(len(o.outputs[0].token_ids))
            tmp = Path(str(out_csv) + ".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
                for (p, c), t in zip(jobs, ans): w.writerow(["%s_%s_%s" % (p["pool_id"], src, c), p["pool_id"], src, c, t, len(t)])
            with open(HERE / ("think_trace_%s_%s%s.csv" % (task, src, sfx)), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "reasoning_tokens", "closed", "answer_tokens"])
                for (p, c), r, k, n in zip(jobs, rtok, closed, atok): w.writerow(["%s_%s_%s" % (p["pool_id"], src, c), r, k, n])
            os.replace(tmp, out_csv); n = len(jobs)
            print("THINK_DONE %s %s: %d texts in %.0fs; reasoning tokens mean %.0f; closed by the model %.0f%%; empty answers %d" % (task, src, n, time.time() - t0, sum(rtok) / n, 100 * sum(closed) / n, sum(not t for t in ans)), flush=True)
            if a.test: print("  sample reasoning head:", repr(reason[0][:160]), "| answer head:", repr(ans[0][:160]), flush=True)
    print("THINK_GEN_DONE %s" % M, flush=True)


if __name__ == "__main__":
    main()
