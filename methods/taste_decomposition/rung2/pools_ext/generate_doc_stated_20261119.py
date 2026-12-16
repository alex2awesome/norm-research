#!/usr/bin/env python3
"""STATED-CRITERIA VERSION (2026-11-19, patched copy of generate_doc.py; candidates <model>__scdoc, one draft per pool and condition of stated_spec.conds;
the block of stated_spec.doc_block sits under the header of the document).
Generation with document-style prompts and no chat template (doc_spec.py), one offline vLLM batch engine per model (2026-11-18).

Used for pretrained-only models, and for their post-trained partners on the very same prompts (so the pair differs in weights
only). One engine serves every pool set, then exits.

  full run   python generate_doc.py --model qwen7b_base
             -> candidates_<poolset>_<model>__doc.csv   (first 50 pools x 6 samples; conditions s0..s5; resumable)
  pilot      python generate_doc.py --model qwen7b_base --pilot "A:1.0,B:1.0,B:0.7,C:1.0" --n-pools 8 --samples 2
             -> doc_pilot/<model>.jsonl   (one line per generation with the validity flags of doc_spec.check)
A generation that fails doc_spec.check is drawn again with a new seed, up to --retries times (full run only; the number of
draws is recorded). Sampling: temperature and top_p as given (default 1.0 / 0.95, the chat generators' setting), no repetition penalty.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn"); os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402
try: _mp.set_start_method("spawn", force=True)
except RuntimeError: pass
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SHARED = os.environ.get("HF_SHARED", "/lfs/skampere3/0/shared_hf_cache"); OWN = os.path.join(os.environ.get("HF_HOME", "/lfs/skampere3/0/shared_hf_cache"), "hub")
#        name -> (repo, stage). stage: "pretrained" | the post-training stage the checkpoint is the result of
MODELS = {
    "llama8b_base": ("meta-llama/Llama-3.1-8B", "pretrained"), "llama8bi": ("meta-llama/Llama-3.1-8B-Instruct", "vendor post-training"),
    "tulu8b_sft": ("allenai/Llama-3.1-Tulu-3-8B-SFT", "SFT"), "tulu8b_dpo": ("allenai/Llama-3.1-Tulu-3-8B-DPO", "SFT+DPO"), "tulu8b": ("allenai/Llama-3.1-Tulu-3-8B", "SFT+DPO+RLVR"),
    "llama70b_base": ("meta-llama/Llama-3.1-70B", "pretrained"), "llama70b": ("meta-llama/Llama-3.1-70B-Instruct", "vendor post-training"),
    "gemma12b_pt": ("google/gemma-3-12b-pt", "pretrained"), "gemma12b": ("google/gemma-3-12b-it", "vendor post-training"),
    # 2026-11-18, licence-gated checkpoints fetched with an access token (ptx_download.py gated): pretrained partners of the size ladder's small models
    "llama1b_base": ("meta-llama/Llama-3.2-1B", "pretrained"), "llama1b": ("meta-llama/Llama-3.2-1B-Instruct", "vendor post-training"),
    "llama3b_base": ("meta-llama/Llama-3.2-3B", "pretrained"), "llama3b": ("meta-llama/Llama-3.2-3B-Instruct", "vendor post-training"),
    "gemma1b_pt": ("google/gemma-3-1b-pt", "pretrained"), "gemma1b": ("google/gemma-3-1b-it", "vendor post-training"),
    "gemma4b_pt": ("google/gemma-3-4b-pt", "pretrained"), "gemma4b": ("google/gemma-3-4b-it", "vendor post-training"),
    "gemma27b_pt": ("google/gemma-3-27b-pt", "pretrained"), "gemma27b": ("google/gemma-3-27b-it", "vendor post-training"),
    # Gemma 4 (ungated; all five sizes load in sk3's vLLM 0.23). The repo without a suffix has no chat template (pretrained); "-it" is instruction-tuned.
    "gemma4_e2b_base": ("google/gemma-4-E2B", "pretrained"), "gemma4_e2b": ("google/gemma-4-E2B-it", "vendor post-training"),
    "gemma4_e4b_base": ("google/gemma-4-E4B", "pretrained"), "gemma4_e4b": ("google/gemma-4-E4B-it", "vendor post-training"),
    "gemma4_12b_base": ("google/gemma-4-12B", "pretrained"), "gemma4_12b": ("google/gemma-4-12B-it", "vendor post-training"),
    "gemma4_26b_base": ("google/gemma-4-26B-A4B", "pretrained"), "gemma4_26b": ("google/gemma-4-26B-A4B-it", "vendor post-training"),
    "gemma4_31b_base": ("google/gemma-4-31B", "pretrained"), "gemma4_31b": ("google/gemma-4-31b-it", "vendor post-training"),
    # 2026-11-19: the five post-trained "gemma4_*" sources above are NOT usable under the document prompt: as raw completion these chat checkpoints
    # collapse into repeated tokens within a few tokens (valid stories 4 of 300 at 31B). Diagnostics on sk3 (diag_gemma4_20261119.py,
    # diag_gemma4_bos_20261119.py, diag_gemma4_prefill_20261119.py; 12B and 31B, the same prompts and seeds):
    #   - sampling does not matter (top_k 64, the vendor's suppress_tokens, temperature 0.7): 13 to 16 of 48 valid against 14 of 48;
    #   - their tokenizers do not put <bos> in front of plain text (the chat template supplies it; the pretrained Gemma 4 tokenizers do), but
    #     adding <bos> does not remove the collapse (31B: 16 of 72 valid with it, 22 of 72 without; 12B then often answers like an assistant);
    #   - the SAME document continued inside the chat scaffold works: <bos> + a one-line user turn + the model turn opened as the template opens
    #     it with thinking off (an empty thought channel) + the document: 71 of 72 (12B) and 72 of 72 (31B) valid, no collapse; without the
    #     empty thought channel 48 and 46 of 72; the chat prompt with the same examples (--wrap) 72 of 72.
    # The "_it" names below are the same checkpoints run that way (SCAFFOLD): the document, its continuation point and its stop strings are
    # those of the pretrained partner; only the scaffold in front differs. Start-token handling of every other pair was checked: the same
    # within each pair.
    "gemma4_e2b_it": ("google/gemma-4-E2B-it", "vendor post-training"), "gemma4_e4b_it": ("google/gemma-4-E4B-it", "vendor post-training"),
    "gemma4_12b_it": ("google/gemma-4-12B-it", "vendor post-training"), "gemma4_26b_it": ("google/gemma-4-26B-A4B-it", "vendor post-training"),
    "gemma4_31b_it": ("google/gemma-4-31b-it", "vendor post-training"),
    "qwen3_4b_base": ("Qwen/Qwen3-4B-Base", "pretrained"), "qwen3_4b": ("Qwen/Qwen3-4B", "vendor post-training"),
    "qwen3_8b_base": ("Qwen/Qwen3-8B-Base", "pretrained"), "qwen3_8b": ("Qwen/Qwen3-8B", "vendor post-training"),
    "qwen3_14b_base": ("Qwen/Qwen3-14B-Base", "pretrained"), "qwen3_14b": ("Qwen/Qwen3-14B", "vendor post-training"),
    "qwen3b_base": ("Qwen/Qwen2.5-3B", "pretrained"), "qwen3b": ("Qwen/Qwen2.5-3B-Instruct", "vendor post-training"),
    "qwen7b_base": ("Qwen/Qwen2.5-7B", "pretrained"), "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "vendor post-training"),
    "qwen14b_base": ("Qwen/Qwen2.5-14B", "pretrained"), "qwen14b": ("Qwen/Qwen2.5-14B-Instruct", "vendor post-training"),
    "qwen32b_base": ("Qwen/Qwen2.5-32B", "pretrained"), "qwen32b": ("Qwen/Qwen2.5-32B-Instruct", "vendor post-training"),
    "qwen72b_base": ("Qwen/Qwen2.5-72B", "pretrained"), "qwen72b": ("Qwen/Qwen2.5-72B-Instruct", "vendor post-training"),
    "olmo7b_base": ("allenai/Olmo-3-1025-7B", "pretrained"),
    "olmo7b_inst_sft": ("allenai/Olmo-3-7B-Instruct-SFT", "SFT"), "olmo7b_inst_dpo": ("allenai/Olmo-3-7B-Instruct-DPO", "SFT+DPO"), "olmo7b_inst": ("allenai/Olmo-3-7B-Instruct", "SFT+DPO+RL"),
    "olmo7b_think_sft": ("allenai/Olmo-3-7B-Think-SFT", "SFT"), "olmo7b_think_dpo": ("allenai/Olmo-3-7B-Think-DPO", "SFT+DPO"), "olmo7b_think": ("allenai/Olmo-3-7B-Think", "SFT+DPO+RL"),
    "olmo7b_rl0_math": ("allenai/Olmo-3-7B-RL-Zero-Math", "RL from pretrained"), "olmo7b_rl0_code": ("allenai/Olmo-3-7B-RL-Zero-Code", "RL from pretrained"),
    "olmo7b_rl0_if": ("allenai/Olmo-3-7B-RL-Zero-IF", "RL from pretrained"), "olmo7b_rl0_general": ("allenai/Olmo-3-7B-RL-Zero-General", "RL from pretrained"),
    # allenai/Olmo-3-7B-RL-Zero-Mix ships a config with model_type "olmo2-retrofit" / Olmo2RetrofitForCausalLM, which neither transformers nor vLLM
    # knows; its 355 tensors have the same names and shapes as the sibling RL-Zero checkpoints (model_type "olmo3"), so it is loaded from a side
    # directory that links the same weight files and carries a config with the two labels corrected (made 2026-11-18, sk3).
    "olmo7b_rl0_mix": ("/lfs/skampere3/0/shared_hf_cache/patched/Olmo-3-7B-RL-Zero-Mix__olmo3_config", "RL from pretrained"),
    "olmo32b_base": ("allenai/Olmo-3-1125-32B", "pretrained"),
    "olmo32b_inst_sft": ("allenai/Olmo-3.1-32B-Instruct-SFT", "SFT"), "olmo32b_inst_dpo": ("allenai/Olmo-3.1-32B-Instruct-DPO", "SFT+DPO"), "olmo32b_inst": ("allenai/Olmo-3.1-32B-Instruct", "SFT+DPO+RL"),
    "olmo32b_think_sft": ("allenai/Olmo-3-32B-Think-SFT", "SFT"), "olmo32b_think_dpo": ("allenai/Olmo-3-32B-Think-DPO", "SFT+DPO"), "olmo32b_think": ("allenai/Olmo-3-32B-Think", "SFT+DPO+RL"),
    "tulu70b_sft": ("allenai/Llama-3.1-Tulu-3-70B-SFT", "SFT"), "tulu70b_dpo": ("allenai/Llama-3.1-Tulu-3-70B-DPO", "SFT+DPO"), "tulu70b": ("allenai/Llama-3.1-Tulu-3-70B", "SFT+DPO+RLVR"),
}
SEED = 20261118
SCAFFOLD = {"gemma4_e2b_it", "gemma4_e4b_it", "gemma4_12b_it", "gemma4_26b_it", "gemma4_31b_it"}    # document prompt = <bos> + chat scaffold + the document (see MODELS)
SCAFFOLD_USER = 'Write out the plain-text archive requested below. Its records are separated by a line of "=====". Each record is complete and written in the manner of the others.'


def snapshot(repo):
    if os.path.isdir(repo): return repo  # a local directory (a checkpoint with a corrected config, see olmo7b_rl0_mix)
    name = "models--" + repo.replace("/", "--")
    for c in (SHARED, OWN):
        d = f"{c}/{name}/snapshots"
        if os.path.isdir(d):
            for s in sorted(os.listdir(d), reverse=True):
                f = os.listdir(f"{d}/{s}")
                if "config.json" in f and any(x in f for x in ("tokenizer.json", "tokenizer.model", "vocab.json")): return f"{d}/{s}"
    raise FileNotFoundError(f"no complete snapshot of {repo} in {SHARED} or {OWN}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS)); ap.add_argument("--poolsets", default=""); ap.add_argument("--variant", default="D")
    ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--retries", type=int, default=3); ap.add_argument("--pilot", default=""); ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--wrap", action="store_true")       # 2026-11-18: the same document inside ONE chat message (doc_spec.fs_message), through the model's chat template; candidates <model>__fs
    a = ap.parse_args()
    assert not (a.wrap and MODELS[a.model][1] == "pretrained"), "--wrap needs a chat template: post-trained models only"
    import doc_spec as DS, stated_spec as SS
    assert not a.wrap and not a.pilot, "stated-criteria version: document prompts only"

    def sbuild(ps, p, s, v):     # the record set of sample 0 for every condition, so that the three prompts of one pool differ in the note under the header only
        pr, stops, mt = DS.build(ps, p, 0, v); assert pr.startswith(DS.HEAD[ps])
        return DS.HEAD[ps] + "\n\n" + SS.doc_block(ps, SS.conds(ps)[s][0]) + pr[len(DS.HEAD[ps]):], stops, mt
    sets = a.poolsets.split(",") if a.poolsets else DS.POOLSETS; fam = f"{a.model}__scdoc"
    arms = [(v.split(":")[0], float(v.split(":")[1])) for v in a.pilot.split(",")] if a.pilot else [(a.variant, a.temp)]
    jobs = []                                                # (poolset, pool, sample, variant, temp)
    for ps in sets:
        done = set()
        f = HERE / f"candidates_{ps}_{fam}.csv"
        if not a.pilot and f.exists(): done = {(r["pool_id"], r["condition"]) for r in csv.DictReader(open(f))}
        for p in DS.pools(ps)[:a.n_pools]:
            for s in range(len(SS.conds(ps))):
                for v, t in arms:
                    if (p["pool_id"], SS.conds(ps)[s][0]) not in done: jobs.append((ps, p, s, v, t))
    if not jobs: print("nothing to do"); return
    print(f"[{a.model}] {MODELS[a.model][0]} ({MODELS[a.model][1]}); {len(jobs)} generations over {len(sets)} pool sets; arms {arms}", flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=snapshot(MODELS[a.model][0]), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.30")), max_model_len=a.max_model_len, enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer()

    head = ""
    if a.model in SCAFFOLD and not a.wrap:
        head = tok.apply_chat_template([{"role": "user", "content": SCAFFOLD_USER}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        if head.startswith("<bos>"): head = head[len("<bos>"):]
        # the model turn is opened as each checkpoint's own template opens it with thinking off: 12B, 26B and 31B add an empty thought channel, E2B and E4B do not
        assert head.endswith(("<|turn>model\n<|channel>thought\n<channel|>", "<|turn>model\n")) and tok.bos_token_id is not None, f"unexpected chat scaffold: {head!r}"
        print("chat scaffold in front of the document:", repr(head), flush=True)
    NO_THINK = {"qwen3_4b", "qwen3_8b", "qwen3_14b"} | SCAFFOLD; THINKERS = {"olmo7b_think_sft", "olmo7b_think_dpo", "olmo7b_think", "olmo32b_think_sft", "olmo32b_think_dpo", "olmo32b_think"}
    # 2026-11-19, from diag_think_20261119.py (sk3, special tokens kept, 3,000 extra tokens):
    #  - OLMo Think: the chat template opens the reply with <think>; the model reasons at length and closes with </think>, which is a SPECIAL token.
    #    With the default decoding that token is dropped, so reasoning and answer arrive as one text. Reasoning models are therefore decoded with
    #    special tokens kept and the candidate is what follows </think>. Only 2 of 8 test replies reached </think> within 3,000 extra tokens
    #    (headlines included), so a real run needs a far larger budget; none has been made.
    #  - OLMo RL-Zero (RL from the pretrained model): NOT chat models. Under the same prompt they stop at once on short tasks (empty reply), give a
    #    few lines on Stack Overflow and a short story on Reedsy, with no </think>; the math and code variants write stray text or open reasoning.
    #    Their chat-with-examples candidates (first run, 01:00) are in fs_rl0_not_chat_models_20261119/ on sk3 and are not used. They stay out of
    #    THINKERS; only their document-prompt (raw completion) candidates are valid.
    import re as _re

    def run_wrapped(batch, attempt):
        convs, sps = [], []; extra = 3000 if a.model in THINKERS else 0
        for ps, p, s, v, t in batch:
            pr, _stops, mt = DS.build(ps, p, s, v)
            if len(tok(pr, add_special_tokens=True)["input_ids"]) + mt + extra + 250 > a.max_model_len - 8: pr, _stops, mt = DS.build(ps, p, s, "B" if v in ("C", "D") else "A")
            seed = int(hashlib.md5(f"{SEED}:{a.model}:fs:{ps}:{p['pool_id']}:{s}:{v}:{t}:{attempt}".encode()).hexdigest(), 16) % (2 ** 31)
            convs.append([{"role": "user", "content": DS.fs_instr(ps) + "\n\n" + pr}]); sps.append(SamplingParams(temperature=t, top_p=a.top_p, max_tokens=mt + extra, seed=seed, **({"skip_special_tokens": False} if a.model in THINKERS else {})))
        outs = llm.chat(convs, sps, use_tqdm=False, **({"chat_template_kwargs": {"enable_thinking": False}} if a.model in NO_THINK else {})); res = []
        for (ps, *_), o in zip(batch, outs):
            txt = o.outputs[0].text
            if a.model in THINKERS or "</think>" in txt: txt = txt.split("</think>", 1)[1] if "</think>" in txt else ""      # an unfinished reasoning block leaves no candidate
            if a.model in THINKERS: txt = _re.sub(r"<\|[A-Za-z_]+\|>|</?s>", "", txt)
            res.append((DS.fs_raw(ps, txt), o.outputs[0].finish_reason, len(o.prompt_token_ids or [])))
        return res

    def run(batch, attempt):
        if a.wrap: return run_wrapped(batch, attempt)
        prompts, sps = [], []
        for ps, p, s, v, t in batch:
            pr, stops, mt = sbuild(ps, p, s, v)
            ids = tok(pr, add_special_tokens=True)["input_ids"]
            if len(ids) + mt + (96 if head else 0) > a.max_model_len - 8:          # too long for the window: fall back to fewer records for this prompt
                pr, stops, mt = sbuild(ps, p, s, "B" if v in ("C", "D") else "A")
            seed = int(hashlib.md5(f"{SEED}:sc:{a.model}:{ps}:{p['pool_id']}:{s}:{v}:{t}:{attempt}".encode()).hexdigest(), 16) % (2 ** 31)
            prompts.append(pr); sps.append(SamplingParams(temperature=t, top_p=a.top_p, max_tokens=mt, stop=stops, seed=seed))
        if head: prompts = [{"prompt_token_ids": [tok.bos_token_id] + list(tok(head + pr, add_special_tokens=False)["input_ids"])} for pr in prompts]
        outs = llm.generate(prompts, sps, use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason, len(o.prompt_token_ids or [])) for o in outs]

    t0 = time.time()
    if a.pilot:
        (HERE / "doc_pilot").mkdir(exist_ok=True); res = run(jobs, 0)
        with open(HERE / "doc_pilot" / f"{a.model}.jsonl", "w") as f:
            for (ps, p, s, v, t), (txt, fin, npt) in zip(jobs, res):
                f.write(json.dumps(dict(model=a.model, poolset=ps, pool_id=p["pool_id"], sample=s, variant=v, temp=t, finish=fin, prompt_tokens=npt, raw=txt, text=DS.clean(ps, txt), **DS.check(ps, p, txt, fin))) + "\n")
        print(f"DOC_PILOT_DONE {a.model} {len(jobs)} generations in {time.time() - t0:.0f}s", flush=True); return
    final = {}; todo = list(range(len(jobs)))
    for attempt in range(a.retries + 1):
        res = run([jobs[i] for i in todo], attempt); nxt = []
        for i, (txt, fin, npt) in zip(todo, res):
            ps, p, s, v, t = jobs[i]; ok = DS.check(ps, p, txt, fin)["valid"]
            if ok or attempt == a.retries or i not in final or not final[i][2]:
                if ok or i not in final: final[i] = (DS.clean(ps, txt), attempt + 1, ok)
            if not ok and attempt < a.retries: nxt.append(i)
        print(f"attempt {attempt + 1}: {len(todo)} drawn, {len(todo) - len(nxt)} valid, {len(nxt)} to redraw ({time.time() - t0:.0f}s)", flush=True); todo = nxt
        if not todo: break
    by = {}
    for i, (ps, p, s, v, t) in enumerate(jobs): by.setdefault(ps, []).append((p, s, final[i]))
    for ps, rows in by.items():
        f = HERE / f"candidates_{ps}_{fam}.csv"; new = not f.exists()
        with open(f, "a", newline="") as o:
            w = csv.writer(o)
            if new: w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars", "draws", "valid"])
            for p, s, (txt, draws, ok) in rows: w.writerow([f"{p['pool_id']}_{fam}_{SS.conds(ps)[s][0]}", p["pool_id"], fam, SS.conds(ps)[s][0], txt, len(txt), draws, int(ok)])
        print(f"{ps}: {len(rows)} candidates, {sum(r[2][2] for r in rows)} valid, {sum(1 for r in rows if not r[2][0].strip())} empty", flush=True)
    print(f"DOC_GEN_DONE {a.model} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
