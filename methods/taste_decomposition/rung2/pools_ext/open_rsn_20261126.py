#!/usr/bin/env python3
"""Reasoning ladders and team writers for three more open-weight families (2026-11-26: gpt-oss 20B (and 120B if there is
space to download it), Gemma 4 all sizes, OLMo 3 all sizes). Called by generate_think_budget_20261124.py (--model <one of KIND>) and
generate_agents_20261124.py (team writers); the Qwen 3 / Qwen 2.5 paths of those scripts do not come here and are unchanged.

How each family switches and delimits its reasoning (read from each checkpoint's own chat_template.jinja / tokenizer_config.json /
generation_config.json, fetched from huggingface.co on 2026-11-26; the sk3 snapshots are checked by `dry --hf`):
  gpt-oss     harmony format. The template takes reasoning_effort = low | medium | high ("Reasoning: <level>" in the system message,
              default medium); there is NO off. The reply is "<|channel|>analysis<|message|> ... <|end|>" (reasoning) and then
              "<|start|>assistant<|channel|>final<|message|> ... <|return|>" (the answer); all of these are special tokens. The system
              message also carries "Current date: " + strftime_now(), which is pinned here to GPTOSS_DATE so prompts do not change by day.
              Ladder: the three effort levels (reasoning up to --rb-ceiling tokens), plus caps 128..8192 at effort high (optional).
  Gemma 4     enable_thinking (default false). On: "<|think|>" opens the system turn and the model writes "<|channel>thought\\n ...
              <channel|>" before the answer (special tokens). Off: no "<|think|>"; the 12B, 26B-A4B and 31B templates also open the
              model turn with an empty "<|channel>thought\\n<channel|>", E2B and E4B do not. Ladder: off (generate_ext's call) + caps.
              Gemma 4 is the criteria judge's family: its sources get their own tags.
  OLMo 3 Think the template always opens the reply with "<|im_start|>assistant\\n<think>" and has no switch; "</think>" is PLAIN TEXT
              (not in added_tokens_decoder; several BPE tokens), as generate_ext.THINK_LONG says (generate_doc.py's 2026-11-19 note that it
              is a special token does not match the tokenizer). An empty "<think></think>" is therefore not a mode the checkpoint has:
              its "off" level is NOT measured within the checkpoint. Ladder: caps 128..8192 only; the thinking-off reading is the
              Instruct checkpoint of the same size (olmo7b_inst = Olmo-3-7B-Instruct, olmo32b_inst = Olmo-3.1-32B-Instruct), read as a
              separate sibling. 32B Think = allenai/Olmo-3-32B-Think (the post-training ladder's checkpoint, on sk3); Olmo-3.1-32B-Think
              exists too (key olmo31_32b_think, not on sk3, not in the lane).

Two-stage generation (as generate_think_budget_20261124.py does for Qwen 3): stage 1 writes the reasoning, from the model's own
template with reasoning on, at the vendor's generation_config temperature and top_p (RSN_SAMPLING; top_k is never set, as in every
other source), until the model closes it or the cap is reached; stage 2 closes the reasoning with the family's own closing marker
(CLOSE) and writes the answer at the condition's temperature, top_p 0.95, the task's answer limit (gen_spec.maxtok) and the
condition's seed. The candidate is the answer only. No repetition penalty anywhere.

  python3 -I open_rsn_20261126.py selftest                         answer extraction on synthetic outputs (no model, no tokenizer)
  python3 -I open_rsn_20261126.py dry --meta <dir> [--models ...]   laptop: render with the fetched chat templates (jinja2)
  <gemma4 env>/bin/python open_rsn_20261126.py dry --hf [--models ...]   sk3 (CPU): render with each snapshot's own tokenizer, check ids
  python3 open_rsn_20261126.py download <key> [...]                sk3: verify each checkpoint; download only a missing one (OWN cache)
  python3 open_rsn_20261126.py path <key>                          prints the snapshot folder (exit 1 if none is complete)
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, re, shutil, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_spec as G  # noqa: E402
import generate_ext as GE  # noqa: E402

# ------------------------------------------------------------------ families
NEW_REPOS = {"gptoss_20b": "openai/gpt-oss-20b", "gptoss_120b": "openai/gpt-oss-120b",
             "olmo32b_think": "allenai/Olmo-3-32B-Think", "olmo32b_inst": "allenai/Olmo-3.1-32B-Instruct",
             "olmo31_32b_think": "allenai/Olmo-3.1-32B-Think"}
KIND = {"gptoss_20b": "harmony", "gptoss_120b": "harmony",
        **{f: "gemma4" for f in GE.GEMMA4_IT},
        "olmo7b_think": "olmo_think", "olmo32b_think": "olmo_think", "olmo31_32b_think": "olmo_think",
        "olmo7b_inst": "plain", "olmo32b_inst": "plain"}
REPO = {**{f: "/".join(GE.SIZE_LADDER[f].split("--", 1)) for f in KIND if f in GE.SIZE_LADDER}, **NEW_REPOS}
SIBLING = {"olmo7b_think": "olmo7b_inst", "olmo32b_think": "olmo32b_inst", "olmo31_32b_think": "olmo32b_inst"}
# download size (GB) of what download() fetches: weights + tokenizer + configs; gpt-oss without original/ and metal/ (huggingface.co, 2026-11-26)
SIZE_GB = {"gptoss_20b": 13.8, "gptoss_120b": 65.2, "gemma4_e2b_it": 10.3, "gemma4_e4b_it": 16.0, "gemma4_12b_it": 24.0,
           "gemma4_26b_it": 51.6, "gemma4_31b_it": 62.6, "olmo7b_think": 14.6, "olmo7b_inst": 14.6, "olmo32b_think": 64.5,
           "olmo32b_inst": 64.5, "olmo31_32b_think": 64.5}
RSN_SAMPLING = {"harmony": (1.0, 1.0),       # gpt-oss: OpenAI's recommended temperature 1.0, top_p 1.0 (generation_config sets neither)
                "gemma4": (1.0, 0.95),       # generation_config: temperature 1.0, top_p 0.95 (top_k 64 left out, as in every Gemma source)
                "olmo_think": (0.6, 0.95)}   # generation_config: temperature 0.6, top_p 0.95 (as diag_think2 / think_two_stage found)
EFFORTS = ("low", "medium", "high")
GPTOSS_DATE = "2026-11-26"                   # pinned "Current date:" of the gpt-oss system message
TEAM_RB = 4096                               # reasoning room of a gpt-oss team call (effort low); longer reasoning is closed there

H_START, H_END, H_RETURN, H_CALL = "<|start|>", "<|end|>", "<|return|>", "<|call|>"
H_ANALYSIS, H_FINAL = "<|channel|>analysis<|message|>", "<|channel|>final<|message|>"
G_OPEN, G_CLOSE, G_TURN_END, G_EOS = "<|channel>thought\n", "<channel|>", "<turn|>", "<eos>"
O_CLOSE = "</think>"
CLOSE = {"harmony": H_END + H_START + "assistant" + H_FINAL, "gemma4": "\n" + G_CLOSE, "olmo_think": "\n" + O_CLOSE}


# ------------------------------------------------------------------ checkpoints
def complete(snap):
    """a snapshot folder with a config, a tokenizer, a chat template and every weight file of its index (or its single *.safetensors)"""
    try:
        f = set(os.listdir(snap))
    except OSError:
        return False
    if "config.json" not in f or not f & {"tokenizer.json", "tokenizer.model", "vocab.json"}:
        return False
    tc = json.load(open(f"{snap}/tokenizer_config.json")) if "tokenizer_config.json" in f else {}
    if "chat_template.jinja" not in f and "chat_template" not in tc:
        return False
    if "model.safetensors.index.json" in f:
        need = set(json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"].values())
    else:
        need = {x for x in f if x.endswith(".safetensors")}
    return bool(need) and all(os.path.exists(os.path.realpath(f"{snap}/{x}")) for x in need)


def find(key):
    """the newest complete snapshot of a family's repo in the shared cache or the user's own cache, or None"""
    name = "models--" + REPO[key].replace("/", "--")
    for c in (GE.CACHE, GE.OWN):
        d = f"{c}/{name}/snapshots"
        if os.path.isdir(d):
            for s in sorted(os.listdir(d), reverse=True):
                if complete(f"{d}/{s}"):
                    return f"{d}/{s}"
    return None


def model_dir(key):
    """the snapshot a generator loads: generate_ext's own lookup for a family it already has (so the thinking-off texts and the ladder
    load the same files), the strict lookup above for the new repositories (the shared cache holds partial gpt-oss entries)"""
    if key in GE.FAMILIES and key not in NEW_REPOS:
        return GE.snapshot(GE.FAMILIES[key])
    p = find(key)
    if not p:
        raise FileNotFoundError(f"no complete snapshot of {REPO[key]} in {GE.CACHE} or {GE.OWN} (run: open_rsn_20261126.py download {key})")
    return p


def download(keys, margin_gb=200):
    """sk3: verify each checkpoint; download a missing one into the user's own cache (anonymous: every repo here is ungated), weights,
    tokenizer, configs and chat template only, never gpt-oss's original/ and metal/ folders. Refuses a download that would leave less
    than margin_gb free. The lane runs this under a flock, so two lane copies download one repository at a time."""
    os.environ.pop("HF_HUB_OFFLINE", None); os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        os.environ.pop(k, None)
    bad = 0
    for key in keys:
        have = find(key)
        if have:
            print(f"OPEN_MODEL_OK {key} {have}", flush=True); continue
        os.makedirs(GE.OWN, exist_ok=True); free = shutil.disk_usage(GE.OWN).free / 1e9; need = SIZE_GB.get(key, 70)
        if free - need < margin_gb:
            print(f"OPEN_MODEL_SKIPPED {key}: {free:.0f} GB free on the cache disk; {REPO[key]} needs {need:.0f} GB and {margin_gb} GB stay free", flush=True)
            bad += 1; continue
        print(f"downloading {REPO[key]} (about {need:.0f} GB; {free:.0f} GB free)", flush=True)
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=REPO[key], cache_dir=GE.OWN, token=False, max_workers=8,
                              allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "*.jinja", "LICENSE*", "README*", "USAGE_POLICY"],
                              ignore_patterns=["original/*", "metal/*"])
            have = find(key)
            print(f"OPEN_MODEL_OK {key} {have} (downloaded)" if have else f"OPEN_MODEL_FAILED {key}: snapshot incomplete after the download", flush=True)
            bad += not have
        except Exception as e:  # noqa: BLE001
            print(f"OPEN_MODEL_FAILED {key}: {type(e).__name__}: {str(e)[:200]}", flush=True); bad += 1
    print("OPEN_DOWNLOAD_DONE" if not bad else f"OPEN_DOWNLOAD_PARTIAL {bad} missing", flush=True)
    return bad


# ------------------------------------------------------------------ prompts
def render(tok, conv, kind, mode):
    """the prompt text of one generation, rendered by the checkpoint's own chat template.
    mode: "off" | "on" (Gemma 4, OLMo 3 Think, plain chat) or an effort level (gpt-oss)"""
    if kind == "harmony":
        assert mode in EFFORTS, mode
        s = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, reasoning_effort=mode)
        s, n = re.subn(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: " + GPTOSS_DATE, s)
        assert n == 1, "gpt-oss template: no 'Current date:' line to pin"
        return s
    if kind == "gemma4":
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=(mode == "on"))
    return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def stop_args(tok, kind, stage):
    """SamplingParams fields that end stage 1 (reasoning) or stage 2 (answer) of a family"""
    tid = lambda t: tok.convert_tokens_to_ids(t)
    if kind == "harmony":
        return dict(stop_token_ids=[tid(H_END), tid(H_RETURN), tid(H_CALL)], skip_special_tokens=False)
    if kind == "gemma4":
        return dict(stop_token_ids=([tid(G_CLOSE)] if stage == 1 else []) + [tid(G_TURN_END), tid(G_EOS)], skip_special_tokens=False)
    if kind == "olmo_think":
        return dict(stop=[O_CLOSE] if stage == 1 else [], stop_token_ids=[tid("<|im_end|>"), tid("<|endoftext|>")])
    return {}


def parse_stage1(kind, text, finish, stop_reason, close_id=None):
    """reasoning output -> (reasoning text, opened, closed, how)
       opened 1 = the model opened its reasoning block itself (OLMo Think: always, the template opens it)
       closed 1 = the model closed it itself within the cap
       how     analysis | final_first | other (gpt-oss); thought | direct (Gemma 4); think (OLMo)"""
    if kind == "harmony":
        if text.startswith(H_ANALYSIS):
            body = text[len(H_ANALYSIS):]; ended = body.endswith(H_END)
            body = body[:-len(H_END)] if ended else body
            return body, 1, int(ended or (finish == "stop" and stop_reason == close_id)), "analysis"
        return "", 0, 0, ("final_first" if text.startswith(H_FINAL) else "other")
    if kind == "gemma4":
        if text.startswith("<|channel>"):
            body = text[len("<|channel>"):]
            body = body[len("thought"):] if body.startswith("thought") else body
            body = body[1:] if body.startswith("\n") else body
            ended = body.endswith(G_CLOSE); body = body[:-len(G_CLOSE)] if ended else body
            return body, 1, int(ended or (finish == "stop" and stop_reason == close_id)), "thought"
        return "", 0, 0, "direct"
    if kind == "olmo_think":
        return text.split(O_CLOSE)[0], 1, int(finish == "stop" and stop_reason == O_CLOSE), "think"
    raise ValueError(kind)


def continuation(kind, body, opened, closed, how):
    """text appended to the stage-1 prompt before the answer: the reasoning, closed with the family's own marker"""
    if kind == "harmony":
        return (H_ANALYSIS + body + CLOSE[kind]) if how == "analysis" else H_FINAL          # no analysis message: straight to the final channel
    if kind == "gemma4":
        return (G_OPEN + body.rstrip() + CLOSE[kind]) if opened else (G_OPEN + G_CLOSE)     # Gemma's own rendering of a thought / of an empty one
    if kind == "olmo_think":
        return (body + O_CLOSE) if closed else (body.rstrip() + CLOSE[kind])               # closed: exactly as think_two_stage continues
    raise ValueError(kind)


def parse_answer(kind, text):
    """answer output -> the candidate text (reasoning and turn markers removed)"""
    t = text or ""
    if kind == "harmony":
        if H_FINAL in t:
            t = t.split(H_FINAL)[-1]
        for m in (H_RETURN, H_END, H_CALL, H_START):
            t = t.split(m)[0]
        return t.strip()
    if kind == "gemma4":
        t = re.sub(r"<\|channel>.*?<channel\|>", "", t, flags=re.S)
        for m in (G_TURN_END, G_EOS, "<|channel>"):
            t = t.split(m)[0]
        return t.strip()
    if kind == "olmo_think":
        return t.split(O_CLOSE)[-1].strip()
    return t.strip()


def two_stage(llm, tok, SamplingParams, kind, prompts, s1, s2, chunk=300):
    """prompts: rendered prompt texts (reasoning on / an effort level); s1, s2: per prompt dicts of temperature, top_p, max_tokens, seed
    for the reasoning and the answer stage -> one dict per prompt: answer, reasoning_tokens, opened, closed, answer_tokens, how"""
    ids = lambda s: list(tok(s, add_special_tokens=False)["input_ids"])
    a1, a2 = stop_args(tok, kind, 1), stop_args(tok, kind, 2)
    close_id = tok.convert_tokens_to_ids({"harmony": H_END, "gemma4": G_CLOSE}[kind]) if kind in ("harmony", "gemma4") else None
    pids = [ids(p) for p in prompts]; res = [None] * len(prompts)
    for c0 in range(0, len(prompts), chunk):
        sl = list(range(c0, min(c0 + chunk, len(prompts))))
        outs = llm.generate([{"prompt_token_ids": pids[i]} for i in sl], [SamplingParams(**s1[i], **a1) for i in sl], use_tqdm=False)
        for i, o in zip(sl, outs):
            x = o.outputs[0]; body, op, cl, how = parse_stage1(kind, x.text, x.finish_reason, x.stop_reason, close_id)
            res[i] = dict(body=body, reasoning_tokens=len(x.token_ids), opened=op, closed=cl, how=how)
    for c0 in range(0, len(prompts), chunk):
        sl = list(range(c0, min(c0 + chunk, len(prompts))))
        pr = [{"prompt_token_ids": pids[i] + ids(continuation(kind, res[i]["body"], res[i]["opened"], res[i]["closed"], res[i]["how"]))} for i in sl]
        outs = llm.generate(pr, [SamplingParams(**s2[i], **a2) for i in sl], use_tqdm=False)
        for i, o in zip(sl, outs):
            res[i].update(answer=parse_answer(kind, o.outputs[0].text), answer_tokens=len(o.outputs[0].token_ids)); res[i].pop("body")
    return res


# ------------------------------------------------------------------ the ladder (generate_think_budget_20261124.py --model <KIND key>)
def plan(a, kind, M):
    """-> [(source, mode, stage-1 token cap, seed offset)]"""
    if kind == "harmony":
        out = [(f"{M}__eff_{e}", e, a.rb_ceiling, 104729 * (EFFORTS.index(e) + 1)) for e in a.efforts]
        return out + [(f"{M}__eff_{a.cap_effort}_rb{B}", a.cap_effort, B, 104729 * B) for B in a.budgets]
    if kind in ("gemma4", "olmo_think"):
        return [(f"{M}__rb{B}", "on", B, 104729 * B) for B in a.budgets]
    return []


def ladder_main(a):
    """the reasoning ladder of one gpt-oss / Gemma 4 / OLMo 3 checkpoint, in the file layout of the Qwen 3 ladder:
       candidates_<task>_<source>.csv  (cand_id, pool_id, family, condition, text, n_chars)
       think_trace_<task>_<source>.csv (cand_id, reasoning_tokens, closed, answer_tokens, opened, how)
       sources: <model>__eff_<low|medium|high> and <model>__eff_high_rb<B> (gpt-oss); <model>__rb<B> (Gemma 4, OLMo Think);
       thinking off (--with-off): candidates_<task>_<model>.csv where it is missing, the call of generate_ext.py (Gemma 4, OLMo Instruct)"""
    M = a.model; kind = KIND[M]; sfx = "_test" if a.test else ""
    if a.with_off and kind == "harmony":
        raise SystemExit("gpt-oss has no thinking-off mode: its lowest level is --efforts low")
    if a.with_off and kind == "olmo_think":
        raise SystemExit(f"OLMo 3 Think has no thinking-off mode; its thinking-off sibling is {SIBLING[M]} (run that model with --with-off)")
    if kind == "plain" and (a.budgets or not a.with_off):
        raise SystemExit(f"{M} is a chat model without reasoning: --with-off only")
    if kind != "harmony" and a.efforts != list(EFFORTS):
        raise SystemExit("--efforts is for gpt-oss only")
    steps = plan(a, kind, M)
    print(f"[{M}] {REPO[M]} ({kind}); sources: {[s[0] for s in steps] + ([M + ' (off)'] if a.with_off else [])}", flush=True)
    if a.dry:
        return dry_main(argparse.Namespace(models=[M], tasks=a.tasks[:2], meta=None, hf=True, full=False))
    from vllm import LLM, SamplingParams
    mml = max([s[2] for s in steps] + [0]) + 12288
    llm = LLM(model=model_dir(M), dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.30")), max_model_len=mml,
              enforce_eager=True, trust_remote_code=True)
    tok = llm.get_tokenizer(); T1, P1 = RSN_SAMPLING.get(kind, (None, None))
    for task in a.tasks:
        pools = G.load_pools(task)[: (2 if a.test else a.n_pools)]; jobs = [(p, c) for p in pools for c in G.CONDITIONS]; mt = G.maxtok(task)
        convs, temps, seeds = [], [], []
        for p, c in jobs:
            sysmsg, temp = G.cond(task, c); convs.append([{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(task, p)}]); temps.append(temp)
            seeds.append(int(hashlib.md5(("%s:%s:%s:%s:%s" % (GE.SEED, task, M, c, p["pool_id"])).encode()).hexdigest(), 16) % (2 ** 31))
        off_csv = HERE / ("candidates_%s_%s%s.csv" % (task, M, sfx))
        if a.with_off and not off_csv.exists():                 # thinking off, as generate_ext.py writes it (same seeds, limit and chat template)
            t0 = time.time(); off = []; kw = {"chat_template_kwargs": GE.CHAT_KW[M]} if M in GE.CHAT_KW else {}
            for c0 in range(0, len(jobs), 300):
                sl = range(c0, min(c0 + 300, len(jobs)))
                for o in llm.chat([convs[i] for i in sl], [SamplingParams(temperature=temps[i], top_p=0.95, max_tokens=mt, seed=seeds[i]) for i in sl], use_tqdm=False, **kw):
                    t = o.outputs[0].text.strip(); off.append(t.split("</think>")[-1].strip() if "</think>" in t else t)
            write_cands(off_csv, jobs, M, off)
            print("THINK_OFF_DONE %s %s: %d texts in %.0fs; empty answers %d" % (task, M, len(off), time.time() - t0, sum(not t for t in off)), flush=True)
        for src, mode, cap, soff in steps:
            out_csv = HERE / ("candidates_%s_%s%s.csv" % (task, src, sfx))
            if out_csv.exists() and not a.test:
                print("skip", task, src, flush=True); continue
            t0 = time.time(); prompts = [render(tok, cv, kind, mode) for cv in convs]
            s1 = [dict(temperature=T1, top_p=P1, max_tokens=cap, seed=(seeds[i] + soff) % (2 ** 31)) for i in range(len(jobs))]
            s2 = [dict(temperature=temps[i], top_p=0.95, max_tokens=mt, seed=seeds[i]) for i in range(len(jobs))]
            res = two_stage(llm, tok, SamplingParams, kind, prompts, s1, s2)
            with open(HERE / ("think_trace_%s_%s%s.csv" % (task, src, sfx)), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["cand_id", "reasoning_tokens", "closed", "answer_tokens", "opened", "how"])
                for (p, c), r in zip(jobs, res): w.writerow(["%s_%s_%s" % (p["pool_id"], src, c), r["reasoning_tokens"], r["closed"], r["answer_tokens"], r["opened"], r["how"]])
            write_cands(out_csv, jobs, src, [r["answer"] for r in res]); n = len(jobs)
            print("THINK_DONE %s %s: %d texts in %.0fs; reasoning tokens mean %.0f; opened by the model %.0f%%; closed by the model %.0f%%; empty answers %d" % (
                task, src, n, time.time() - t0, sum(r["reasoning_tokens"] for r in res) / n, 100 * sum(r["opened"] for r in res) / n,
                100 * sum(r["closed"] for r in res) / n, sum(not r["answer"] for r in res)), flush=True)
            if a.test:
                print("  sample prompt tail:", repr(prompts[0][-160:]), "| answer head:", repr(res[0]["answer"][:160]), flush=True)
    print("THINK_GEN_DONE %s" % M, flush=True)


def write_cands(path, jobs, src, texts):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
        for (p, c), t in zip(jobs, texts): w.writerow(["%s_%s_%s" % (p["pool_id"], src, c), p["pool_id"], src, c, t, len(t)])
    os.replace(tmp, path)


# ------------------------------------------------------------------ team writers (generate_agents_20261124.py)
def writer_name(model, effort):
    """file and seed name of a team writer: the model key, plus the effort level for gpt-oss (gptoss_20b_low)"""
    return f"{model}_{effort}" if KIND.get(model) == "harmony" else model


def team_calls(llm, tok, SamplingParams, convs, s2, effort):
    """gpt-oss team calls at one effort level: reasoning up to TEAM_RB tokens, then the final channel; s2 = the team's own sampling of
    each call (temperature, top_p, max_tokens, seed) -> (texts, summary)"""
    T1, P1 = RSN_SAMPLING["harmony"]
    s1 = [dict(temperature=T1, top_p=P1, max_tokens=TEAM_RB, seed=(x["seed"] + 104729) % (2 ** 31)) for x in s2]
    res = two_stage(llm, tok, SamplingParams, "harmony", [render(tok, cv, "harmony", effort) for cv in convs], s1, s2, chunk=400)
    n = max(len(res), 1)
    summ = "reasoning tokens mean %.0f, closed by the model %.0f%%, no analysis message %d" % (
        sum(r["reasoning_tokens"] for r in res) / n, 100 * sum(r["closed"] for r in res) / n, sum(r["how"] != "analysis" for r in res))
    return [r["answer"] for r in res], summ


# ------------------------------------------------------------------ CPU checks
class JinjaTok:
    """laptop stand-in for a tokenizer: renders a fetched chat template the way transformers does (sandboxed jinja2, trim_blocks,
    lstrip_blocks, loopcontrols, tojson, raise_exception, strftime_now; special tokens from tokenizer_config.json)"""
    def __init__(self, meta):
        import datetime
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        tc = json.load(open(f"{meta}/tokenizer_config.json"))
        src = open(f"{meta}/chat_template.jinja").read() if os.path.exists(f"{meta}/chat_template.jinja") else tc["chat_template"]
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def _raise(m):
            raise ValueError(m)
        env.globals["raise_exception"] = _raise; env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
        self.t = env.from_string(src)
        val = lambda v: v.get("content") if isinstance(v, dict) else v
        self.special = {k: val(tc[k]) for k in ("bos_token", "eos_token", "pad_token", "unk_token") if tc.get(k)}
        self.added = {v["content"]: int(i) for i, v in tc.get("added_tokens_decoder", {}).items()}
        self.named = {k: v for k, v in tc.items() if k.endswith("_token") and isinstance(v, str)}

    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True, **kw):
        assert not tokenize                                       # transformers always passes tools and documents (None when absent)
        return self.t.render(messages=conv, add_generation_prompt=add_generation_prompt, tools=kw.pop("tools", None), documents=kw.pop("documents", None), **self.special, **kw)


def selftest():
    """answer extraction on synthetic outputs of each family (as vLLM returns them: stop token not in the text, special tokens kept)"""
    n = 0

    def eq(got, want, what):
        nonlocal n
        assert got == want, f"{what}: got {got!r}, want {want!r}"; n += 1
    # gpt-oss: analysis closed by <|end|> (vLLM drops the stop token from the text); capped analysis; straight to final; final with trailer
    eq(parse_stage1("harmony", H_ANALYSIS + "We need a joke.", "stop", 200007, 200007), ("We need a joke.", 1, 1, "analysis"), "harmony closed")
    eq(parse_stage1("harmony", H_ANALYSIS + "We need a jo", "length", None, 200007), ("We need a jo", 1, 0, "analysis"), "harmony capped")
    eq(parse_stage1("harmony", H_FINAL + "Answer", "stop", None, 200007)[3], "final_first", "harmony final first")
    eq(continuation("harmony", "We need a jo", 1, 0, "analysis"), H_ANALYSIS + "We need a jo<|end|><|start|>assistant<|channel|>final<|message|>", "harmony closure")
    eq(continuation("harmony", "", 0, 0, "final_first"), H_FINAL, "harmony closure without analysis")
    eq(parse_answer("harmony", "  The text.\n"), "The text.", "harmony answer")
    eq(parse_answer("harmony", "The text.<|end|><|start|>assistant<|channel|>analysis<|message|>more"), "The text.", "harmony answer with trailer")
    eq(parse_answer("harmony", "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>final<|message|>The text."), "The text.", "harmony answer after a stray analysis")
    # Gemma 4: thought closed by <channel|>; capped; direct answer; answer with a second thought block; answer with turn end
    eq(parse_stage1("gemma4", "<|channel>thought\nPlan: two lines.", "stop", 101, 101), ("Plan: two lines.", 1, 1, "thought"), "gemma closed")
    eq(parse_stage1("gemma4", "<|channel>thought\nPlan: two li", "length", None, 101), ("Plan: two li", 1, 0, "thought"), "gemma capped")
    eq(parse_stage1("gemma4", "Here is the joke.", "stop", 106, 101), ("", 0, 0, "direct"), "gemma direct")
    eq(continuation("gemma4", "Plan: two li", 1, 0, "thought"), "<|channel>thought\nPlan: two li\n<channel|>", "gemma closure")
    eq(continuation("gemma4", "", 0, 0, "direct"), "<|channel>thought\n<channel|>", "gemma empty thought")
    eq(parse_answer("gemma4", "The text.<turn|>"), "The text.", "gemma answer")
    eq(parse_answer("gemma4", "<|channel>thought\nmore<channel|>The text."), "The text.", "gemma answer after a second thought")
    # OLMo 3 Think: </think> is a stop STRING (plain text); closed; capped; answer
    eq(parse_stage1("olmo_think", "\nOkay, the user wants", "stop", "</think>"), ("\nOkay, the user wants", 1, 1, "think"), "olmo closed")
    eq(parse_stage1("olmo_think", "\nOkay, the user wa", "length", None), ("\nOkay, the user wa", 1, 0, "think"), "olmo capped")
    eq(continuation("olmo_think", "\nOkay.", 1, 1, "think"), "\nOkay.</think>", "olmo closure (closed, as think_two_stage)")
    eq(continuation("olmo_think", "\nOkay, the user wa ", 1, 0, "think"), "\nOkay, the user wa\n</think>", "olmo closure (capped)")
    eq(parse_answer("olmo_think", "\n\nThe text."), "The text.", "olmo answer")
    eq(parse_answer("olmo_think", "more</think>The text."), "The text.", "olmo answer after a late close")
    print(f"SELFTEST_OK {n} checks", flush=True)


def dry_main(a):
    """render the exact stage-1 prompts of every source of each model (first prompt of each task; all six conditions with --full) and
    the stage-2 continuation of a synthetic reasoning; with --hf, also tokenize them with the snapshot's own tokenizer"""
    selftest(); bad = 0
    for M in a.models:
        kind = KIND[M]
        if a.hf:
            from transformers import AutoTokenizer
            snap = model_dir(M) if (M not in NEW_REPOS or find(M)) else None
            if snap is None:     # weights still downloading: the tokenizer files of any snapshot that has them
                name = "models--" + REPO[M].replace("/", "--")
                snap = next((f"{c}/{name}/snapshots/{s}" for c in (GE.CACHE, GE.OWN) if os.path.isdir(f"{c}/{name}/snapshots")
                             for s in sorted(os.listdir(f"{c}/{name}/snapshots"), reverse=True) if os.path.exists(f"{c}/{name}/snapshots/{s}/tokenizer_config.json")), None)
                print(f"[{M}] no complete snapshot yet; tokenizer from {snap}", flush=True)
            tok = AutoTokenizer.from_pretrained(snap)
        else:
            d = Path(a.meta) / REPO[M].replace("/", "__")
            if not d.exists():
                d = next((x for x in Path(a.meta).iterdir() if x.name.lower() == REPO[M].replace("/", "__").lower()), d)
            tok = JinjaTok(d)
        modes = {"harmony": list(EFFORTS), "gemma4": ["off", "on"], "olmo_think": ["on"], "plain": ["off"]}[kind]
        for task in a.tasks:
            p = G.load_pools(task)[0]
            for c in (G.CONDITIONS if a.full else ["literary"]):
                sysmsg, temp = G.cond(task, c); conv = [{"role": "system", "content": sysmsg}, {"role": "user", "content": G.user_msg(task, p)}]
                for mode in modes:
                    s = render(tok, conv, kind, mode); short = s.replace(sysmsg, "<SYSTEM %d chars>" % len(sysmsg)).replace(conv[1]["content"], "<USER %d chars>" % len(conv[1]["content"]))
                    print(f"\n=== {M} | {task} | {c} | {mode} | stage-1 prompt ({len(s)} chars):\n{short}", flush=True)
                    if kind == "harmony":
                        assert ("Reasoning: %s\n" % mode) in s and ("Current date: " + GPTOSS_DATE) in s and s.endswith("<|start|>assistant"), "gpt-oss prompt"
                    if kind == "gemma4":
                        assert (("<|think|>" in s) == (mode == "on")) and s.startswith("<bos>") and s.count("<bos>") == 1, "Gemma 4 prompt"
                        assert s.endswith("<|turn>model\n") or (mode == "off" and s.endswith("<|turn>model\n<|channel>thought\n<channel|>")), "Gemma 4 generation prompt"
                    if kind == "olmo_think":
                        assert s.endswith("<|im_start|>assistant\n<think>"), "OLMo Think generation prompt"
                    if kind in ("harmony", "gemma4", "olmo_think") and mode != "off":
                        body = {"harmony": "The user wants", "gemma4": "The user wants", "olmo_think": "\nThe user wants"}[kind]
                        print(f"--- stage-2 continuation of a capped reasoning: {continuation(kind, body, 1, 0, {'harmony': 'analysis', 'gemma4': 'thought', 'olmo_think': 'think'}[kind])!r}", flush=True)
                    if a.hf:
                        ids = list(tok(s, add_special_tokens=False)["input_ids"])
                        if tok.decode(ids) != s:
                            print(f"DRY_WARN {M} {mode}: decode(encode(prompt)) differs from the prompt", flush=True)
                        print(f"--- {len(ids)} prompt tokens; first ids {ids[:4]}, last ids {ids[-6:]}", flush=True)
        if a.hf:   # the markers that must be single special tokens, and the one that must not
            one = {"harmony": [H_START, H_END, H_RETURN, H_CALL, "<|channel|>", "<|message|>"], "gemma4": ["<|channel>", G_CLOSE, "<|think|>", G_TURN_END, G_EOS, "<|turn>"],
                   "olmo_think": ["<|im_end|>", "<|endoftext|>"], "plain": []}[kind]
            for m in one:
                i = list(tok(m, add_special_tokens=False)["input_ids"])
                ok = len(i) == 1 and i[0] == tok.convert_tokens_to_ids(m); bad += not ok
                print(f"  token {m!r}: ids {i} {'(one special token)' if ok else 'NOT ONE TOKEN'}", flush=True)
            if kind == "olmo_think":
                i = list(tok(O_CLOSE, add_special_tokens=False)["input_ids"]); print(f"  '</think>': ids {i} ({'plain text, a stop string' if len(i) > 1 else 'ONE TOKEN'})", flush=True)
        elif kind in ("harmony", "olmo_think", "plain"):
            for m in {"harmony": [H_START, H_END, H_RETURN, H_CALL, "<|channel|>", "<|message|>"], "olmo_think": ["<|im_end|>", O_CLOSE, "<think>"], "plain": ["<|im_end|>"]}[kind]:
                print(f"  {m!r}: {'special token %d' % tok.added[m] if m in tok.added else 'not an added token (plain text)'}", flush=True)
        else:
            print("  named special tokens:", {k: v for k, v in tok.named.items() if k in ("soc_token", "eoc_token", "think_token", "sot_token", "eot_token", "bos_token", "eos_token")}, flush=True)
    print("DRY_OK" if not bad else f"DRY_FAILED {bad} marker(s) are not single tokens", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    d = sub.add_parser("dry"); d.add_argument("--models", nargs="+", default=list(KIND)); d.add_argument("--tasks", nargs="+", default=["so", "hashtagwars_verdict"])
    d.add_argument("--meta", default=None, help="folder of fetched templates (<org>__<name>/chat_template.jinja ...)"); d.add_argument("--hf", action="store_true")
    d.add_argument("--full", action="store_true", help="all six conditions")
    dl = sub.add_parser("download"); dl.add_argument("keys", nargs="+"); dl.add_argument("--margin-gb", type=int, default=200)
    pa = sub.add_parser("path"); pa.add_argument("key")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "dry":
        sys.exit(1 if dry_main(a) else 0)
    elif a.cmd == "download":
        sys.exit(1 if download(a.keys, a.margin_gb) else 0)
    else:
        p = find(a.key); print(p or ""); sys.exit(0 if p else 1)


if __name__ == "__main__":
    main()
