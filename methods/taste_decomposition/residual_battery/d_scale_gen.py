#!/usr/bin/env python3
"""Experiment D SCALE-UP, generation step (2026-09-24).

Two modes, same engine and sampling as the pilot (Gemma-4-31B-it, judge of record):

  describe   label- and criteria-blind descriptions of stories (the pilot's INSTR, budget 60),
             for every row of --rows not already covered by --skip (the pilot's desc_60.jsonl)
  neutral    the neutralization test of the scaling plan (§3.6c): rewrite each existing
             description (--src) into a flat plot summary, stripping every word that
             characterizes writing, tone, style, structure, genre, quality or effect on the
             reader. The rewrite sees the description only, never the story, so it can only
             remove information. If the AUC holds, content carries the signal; if it drops,
             the describer's characterization did.

Output JSONL rows: id, desc, n_words (+ overlap6 vs. the story in describe mode). Appends and
resumes by id; checkpoints every --chunk items.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d_pilot_gen import GEMMA4, INSTR, SEED, ngrams, trunc  # noqa: E402

import pandas as pd  # noqa: E402

INSTR_NEUTRAL = (
    "TASK: Rewrite the following description of a story as a flat plot summary of about the same "
    "length. Keep only what happens: who the characters are, what they do, where and when, and how "
    "it ends. Remove every word or phrase that characterizes the writing, tone, style, structure, "
    "genre, humor, quality, or effect on the reader (for example 'poignant', 'comedic twist', "
    "'atmospheric', 'subverts expectations', 'lyrical', 'tense', 'satirizes'). State events plainly "
    "and in order. Do not add anything that is not in the description. Output only the summary.\n\n"
    "DESCRIPTION:\n{desc}")


def load_jsonl(p):
    out = {}
    if p and Path(p).exists():
        for l in open(p):
            r = json.loads(l); out[r["id"]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["describe", "neutral"], required=True)
    ap.add_argument("--rows", required=True, help="CSV with id, prompt, story (describe) or id (neutral)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", help="neutral mode: JSONL of descriptions to rewrite")
    ap.add_argument("--skip", nargs="*", default=[], help="JSONL files whose ids are already covered")
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--limit-ids", help="optional CSV with an id column: restrict to these ids")
    ap.add_argument("--gpu-mem", type=float, default=0.45)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=1500)
    a = ap.parse_args()

    rows = pd.read_csv(a.rows)
    rows["id"] = rows.id.astype(str)
    if a.limit_ids:
        keep = set(pd.read_csv(a.limit_ids).id.astype(str)); rows = rows[rows.id.isin(keep)]
    done = set(load_jsonl(a.out))
    for s in a.skip:
        done |= set(load_jsonl(s))
    src = load_jsonl(a.src) if a.mode == "neutral" else {}
    if a.mode == "neutral":
        rows = rows[rows.id.isin(src)]
    todo = rows[~rows.id.isin(done)].reset_index(drop=True)
    print(f"[dscale-gen] mode={a.mode} budget={a.budget}: {len(rows)} rows, {len(rows) - len(todo)} done, {len(todo)} to do", flush=True)
    if len(todo) == 0:
        print("[dscale-gen] nothing to do", flush=True); return

    from vllm import LLM, SamplingParams
    kw = dict(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
              enable_prefix_caching=True, trust_remote_code=True, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=4096)
    try:
        llm = LLM(limit_mm_per_prompt={"image": 0, "audio": 0}, **kw)
    except Exception as e:  # noqa: BLE001
        print(f"[engine] limit_mm_per_prompt rejected ({type(e).__name__}); retrying without", flush=True)
        llm = LLM(**kw)
    n = a.budget
    max_out = int(n * 2.6) + 40
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_out, seed=SEED)
    # token-aware guard (2026-09-24): trunc() is character-based and one story past row 37,500 tokenised to
    # > 6,144 tokens, which killed the run twice (VLLMValidationError). Shrink the story until the prompt fits.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA4)
    tok_budget = a.max_model_len - max_out - 64

    def fit_story(prompt, story):
        body = trunc(story)
        content = f"WRITING PROMPT: {prompt}\n\nSTORY:\n{body}\n\n{INSTR.format(n=n)}"
        while len(tok(content, add_special_tokens=False).input_ids) > tok_budget and len(body) > 400:
            body = body[: int(len(body) * 0.8)]
            content = f"WRITING PROMPT: {prompt}\n\nSTORY:\n{body}\n\n{INSTR.format(n=n)}"
        return content
    if "prompt" in todo.columns:
        todo["prompt"] = todo.prompt.fillna("")
    if "story" in todo.columns:
        todo["story"] = todo.story.fillna("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as fh:
        for start in range(0, len(todo), a.chunk):
            part = todo.iloc[start:start + a.chunk]
            if a.mode == "describe":
                convs = [[{"role": "user", "content": fit_story(str(r.prompt)[:1200], r.story)}] for r in part.itertuples()]
            else:
                convs = [[{"role": "user", "content": INSTR_NEUTRAL.format(desc=src[r.id]["desc"])}] for r in part.itertuples()]
            outs = llm.chat(convs, sp)
            for r, o in zip(part.itertuples(), outs):
                d = o.outputs[0].text.strip()
                rec = {"id": r.id, "desc": d, "n_words": len(d.split())}
                if a.mode == "describe":
                    g = ngrams(d); s6 = ngrams(r.story)
                    rec["overlap6"] = round(len(g & s6) / max(1, len(g)), 4)
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"[dscale-gen] {min(start + a.chunk, len(todo))}/{len(todo)} written", flush=True)
    recs = load_jsonl(a.out)
    nw = pd.Series([r["n_words"] for r in recs.values()])
    rep = {"mode": a.mode, "budget": n, "n": len(recs), "words_median": float(nw.median()),
           "words_p10_p90": [float(nw.quantile(.1)), float(nw.quantile(.9))]}
    if a.mode == "describe":
        ov = pd.Series([r.get("overlap6", 0) for r in recs.values()])
        rep["overlap6_median"] = float(ov.median()); rep["overlap6_frac_gt_0.15"] = float((ov > .15).mean())
    Path(a.out.replace(".jsonl", ".report.json")).write_text(json.dumps(rep, indent=1)); print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
