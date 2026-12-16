#!/usr/bin/env python3
"""Score the competition editorial-approach row's NEW articulated bank with the judge-of-record protocol
(2026-09-29): google/gemma-4-31b-it, bf16, offline vLLM, temperature 0, one prompt per (item, criterion),
four-token readout 1.0 / 0.5 / 0.0 / NA -- the protocol every other task's base bank was scored with.
The row previously had no language-model judge (its "A" was 139 deterministic coded metrics).

Inputs (same directory): cc_population.csv (999 rows in ac_block_oof.npz pair_id order; columns
i,id,text,judgement,group,language) and cc_criteria.json (list of {id,name,description}).
Output: cc_base_gemma_scores.npz (X 999xk, NaN = NA; i; row_id; names; anchors) + report JSON.

  MD_JUDGE_PATH=<gemma snapshot dir> CUDA_VISIBLE_DEVICES=7 python score_cc_base_gemma.py --gpu-mem 0.85
"""
import argparse
import csv
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
GEMMA4 = os.environ.get(
    "MD_JUDGE_PATH",
    "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

ROLE, ITEM, ART = "competitive programmer and contest problem setter", "solution", "a"
SYS = (f"You are an expert {ROLE}. You are given {ART} {ITEM} (the code of one accepted submission to a programming "
       "contest problem; the problem statement is not shown) and ONE quality criterion. Decide how strongly the "
       f"{ITEM}, on its own evidence, satisfies that criterion. Do not compare it with any official, editorial or "
       "reference solution and do not judge its length. Answer with EXACTLY ONE token:\n"
       "  1.0 = clearly satisfies the criterion\n  0.5 = partially / weakly / borderline\n"
       "  0.0 = fails / cuts against the criterion\n"
       f"  NA = the {ITEM} gives no evidence bearing on this criterion\n"
       f"Judge the {ITEM}'s quality, not whether it will be rewarded. Output only the token.")
HEAD, TAIL = 4000, 2000   # code longer than HEAD+TAIL chars is read head + tail (AoPS bank convention)
K_ANCHOR = 50
SEED = 20260806
TAG = "cc_base_gemma"


def parse_tok(t):
    t = (t or "").strip().lower()
    if t.startswith("na") or "n/a" in t or t == "na":
        return np.nan
    if "0.5" in t or t.startswith("0.5"):
        return 0.5
    if re.search(r"\b1(\.0)?\b", t) or t.startswith("1"):
        return 1.0
    if re.search(r"\b0(\.0)?\b", t) or t.startswith("0"):
        return 0.0
    return np.nan


def trunc(code):
    code = code or ""
    return code if len(code) <= HEAD + TAIL else code[:HEAD] + "\n... [middle omitted] ...\n" + code[-TAIL:]


def context(lang, code):
    return f"LANGUAGE: {lang}\n\nSOLUTION CODE:\n```\n{trunc(code)}\n```"


def metric_block(m):
    return f"CRITERION: {m['name']}\nDESCRIPTION: {m.get('description', '')}\n\nAnswer with one token:"


def scramble_code(code, rng):
    toks = (code or "").split()
    rng.shuffle(toks)
    return " ".join(toks[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out_npz = HERE / f"{TAG}_scores.npz"
    if out_npz.exists() and not a.limit:
        print(f"[{TAG}] already scored: {out_npz}", flush=True)
        return
    crits = json.loads((HERE / "cc_criteria.json").read_text())
    rows = []
    with open(HERE / "cc_population.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    assert [int(r["i"]) for r in rows] == list(range(len(rows)))
    if a.limit:
        rows = rows[: a.limit]
    ctx = [context(r["language"], r["text"]) for r in rows]

    rng = random.Random(SEED)
    pos = [r for r in rows if str(r["judgement"]) == "1"]
    neg = [r for r in rows if str(r["judgement"]) == "0"]
    a_ctx, a_tags = [], []
    for _ in range(K_ANCHOR):
        p, n = rng.choice(pos), rng.choice(neg)
        a_ctx += [context(p["language"], p["text"]), context(n["language"], n["text"]),
                  context(p["language"], scramble_code(p["text"], rng))]
        a_tags += ["anchor_pos", "anchor_neg", "anchor_scram"]
    all_ctx = ctx + a_ctx
    blocks = [metric_block(c) for c in crits]
    convs = []
    for c in all_ctx:
        for b in blocks:
            convs.append([{"role": "user", "content": f"{SYS}\n\n{c}\n\n{b}"}])
    print(f"[{TAG}] {len(rows)} rows + {len(a_ctx)} anchors x {len(crits)} criteria = {len(convs)} prompts; judge={GEMMA4}", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enable_prefix_caching=True, trust_remote_code=True,
              max_num_seqs=256)
    sp = SamplingParams(temperature=0.0, max_tokens=6)
    outs = llm.chat(convs, sp)
    raw = [o.outputs[0].text for o in outs]
    X = np.array([parse_tok(t) for t in raw], dtype=float).reshape(len(all_ctx), len(crits))
    Xpop, Xanc = X[: len(rows)], X[len(rows):]
    if a.limit:
        out_npz = HERE / f"{TAG}_scores_limit{a.limit}.npz"
    np.savez_compressed(
        out_npz, X=Xpop,
        crit_ids=np.array([c["id"] for c in crits], dtype=object),
        names=np.array([c["name"] for c in crits], dtype=object),
        i=np.array([int(r["i"]) for r in rows]),
        row_id=np.array([r["id"] for r in rows], dtype=object),
        y=np.array([int(r["judgement"]) for r in rows]),
        Xanchor=Xanc, anchor_tags=np.array(a_tags, dtype=object),
        scale="1.0/0.5/0.0/NA", head_tail=(HEAD, TAIL), judge=GEMMA4, sys_prompt=SYS)

    rep = {"tag": TAG, "judge": GEMMA4, "protocol": "one prompt per (item, criterion); temperature 0; max_tokens 6; tokens 1.0/0.5/0.0/NA",
           "head_tail_chars": [HEAD, TAIL], "n_rows": len(rows), "n_criteria": len(crits), "per_criterion": {}}
    for k, c in enumerate(crits):
        col = Xpop[:, k]
        ok = col[~np.isnan(col)]
        vals, counts = (np.unique(ok, return_counts=True) if len(ok) else (np.array([]), np.array([])))
        rep["per_criterion"][str(c["id"])] = {
            "name": c["name"], "na_rate": float(np.isnan(col).mean()),
            "mean": float(np.mean(ok)) if len(ok) else None,
            "n_distinct": int(len(vals)), "modal_frac": float(counts.max() / len(ok)) if len(ok) else None,
            "value_counts": {str(v): int(n) for v, n in zip(vals, counts)},
            "collapsed": bool(len(ok) == 0 or len(vals) <= 1 or counts.max() / len(ok) > 0.98)}
    from sklearn.metrics import roc_auc_score
    tags = np.array(a_tags)
    item = np.nanmean(Xanc, axis=1)
    pv, nv, sv = item[tags == "anchor_pos"], item[tags == "anchor_neg"], item[tags == "anchor_scram"]
    anc = {"k_per_class": K_ANCHOR,
           "pos_vs_neg_auc": float(roc_auc_score([1] * len(pv) + [0] * len(nv), np.concatenate([pv, nv]))),
           "coherent_vs_scrambled_auc": float(roc_auc_score([1] * (len(pv) + len(nv)) + [0] * len(sv), np.concatenate([pv, nv, sv])))}
    anc["pass_scrambled"] = bool(anc["coherent_vs_scrambled_auc"] >= 0.70)
    rep["anchors"] = anc
    rep["n_collapsed"] = int(sum(v["collapsed"] for v in rep["per_criterion"].values()))
    rep["overall_na_rate"] = float(np.isnan(Xpop).mean())
    rep["n_rows_all_NA"] = int(np.isnan(Xpop).all(axis=1).sum())
    rep["INTERRUPTED_GENERATION_SUSPECTED"] = bool(np.isnan(Xpop).all(axis=1).mean() > 0.02 or np.isnan(Xanc).all(axis=1).sum() > 0)
    (HERE / f"{TAG}_score_report{'_limit%d' % a.limit if a.limit else ''}.json").write_text(json.dumps(rep, indent=2))
    print(f"[{TAG}] ANCHORS {json.dumps(anc)}", flush=True)
    print(f"[{TAG}] COLLAPSED {rep['n_collapsed']} NA {rep['overall_na_rate']:.3f} all-NA rows {rep['n_rows_all_NA']}", flush=True)
    print(f"SCORE_DONE {TAG}", flush=True)


if __name__ == "__main__":
    main()
