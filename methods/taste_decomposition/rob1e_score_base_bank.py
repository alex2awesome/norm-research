#!/usr/bin/env python3
"""ROB-1e: rescore a closure cell's BASE articulated bank with an alternative judge.

The judge-family sweep needs the WHOLE articulated bank under each judge: the base bank
(this script) plus every mined round's A-routed criteria (the cells' round scorers with
--only-routed / NC_ONLY_ROUTED=1).  Prompt pieces are IMPORTED from the frozen record
scorers so the text the judge sees is byte-identical to the record run:

  jokes_community  47 criteria  datasets/humor/reddit_jokes/va/rubrics.jsonl
                   SYS_JOKES + block + item view from datasets/va_gemma_banks/
                   score_scaleupC_banks.py::build_jokes_community, parse_tok from
                   score_va_gemma_banks.py ({1.0, 0.5, 0.0, NA} scale)
  nc_responded     198 rubrics datasets/notice-and-comment/v4/nc_rubrics.jsonl
                   SYS + block + 4,000-char truncation + parse_tok from
                   datasets/notice-and-comment/v4/score_va_gemma_nc.py

Population = the closure cell's population CSV (same ids/texts as the bank population).
Deliberate, recorded differences from the record bank runs: one flat matrix in population
order instead of 8 hash shards (numerically irrelevant); anchors = the closure-style blinded
K/class battery (pos / neg / scrambled, drawn from this population) in the SAME batch;
chunked .npy checkpoints (resume, never rescore).

Env: NR_REPO (repo root), GEMMA4_PATH (judge snapshot dir), EAGER=1 (Mistral-7B).
Usage (sk2, GPU 0 only):
  CUDA_VISIBLE_DEVICES=0 ... GEMMA4_PATH=<snap> python rob1e_score_base_bank.py \
      --cell jokes_community --out-dir outputs/rob1e_jokes_community/<judge> --util 0.85
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import types
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np  # noqa: E402

REPO = Path(os.environ.get("NR_REPO", str(Path(__file__).resolve().parents[2])))
CLOSURE = REPO / "methods" / "taste_decomposition" / "closure"
GEMMA4 = os.environ.get(
    "GEMMA4_PATH",
    "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/"
    "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")
SEED = 20260806  # closure anchor seed


def scramble(texts, rng):
    words = " ".join(texts).split()
    rng.shuffle(words)
    return " ".join(words[:220])


def build(cell):
    """Return dict(sys, blocks, crit_ids, a_names, ctx(text), parse, rows, y_key, id_key)."""
    import csv
    csv.field_size_limit(10 ** 9)
    if cell == "jokes_community":
        sys.path.insert(0, str(REPO / "datasets" / "va_gemma_banks"))
        import score_scaleupC_banks as C  # noqa: E402
        import score_va_gemma_banks as S  # noqa: E402
        rub_path = REPO / "datasets/humor/reddit_jokes/va/rubrics.jsonl"
        rubrics = [json.loads(l) for l in open(rub_path) if l.strip()]
        blocks = [f"CRITERION: {m['name']}\nDESCRIPTION: {m['description']}\n\n"
                  "Answer with one token:" for m in rubrics]           # == build_jokes_community
        b = dict(sys=C.SYS_JOKES, blocks=blocks, parse=S.parse_tok,
                 crit_ids=[str(m["rubric_id"]) for m in rubrics],
                 a_names=[m["name"] for m in rubrics],
                 ctx=lambda text: f'JOKE:\n"{text}"',                 # == build_jokes_community.ctx
                 id_key="id", y_key="judgement", max_model_len=8192,
                 pop=CLOSURE / "jokes_community" / "jokes_community_population.csv",
                 source=str(rub_path.relative_to(REPO)))
    elif cell == "nc_responded":
        try:
            from vllm import LLM, SamplingParams  # noqa: F401
        except Exception:  # laptop check only: the frozen module imports vllm at top
            sys.modules["vllm"] = types.SimpleNamespace(LLM=None, SamplingParams=None)
        sys.path.insert(0, str(REPO / "datasets" / "notice-and-comment" / "v4"))
        import score_va_gemma_nc as N  # noqa: E402
        rub_path = REPO / "datasets/notice-and-comment/v4/nc_rubrics.jsonl"
        rubrics = []
        for line in open(rub_path):
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("name"):
                    rubrics.append(r)
        blocks = [(f"CRITERION: {m['name']}\n"
                   f"DESCRIPTION: {m.get('description', '')}\n\nAnswer with one token:")
                  for m in rubrics]                                    # == score_va_gemma_nc.main
        b = dict(sys=N.SYS, blocks=blocks, parse=N.parse_tok,
                 crit_ids=[str(m["rubric_id"]) for m in rubrics],
                 a_names=[m["name"] for m in rubrics],
                 ctx=lambda text: f"PUBLIC COMMENT:\n{(text or '')[:4000]}",  # == score_va_gemma_nc
                 id_key="doc_id", y_key="y", max_model_len=4096,
                 pop=CLOSURE / "nc_responded" / "nc_responded_population.csv",
                 source=str(rub_path.relative_to(REPO)))
    else:
        raise SystemExit(f"unknown cell {cell}")
    with open(b["pop"], newline="") as fh:
        b["rows"] = list(csv.DictReader(fh))
    return b


def prompt(b, text, block):
    return f"{b['sys']}\n\n{b['ctx'](text)}\n\n{block}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=["jokes_community", "nc_responded"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=27000)
    ap.add_argument("--anchor-k", type=int, default=50)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "base_bank_scores.npz"
    if npz.exists():
        print(f"[base] {npz} exists, skipping", flush=True)
        print("BASE_BANK_SCORE_DONE", flush=True)
        return

    b = build(a.cell)
    rows, blocks, k = b["rows"], b["blocks"], len(b["blocks"])
    texts = [r["text"] or "" for r in rows]
    ids = [r[b["id_key"]] for r in rows]
    y = np.array([int(r[b["y_key"]]) for r in rows])
    print(f"[base] cell={a.cell} rows={len(rows)} criteria={k} judge={GEMMA4}", flush=True)

    rng = random.Random(SEED)
    pos = [t for t, yy in zip(texts, y) if yy == 1]
    neg = [t for t, yy in zip(texts, y) if yy == 0]
    a_texts, a_tags = [], []
    for _ in range(a.anchor_k):
        p, n = rng.choice(pos), rng.choice(neg)
        a_texts += [p, n, scramble([p, n], rng)]
        a_tags += ["anchor_pos", "anchor_neg", "anchor_scram"]
    all_texts = texts + a_texts
    convs = [[{"role": "user", "content": prompt(b, t, blk)}] for t in all_texts for blk in blocks]
    print(f"[base] {len(texts)} rows + {len(a_texts)} anchors x {k} = {len(convs)} prompts",
          flush=True)
    phash = hashlib.sha256((b["sys"] + "||" + "||".join(blocks)).encode()).hexdigest()[:16]

    from vllm import LLM, SamplingParams
    kw = {}
    if os.environ.get("EAGER") == "1":
        kw["enforce_eager"] = True
    llm = LLM(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util,
              max_model_len=a.max_model_len or b["max_model_len"], enable_prefix_caching=True,
              trust_remote_code=True, max_num_seqs=a.max_num_seqs, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    parts = out / "base_bank_scores_parts"
    parts.mkdir(exist_ok=True)
    vals = []
    for s in range(0, len(convs), a.chunk):
        f = parts / f"main_{s}.npy"
        if f.exists():
            vals.append(np.load(f))
            print(f"[base] {min(s + a.chunk, len(convs))}/{len(convs)} (cached)", flush=True)
            continue
        outs = llm.chat(convs[s:s + a.chunk], sp)
        v = np.array([b["parse"](o.outputs[0].text) for o in outs], dtype=float)
        np.save(f, v)
        vals.append(v)
        print(f"[base] {min(s + a.chunk, len(convs))}/{len(convs)}", flush=True)
    X = np.concatenate(vals).reshape(len(all_texts), k)
    Xpop, Xanc = X[:len(texts)], X[len(texts):]
    np.savez_compressed(
        npz, X=Xpop, Xanchor=Xanc, anchor_tags=np.array(a_tags, dtype=object),
        crit_ids=np.array(b["crit_ids"], dtype=object), a_names=np.array(b["a_names"], dtype=object),
        ids=np.array(ids, dtype=object), y=y, scale="1.0/0.5/0.0/NA", judge=GEMMA4,
        prompt_hash=phash, rubrics_source=b["source"])

    rep = {"cell": a.cell, "judge": GEMMA4, "n_rows": len(texts), "n_criteria": k,
           "prompt_hash": phash, "overall_na_rate": float(np.isnan(Xpop).mean()),
           "n_rows_all_NA": int(np.isnan(Xpop).all(axis=1).sum()), "per_criterion": {}}
    for j, cid in enumerate(b["crit_ids"]):
        col = Xpop[:, j]
        ok = col[~np.isnan(col)]
        vals_, counts = (np.unique(ok, return_counts=True) if len(ok) else (np.array([]), np.array([])))
        rep["per_criterion"][cid] = {
            "name": b["a_names"][j], "na_rate": float(np.isnan(col).mean()),
            "mean": float(np.mean(ok)) if len(ok) else None, "n_distinct": int(len(vals_)),
            "modal_frac": float(counts.max() / len(ok)) if len(ok) else None,
            "collapsed": bool(len(ok) == 0 or len(vals_) <= 1 or counts.max() / len(ok) > 0.98)}
    rep["n_collapsed"] = int(sum(v["collapsed"] for v in rep["per_criterion"].values()))
    from sklearn.metrics import roc_auc_score
    tags = np.array(a_tags)
    with np.errstate(all="ignore"):
        item = np.nanmean(Xanc, axis=1)
    anc = {"k_per_class": a.anchor_k, "n_anchor_rows_all_NA": int(np.isnan(Xanc).all(axis=1).sum())}
    for t in ("anchor_pos", "anchor_neg", "anchor_scram"):
        v = item[tags == t]
        anc[t] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
    pv, nv, sv = item[tags == "anchor_pos"], item[tags == "anchor_neg"], item[tags == "anchor_scram"]
    fin = lambda z: np.where(np.isfinite(z), z, -1.0)  # noqa: E731
    anc["pos_vs_neg_auc"] = float(roc_auc_score([1] * len(pv) + [0] * len(nv), fin(np.concatenate([pv, nv]))))
    anc["coherent_vs_scrambled_auc"] = float(roc_auc_score(
        [1] * (len(pv) + len(nv)) + [0] * len(sv), fin(np.concatenate([pv, nv, sv]))))
    anc["pass_scrambled"] = bool(anc["coherent_vs_scrambled_auc"] >= 0.70)
    rep["anchors"] = anc
    (out / "base_bank_scores.report.json").write_text(json.dumps(rep, indent=1))
    print("[base] ANCHORS " + json.dumps(anc), flush=True)
    print(f"[base] COLLAPSED {rep['n_collapsed']} NA {rep['overall_na_rate']:.3f}", flush=True)
    print("BASE_BANK_SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
