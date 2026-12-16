#!/usr/bin/env python3
"""Corpus-wide Gemma-4-31B scoring of one round's 25 criteria for the REDDIT-JOKES
COMMUNITY cell, offline batch vLLM (the model is loaded once).

Same machinery as closure/score_round1_gemma.py: offline-batch `llm.chat` (never an
HTTP server), temperature 0, single-token 0-10 / NA readout, 5,000-char truncation,
prefix caching on, per-criterion collapse check, blinded anchor battery in the SAME
batch.  Two freeze changes from the pilot:
  * anchors K >= 50 per class (pilot used 12);
  * the item noun and the judge persona are per-cell.

Run on sk3, one GPU, via gpu_stack_runner.sh (see launch_score.sh):
  ./gpu_stack_runner.sh jokes_community_r1 <log> 100000 $HOME/envs/gemma4/bin/python \
      score_gemma_maps.py --jobs jokes_community_r1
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
# ROB-1e (2026-09-10): judge snapshot overridable by env for the judge-family sweep;
# the default is the arm-of-record Gemma-4-31B revision, byte-identical to before.
GEMMA4 = os.environ.get(
    "GEMMA4_PATH",
    "/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/"
    "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

PERSONA = {
    # matched to the A bank's own system prompt
    # (datasets/va_gemma_banks/score_scaleupC_banks.py::SYS_JOKES)
    "jokes_community": ("an expert comedy writer performing a measurement task", "JOKE"),
}

# ITEM VIEW MATCHED TO THE INCOMING BANK.  The A bank showed the judge exactly
# `JOKE:\n"<text>"` with NO truncation (score_scaleupC_banks.build_jokes_community::ctx);
# the corpus max is 3,508 characters, so nothing is ever cut on this cell.  Mined criteria
# are scored on the IDENTICAL view so a round's criteria and the bank's criteria are
# answering about the same document.  The bank scale is {1.0, .5, .0, NA} and the mined
# scale is 0-10 (programme standard for mined criteria); the aggregator is scale-free, and
# the two are never averaged into one column.
TRUNC_SRC = 8000
TRUNC_MARK = "\n\n[... DETERMINISTIC MIDDLE OMISSION ...]\n\n"


def bank_trunc(s):
    """Identity on this corpus (max 3,508 chars); the guard exists only so a future
    population change cannot silently overflow the context."""
    s = (s or "").strip()
    return s if len(s) <= TRUNC_SRC else s[:5000] + TRUNC_MARK + s[-2000:]


def item_block(noun, text):
    """The bank's exact framing: JOKE:\n"<text>" ."""
    return f'{noun}:\n"{bank_trunc(text)}"'


NUM = re.compile(r"\d+")

# Context: jokes are short (median 77 chars, p95 604, max 3,508), so the default 4,096
# token window is ample; the math.SE 8192 override is not needed here.
K_ANCHOR = 50
SEED = 20260806
MAXCHARS = 5000


def sys_prompt(persona, noun):
    return (f"You are {persona}. You are given one {noun} and ONE criterion. Decide how "
            f"strongly the {noun.lower()}, on its own evidence, exhibits that criterion. "
            "Answer with EXACTLY ONE token:\n"
            "  an integer from 0 to 10, where 0 = not at all and 10 = to the fullest degree\n"
            f"  NA = the {noun.lower()} gives no evidence bearing on this criterion\n"
            "Judge the criterion as literally described, not whether the item is good "
            "overall. Output only the token.")


def parse_tok(t):
    t = (t or "").strip()
    low = t.lower()
    if low.startswith("na") or "n/a" in low:
        return np.nan
    m = NUM.search(t)
    if not m:
        return np.nan
    v = float(m.group(0))
    return v if 0.0 <= v <= 10.0 else np.nan


def scramble(texts, rng):
    words = " ".join(texts).split()
    rng.shuffle(words)
    return " ".join(words[:220])


def build_job(tag, only_routed=False):
    cell = tag.rsplit("_r", 1)[0]
    persona, noun = PERSONA[cell]
    sel = json.loads((HERE / f"{tag}_species.json").read_text())["selected"]
    if only_routed:
        # ROB-1e: score only the criteria the audited routing put on Track A (the
        # articulated bank); Track-B nuisance channels are not part of the bank.
        routing = json.loads((HERE / f"{tag}_routing_final.json").read_text())
        keep = {c["blind_id"] for c in routing["final"] if c.get("final_route") == "A"}
        n0 = len(sel)
        sel = [c for c in sel if c["blind_id"] in keep]
        print(f"[maps] {tag}: --only-routed keeps {len(sel)} A-routed of {n0}", flush=True)
    crits = [{"id": c["blind_id"], "name": c["name"], "instruction": c["instruction"]}
             for c in sel]
    rows = []
    with open(HERE / f"{cell}_population.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return dict(tag=tag, cell=cell, persona=persona, noun=noun, crits=crits, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    # 2026-08-22 r6 squeeze knobs: the activation-profile pass at max_num_seqs=256 /
    # default max_num_batched_tokens costs ~15.8 GiB on a stacked card (KV went -5.18 GiB
    # at frac .40, jokes_community_r6_gemma.log); shrinking the profile is how the model
    # fits leftover headroom. Defaults preserve the r1-r5 behaviour exactly.
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    # ROB-1e (2026-09-10) knobs; defaults preserve the record behaviour exactly.
    #   --out-dir : where <tag>_scores.npz / _score_report.json are written (inputs --
    #               species + population -- are always read from the closure dir).
    #   --chunk   : >0 scores in chunks of that many prompts with per-chunk .npy
    #               checkpoints under <out-dir>/<tag>_scores_parts (resume, never rescore).
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--only-routed", action="store_true",
                    help="score only the A-routed criteria of each round (<tag>_routing_final.json)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams

    OUT = Path(a.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.jobs.split(","):
        t = t.strip()
        if not (HERE / f"{t}_species.json").exists():
            print(f"[maps] {t}: no species file yet, SKIPPING (rerun later)", flush=True)
            continue
        if (OUT / f"{t}_scores.npz").exists():
            print(f"[maps] {t}: already scored, skipping", flush=True)
            continue
        try:
            jobs.append(build_job(t, a.only_routed))
        except Exception as e:  # noqa: BLE001
            print(f"[maps] {t}: build_job failed ({type(e).__name__}: {e}), SKIPPING", flush=True)
    if not jobs:
        print("ALL_SCORE_DONE (nothing to do)", flush=True)
        return
    total = sum(len(j["rows"]) * len(j["crits"]) for j in jobs)
    print(f"[maps] {len(jobs)} jobs, {total} population prompts", flush=True)

    kw = {}
    if a.max_num_batched_tokens:
        kw["max_num_batched_tokens"] = a.max_num_batched_tokens
    if os.environ.get("EAGER") == "1":   # ROB-1e: Mistral-7B needs eager mode on vLLM 0.23
        kw["enforce_eager"] = True
    print(f"[maps] judge={GEMMA4}", flush=True)
    llm = LLM(model=GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_model_len, enable_prefix_caching=True,
              trust_remote_code=True,
              max_num_seqs=a.max_num_seqs, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    for j in jobs:
        tag, crits, rows = j["tag"], j["crits"], j["rows"]
        if (OUT / f"{tag}_scores.npz").exists():
            print(f"[{tag}] already scored, skip", flush=True)
            continue
        SYS = sys_prompt(j["persona"], j["noun"])
        blocks = [f"CRITERION: {c['name']}\nINSTRUCTION: {c['instruction']}\n\n"
                  "Answer with one token:" for c in crits]
        cids = [c["id"] for c in crits]
        texts = [r["text"] for r in rows]

        rng = random.Random(SEED)
        pos = [r["text"] for r in rows if str(r["judgement"]) == "1"]
        neg = [r["text"] for r in rows if str(r["judgement"]) == "0"]
        a_texts, a_tags = [], []
        for _ in range(K_ANCHOR):
            p, n = rng.choice(pos), rng.choice(neg)
            a_texts += [p, n, scramble([p, n], rng)]
            a_tags += ["anchor_pos", "anchor_neg", "anchor_scram"]

        all_texts = texts + a_texts
        convs = []
        for t in all_texts:
            f = item_block(j["noun"], t)
            for b in blocks:
                convs.append([{"role": "user",
                               "content": f"{SYS}\n\n{f}\n\n{b}"}])
        print(f"[{tag}] {len(rows)} rows + {len(a_texts)} anchors x {len(crits)} crit "
              f"= {len(convs)} prompts", flush=True)
        if a.chunk > 0:
            parts = OUT / f"{tag}_scores_parts"
            parts.mkdir(parents=True, exist_ok=True)
            vals = []
            for s in range(0, len(convs), a.chunk):
                f = parts / f"main_{s}.npy"
                if f.exists():
                    vals.append(np.load(f))
                    print(f"[{tag}] {min(s + a.chunk, len(convs))}/{len(convs)} (cached)",
                          flush=True)
                    continue
                outs = llm.chat(convs[s:s + a.chunk], sp)
                v = np.array([parse_tok(o.outputs[0].text) for o in outs], dtype=float)
                np.save(f, v)
                vals.append(v)
                print(f"[{tag}] {min(s + a.chunk, len(convs))}/{len(convs)}", flush=True)
            X = np.concatenate(vals).reshape(len(all_texts), len(crits))
        else:
            outs = llm.chat(convs, sp)
            raw = [o.outputs[0].text for o in outs]
            X = np.array([parse_tok(t) for t in raw], dtype=float).reshape(
                len(all_texts), len(crits))
        Xpop, Xanc = X[:len(texts)], X[len(texts):]
        np.savez_compressed(
            OUT / f"{tag}_scores.npz", X=Xpop,
            crit_ids=np.array(cids, dtype=object),
            crit_names=np.array([c["name"] for c in crits], dtype=object),
            i=np.array([int(r["i"]) for r in rows]),
            row_id=np.array([r["id"] for r in rows], dtype=object),
            Xanchor=Xanc, anchor_tags=np.array(a_tags, dtype=object), scale="0-10")

        rep = {"tag": tag, "n_rows": len(texts), "n_criteria": len(crits),
               "per_criterion": {}}
        for k, cid in enumerate(cids):
            col = Xpop[:, k]
            ok = col[~np.isnan(col)]
            vals, counts = (np.unique(ok, return_counts=True) if len(ok)
                            else (np.array([]), np.array([])))
            rep["per_criterion"][cid] = {
                "name": crits[k]["name"], "na_rate": float(np.isnan(col).mean()),
                "mean": float(np.mean(ok)) if len(ok) else None,
                "std": float(np.std(ok)) if len(ok) else None,
                "n_distinct": int(len(vals)),
                "modal_frac": float(counts.max() / len(ok)) if len(ok) else None,
                "value_counts": {str(v): int(c) for v, c in zip(vals, counts)},
                "collapsed": bool(len(ok) == 0 or len(vals) <= 1
                                  or counts.max() / len(ok) > 0.98)}
        from sklearn.metrics import roc_auc_score
        tags = np.array(a_tags)
        item = np.nanmean(Xanc, axis=1)
        anc = {"k_per_class": K_ANCHOR}
        for t in ("anchor_pos", "anchor_neg", "anchor_scram"):
            v = item[tags == t]
            anc[t] = {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1))}
        pv, nv, sv = (item[tags == "anchor_pos"], item[tags == "anchor_neg"],
                      item[tags == "anchor_scram"])
        try:
            anc["pos_vs_neg_auc"] = float(roc_auc_score(
                [1] * len(pv) + [0] * len(nv), np.concatenate([pv, nv])))
            anc["coherent_vs_scrambled_auc"] = float(roc_auc_score(
                [1] * (len(pv) + len(nv)) + [0] * len(sv), np.concatenate([pv, nv, sv])))
            anc["pass_scrambled"] = bool(anc["coherent_vs_scrambled_auc"] >= 0.70)
        except ValueError as e:
            # ROB-1e: a weaker judge can leave an anchor row NA on every criterion
            # (item mean NaN). Scores are already saved above; record, do not crash.
            anc["error"] = f"{type(e).__name__}: {e}"
            anc["n_anchor_rows_all_NA"] = int(np.isnan(Xanc).all(axis=1).sum())
            anc["pass_scrambled"] = None
        rep["anchors"] = anc
        rep["n_collapsed"] = int(sum(v["collapsed"] for v in rep["per_criterion"].values()))
        rep["overall_na_rate"] = float(np.isnan(Xpop).mean())
        # INTERRUPTED-GENERATION GATE (added 2026-08-08).  A row that is NA on EVERY
        # criterion is not a judging outcome, it is a request that never generated --
        # the signature of an engine that died mid-batch.  The collapse gate is
        # per-criterion and cannot see it.
        rep["n_rows_all_NA"] = int(np.isnan(Xpop).all(axis=1).sum())
        rep["rows_all_NA_rate"] = float(np.isnan(Xpop).all(axis=1).mean())
        rep["anchor_rows_all_NA"] = int(np.isnan(Xanc).all(axis=1).sum())
        rep["INTERRUPTED_GENERATION_SUSPECTED"] = bool(
            rep["rows_all_NA_rate"] > 0.02 or rep["anchor_rows_all_NA"] > 0)
        if rep["INTERRUPTED_GENERATION_SUSPECTED"]:
            print(f"[{tag}] !! INTERRUPTED GENERATION SUSPECTED: "
                  f"{rep['n_rows_all_NA']} population rows and "
                  f"{rep['anchor_rows_all_NA']} anchor rows are NA on every criterion",
                  flush=True)
        (OUT / f"{tag}_score_report.json").write_text(json.dumps(rep, indent=2))
        print(f"[{tag}] ANCHORS " + json.dumps(anc), flush=True)
        print(f"[{tag}] COLLAPSED {rep['n_collapsed']} NA {rep['overall_na_rate']:.3f}",
              flush=True)
        print(f"SCORE_DONE {tag}", flush=True)
    print("ALL_SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
