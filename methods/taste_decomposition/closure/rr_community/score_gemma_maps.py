#!/usr/bin/env python3
"""Corpus-wide Gemma-4-31B scoring of one round's criteria for the ROYALROAD COMMUNITY
cell, offline batch vLLM (the model is loaded once).

Same machinery as jokes_community/score_gemma_maps.py: offline-batch `llm.chat` (never
an HTTP server), temperature 0, single-token 0-10 / NA readout, prefix caching on,
per-criterion collapse check, blinded anchor battery in the SAME batch.

NOT RUN BY THIS ADAPTER PASS. Round 0 mines no criteria and calls no LLM; this file is
written now, unrun, so round 1 can be dispatched later without a second adaptation pass.

Run on sk2, one GPU, via gpu_lane_runner.sh (see launch_score_sk2.sh):
  ./gpu_lane_runner.sh rr_community_r1 <log> 4 100000 $HOME/envs/gemma4/bin/python \
      score_gemma_maps.py --jobs rr_community_r1 --max-model-len 8192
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
# NOTE: rr_community's own A bank was judged on sk2 (score_rr_unified_banks.py), not
# sk3, so the default snapshot path here points at sk2's shared cache, not sk3's.
GEMMA4 = os.environ.get(
    "GEMMA4_PATH",
    "/lfs/skampere2/0/shared_hf_cache/models--google--gemma-4-31b-it/"
    "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

PERSONA = {
    # NOT a byte-match to the A bank's own system prompt (see item_block below for the
    # part that IS byte-matched); this is the generic sys_prompt() wrapper's persona/
    # noun pair for the MINED criteria, worded close to the bank's own persona
    # (datasets/va_gemma_banks/score_rr_unified_banks.py::SYS_RR_COMMUNITY = "You are
    # an expert fiction editor performing a measurement task").
    "rr_community": ("an expert editor of serialised fiction performing a measurement task", "STORY"),
}

# ITEM VIEW MATCHED TO THE INCOMING BANK, BYTE-FOR-BYTE.  The A bank shows the judge
# exactly (score_rr_unified_banks.py::build_rr_community.ctx):
#     f'FICTION DESCRIPTION (author blurb for a serialised web novel):\n"{r["text"]}"'
# with `text` pre-sliced to `str(r["text"])[:6000]` and NO deterministic-middle-omission
# marker (unlike rr_magazine's chapter-text builder). The corpus max is 5,628 characters,
# so nothing is ever actually cut on this cell. Mined criteria are scored on the
# IDENTICAL view so a round's criteria and the bank's criteria are answering about the
# same document. The bank scale is {1.0, .5, .0, NA} and the mined scale is 0-10
# (programme standard for mined criteria); the aggregator is scale-free, and the two are
# never averaged into one column.
TRUNC_SRC = 6000


def bank_trunc(s):
    """Byte-for-byte match to score_rr_unified_banks.py::build_rr_community: a plain
    slice to 6,000 characters, no deterministic-middle-omission marker."""
    return (s or "").strip()[:TRUNC_SRC]


def item_block(noun, text):
    """The bank's exact framing (score_rr_unified_banks.py::build_rr_community.ctx):
    FICTION DESCRIPTION (author blurb for a serialised web novel):\\n"<text>" .
    `noun` is accepted for signature parity with the other cells' score_gemma_maps.py
    but is NOT used here -- the bank's own fixed header string is used verbatim instead,
    because this cell's item is a blurb, not a "STORY" in the generic sense the sys
    prompt's persona/noun pair uses (see PERSONA note above)."""
    return f'FICTION DESCRIPTION (author blurb for a serialised web novel):\n"{bank_trunc(text)}"'


NUM = re.compile(r"\d+")

K_ANCHOR = 50
SEED = 20260822
MAXCHARS = 6000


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
    # LONGER than jokes_community's 4,096 default: rr_community blurbs run up to 5,628
    # characters (vs jokes' 3,508), and the sys prompt + criterion block add overhead on
    # top of that, so the window is raised to 8,192 (task requirement, recorded here).
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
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
    if os.environ.get("EAGER") == "1":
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
            anc["error"] = f"{type(e).__name__}: {e}"
            anc["n_anchor_rows_all_NA"] = int(np.isnan(Xanc).all(axis=1).sum())
            anc["pass_scrambled"] = None
        rep["anchors"] = anc
        rep["n_collapsed"] = int(sum(v["collapsed"] for v in rep["per_criterion"].values()))
        rep["overall_na_rate"] = float(np.isnan(Xpop).mean())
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
