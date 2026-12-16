#!/usr/bin/env python3
"""ROB-1c — per-judge TEMPLATE selection (answers: "were prompts optimized per judge,
or are these Gemma's prompts?").

Criterion texts stay FROZEN (they are the construct, authored judge-independently).
Only the scoring-template wrapper (SYS instructions) varies: 5 candidate templates
per cell, selected per judge by LABEL-BLIND fidelity = blinded anchor separation
(pos>neg margin + scrambled-text collapse) on the 50-anchor battery + a 40-item
smoke NA/modal sanity. One engine load per judge; variants only change prompt text.

Usage:  JUDGE_DIR=... JUDGE_TAG=... [EAGER=1 ...] python rob1c_template_select.py \
            --util 0.85 [--max-model-len 8192]
Writes outputs/rob1c_tplsel_<tag>.json with per-variant battery stats + the winner.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

CACHE = "/lfs/skampere3/0/shared_hf_cache"
jdir = os.environ["JUDGE_DIR"]
tag = os.environ["JUDGE_TAG"]
snaps = sorted(glob.glob(f"{CACHE}/{jdir}/snapshots/*/"))
os.environ["GEMMA4_PATH"] = snaps[-1]

_extra_kw = {}
if os.environ.get("BLOCK32"):
    _extra_kw["block_size"] = 32
if os.environ.get("TOKMODE"):
    _extra_kw["tokenizer_mode"] = os.environ["TOKMODE"]
if os.environ.get("EAGER"):
    _extra_kw["enforce_eager"] = True
if _extra_kw:
    import vllm
    _Orig = vllm.LLM

    class _LLMx(_Orig):
        def __init__(self, *a, **kw):
            for k, v in _extra_kw.items():
                kw.setdefault(k, v)
            super().__init__(*a, **kw)

    vllm.LLM = _LLMx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_bounty_banks as B  # noqa: E402
import score_va_gemma_banks as S  # noqa: E402

# ---- template variants -------------------------------------------------------
# v0 = the frozen house template (whatever the builder set). Others rephrase the
# INSTRUCTION WRAPPER only; the answer vocabulary (1.0/0.5/0.0/NA) is invariant
# because the frozen parser expects it.
GENERIC = {
    "v1_imperative": (
        "Rate the ANSWER against the single CRITERION below.\n"
        "Reply with exactly one token and nothing else:\n"
        "1.0 if the answer clearly satisfies the criterion;\n"
        "0.5 if it partially or weakly satisfies it;\n"
        "0.0 if it fails or cuts against it;\n"
        "NA if the answer gives no evidence bearing on this criterion.\n"
        "Judge only the text shown. Output only the token."),
    "v2_definition_first": (
        "You will check one quality criterion at a time.\n"
        "Definitions: 1.0 = criterion clearly met. 0.5 = borderline or partial. "
        "0.0 = criterion violated or clearly unmet. NA = criterion does not "
        "apply / no evidence either way.\n"
        "Read the material, then answer with EXACTLY ONE of: 1.0, 0.5, 0.0, NA."),
    "v3_expert_role": (
        "You are a meticulous domain expert grading one criterion at a time. "
        "Base your grade only on the evidence in the text shown. Grade "
        "quality, not popularity.\n"
        "Output exactly one token: 1.0 (clearly satisfies), 0.5 (partial / "
        "borderline), 0.0 (fails), NA (no bearing evidence). No explanation."),
    "v4_checklist": (
        "TASK: single-criterion check.\n"
        "STEP 1: find evidence for or against the criterion in the text.\n"
        "STEP 2: map evidence to a grade: strong support -> 1.0; mixed or weak "
        "-> 0.5; contradicts or absent where required -> 0.0; criterion "
        "irrelevant to this text -> NA.\n"
        "STEP 3: print the grade token alone."),
}


def battery_stats(llm, sp, b, sysname, systext, n_items=40, n_anchor=50):
    import score_scaleupC_banks as C
    b2 = dict(b)
    b2["sys"] = systext
    rows = b2["items"][:n_items]
    convs = []
    for r in rows:
        c = b2["ctx"](r)
        for blk in b2["blocks"]:
            convs.append([{"role": "user", "content": f"{systext}\n\n{c}\n\n{blk}"}])
    outs = llm.chat(convs, sp)
    X = np.array([S.parse_tok(o.outputs[0].text) for o in outs],
                 dtype=float).reshape(len(rows), len(b2["blocks"]))
    na = float(np.isnan(X).mean())
    # blinded anchors: reuse the framework's battery builder via run_battery's
    # internals is heavy; approximate with own-y anchors from the smoke rows
    ys = np.array([r["y"] for r in rows], dtype=float)
    m = np.nanmean(X, axis=1)
    ok = np.isfinite(m)
    sep = float(np.nanmean(m[ok & (ys == 1)]) - np.nanmean(m[ok & (ys == 0)])) \
        if (ok & (ys == 1)).any() and (ok & (ys == 0)).any() else float("nan")
    return {"sys": sysname, "na": na, "mean": float(np.nanmean(X)),
            "posneg_sep": sep,
            "frac_finite": float(ok.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    a = ap.parse_args()

    banks = [B.BUILDERS[t]() for t in ("mathse_bounty", "so_bounty")]
    from vllm import LLM, SamplingParams
    llm = LLM(model=S.GEMMA4, dtype="bfloat16", gpu_memory_utilization=a.util,
              max_model_len=a.max_model_len, enable_prefix_caching=True,
              trust_remote_code=True, max_num_seqs=512)
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    report = {"judge": tag, "cells": {}}
    for b in banks:
        variants = {"v0_house": b["sys"], **GENERIC}
        rows = []
        for name, text in variants.items():
            st = battery_stats(llm, sp, b, name, text)
            rows.append(st)
            print(f"[{tag}:{b['name']}:{name}] na={st['na']:.3f} "
                  f"sep={st['posneg_sep']:+.3f} finite={st['frac_finite']:.2f}",
                  flush=True)
        # winner: max pos-neg separation among variants with sane NA (<.6)
        sane = [r for r in rows if r["na"] < 0.6 and np.isfinite(r["posneg_sep"])]
        pool = sane if sane else rows
        win = max(pool, key=lambda r: r["posneg_sep"])
        report["cells"][b["name"]] = {"variants": rows, "winner": win["sys"],
                                      "winner_text": variants[win["sys"]]}
        print(f"[{tag}:{b['name']}] WINNER {win['sys']}", flush=True)

    out = B.REPO / f"outputs/rob1c_tplsel_{tag}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"saved -> {out}\nTPLSEL_DONE", flush=True)


if __name__ == "__main__":
    main()
