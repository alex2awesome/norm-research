#!/usr/bin/env python3
"""SAE-pilot stage D scoring (2026-09-02): score the 12 SAE-derived
candidate criteria (sae_verbalizations_cw.json) on all 7,008 cw stories with
the certified judge frame (Gemma-4-31b, SYS_CW + ctx from
rung2_score_bank_cw.py, 0/0.5/1/NA scale swapped for 0-10 to match the
verbalized instructions' scale).

Run on sk3, GPU 6 ONLY:
  export HOME=/lfs/skampere3/0/alexspan
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 GPU_MEM_UTIL=0.35 \
    $HOME/envs/gemma4/bin/python score_sae_criteria_cw.py
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import importlib.util
from pathlib import Path

import numpy as np

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
import multiprocessing as _mp  # noqa: E402

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
HERE = REPO / "methods/taste_decomposition/sae_pilot"
RUNG2 = REPO / "methods/taste_decomposition/rung2"
GEMMA4 = ("/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it/"
          "snapshots/3548789868c5356dbf307c98e6f609007b82b3eb")

SYS = (
    "You are an expert fiction editor performing a measurement task. You are given a "
    "writing prompt, ONE story written to that prompt, and ONE craft criterion. "
    "Decide how strongly the story, on the evidence of the supplied text alone, "
    "exhibits that criterion. Answer with EXACTLY ONE token:\n"
    "  an integer from 0 to 10, where 0 = not at all and 10 = to the fullest degree\n"
    "  NA = the supplied text gives no evidence bearing on the criterion\n"
    "Do not predict votes, popularity, labels, authorship, or dataset membership. "
    "Judge the criterion as literally described, not overall quality. "
    "Output only the token."
)
NUM = re.compile(r"\d+")
WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SEED = 20260902


def parse_tok(t):
    t = (t or "").strip()
    if t.lower().startswith("na") or "n/a" in t.lower():
        return np.nan
    m = NUM.search(t)
    if m:
        return float(min(max(int(m.group()), 0), 10))
    return np.nan


def scramble(texts, rng):
    words = WORD_RE.findall(" ".join(texts))
    rng.shuffle(words)
    return " ".join(words[:600])


def main():
    import pandas as pd

    def _mod(path, alias):
        spec = importlib.util.spec_from_file_location(alias, str(path))
        m = importlib.util.module_from_spec(spec)
        sys.modules[alias] = m
        spec.loader.exec_module(m)
        return m

    S = _mod(RUNG2 / "rung2_score_bank_cw.py", "r2score_sae")

    verbs = json.load(open(HERE / "sae_verbalizations_cw.json"))
    crits = [(j, v["name"], v["instruction"]) for j, v in verbs.items()
             if "instruction" in v]
    print(f"[sae-D] {len(crits)} criteria", flush=True)

    df = pd.read_csv(REPO / "methods/taste_decomposition/closure/cw_community/"
                            "cw_honest_population.csv")
    rows = list(df.itertuples())
    blocks = [f"CRITERION: {nm}\n{ins}" for _j, nm, ins in crits]

    from transformers import AutoTokenizer
    tokr = AutoTokenizer.from_pretrained(GEMMA4)

    def cut(t, n):
        ids = tokr.encode(str(t), add_special_tokens=False)
        return tokr.decode(ids[:n]) if len(ids) > n else str(t)

    # SYS+frame+block ~<=450 tokens; story<=3000 + prompt<=250 leaves margin
    convs = [[{"role": "user",
               "content": f"{SYS}\n\n{S.ctx(cut(r.prompt,250), cut(r.story,3000))}\n\n{b}"}]
             for r in rows for b in blocks]

    # anchor battery: coherent vs scrambled (quality-neutral health check)
    rng = random.Random(SEED)
    anchors = []
    texts = df["story"].astype(str).tolist()
    for _ in range(30):
        a = rng.choice(texts)
        anchors.append(("coherent", a))
        anchors.append(("scrambled", scramble([a], rng)))
    aconvs = [[{"role": "user",
                "content": f"{SYS}\n\nWRITING PROMPT:\n(withheld)\n\nSTORY:\n{cut(t,3000)}\n\n{b}"}]
              for _tag, t in anchors for b in blocks]

    from vllm import LLM, SamplingParams
    llm = LLM(model=GEMMA4, dtype="bfloat16",
              gpu_memory_utilization=float(os.environ.get("GPU_MEM_UTIL", "0.35")),
              max_model_len=4096, enable_prefix_caching=True,
              trust_remote_code=True, max_num_seqs=256,
              limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(temperature=0.0, max_tokens=6)

    def run(cs, tag):
        out = []
        CH = 27000
        for i in range(0, len(cs), CH):
            res = llm.chat(cs[i:i + CH], sp)
            out += [parse_tok(r.outputs[0].text) for r in res]
            print(f"  {tag} {min(i+CH,len(cs))}/{len(cs)}", flush=True)
        return np.array(out, dtype=float)

    k = len(blocks)
    X = run(convs, "main").reshape(len(rows), k)
    aX = run(aconvs, "anchors").reshape(len(anchors), k)

    tags = np.array([t for t, _ in anchors])
    from sklearn.metrics import roc_auc_score
    im = np.nanmean(aX, axis=1)
    cs_auc = float(roc_auc_score((tags == "coherent").astype(int), im))
    np.savez_compressed(HERE / "sae_criteria_scores_cw.npz",
                        X=X, ids=df["id"].astype(str).values,
                        crit_feat=np.array([j for j, _n, _i in crits], dtype=object),
                        crit_names=np.array([n for _j, n, _i in crits], dtype=object),
                        anchor_X=aX, anchor_tags=tags)
    rep = {"n_rows": len(rows), "n_criteria": k,
           "na_rate": float(np.isnan(X).mean()),
           "coherent_vs_scrambled_auc": cs_auc}
    (HERE / "sae_criteria_scores_cw.report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep), flush=True)
    print("SAE_SCORING_DONE", flush=True)


if __name__ == "__main__":
    main()
