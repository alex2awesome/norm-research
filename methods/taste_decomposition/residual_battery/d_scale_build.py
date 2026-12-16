#!/usr/bin/env python3
"""Experiment D SCALE-UP, build step (2026-09-24: the
description experiment scaled up).

Writes outputs/residual_battery/dscale_cw/
  train_all.csv   every dense-train candidate story (whole prompt groups, the pilot's shuffle
                  order and ids, so the first 6,000 rows ARE the pilot's train rows and
                  6k / 24k / all are nested prefixes); columns id, split, prompt_id, prompt,
                  story, text, judgement, cum
  E.csv           the pilot's 7,008 eval/test rows, copied verbatim (same ids, so the pilot's
                  desc_60.jsonl covers them)
  manifest.json

Runs on sk3 (corpus lives there). CPU.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pandas as pd

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))
CW = REPO / "datasets" / "creative-writing"
CL = REPO / "methods" / "taste_decomposition" / "closure" / "cw_community"
PILOT = REPO / "outputs" / "residual_battery" / "dpilot_cw"
OUT = REPO / "outputs" / "residual_battery" / "dscale_cw"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260919          # the pilot's seed: same shuffle, same ids
SUBSETS = (6000, 24000)  # plus "all"


def split_text(t):
    t = str(t)
    if "\n\nSTORY:" in t:
        p, s = t.split("\n\nSTORY:", 1)
        return p.replace("PROMPT:", "", 1).strip(), s.strip()
    return "", t.strip()


def main():
    pilot = pd.read_csv(PILOT / "rows.csv")
    E = pilot[pilot.split.isin(["eval", "test"])].copy()
    ptrain = pilot[pilot.split == "train"]
    ps = pd.read_csv(CL / "cw_promptid_dense_split.csv")
    scol = "dense_split" if "dense_split" in ps.columns else [c for c in ps.columns if "split" in c][0]
    train_pids = set(ps.loc[ps[scol] == "train", "prompt_id"].astype(str)) - set(E.prompt_id.astype(str))
    corpus = pd.read_csv(CW / "writingprompts_modeling_clean.csv.gz")
    corpus["prompt_id"] = corpus.prompt_id.astype(str)
    cand = corpus[corpus.prompt_id.isin(train_pids)]
    print(f"candidate rows {len(cand)} over {cand.prompt_id.nunique()} prompts (pos {cand.judgement.mean():.3f})", flush=True)
    rng = random.Random(SEED)
    pids = sorted(cand.prompt_id.unique()); rng.shuffle(pids)
    by = cand.groupby("prompt_id")
    rows = []
    for pid in pids:
        g = by.get_group(pid)
        for r in g.itertuples():
            p, s = split_text(r.text)
            rows.append(dict(id=f"tr_{pid}_{len(rows):06d}", split="train", prompt_id=pid, prompt=p, story=s,
                             text=r.text, judgement=int(r.judgement)))
    tr = pd.DataFrame(rows); tr["cum"] = range(1, len(tr) + 1)
    # nesting check: the pilot's 6,000 train ids must be the prefix of this order
    head = tr.head(len(ptrain))
    same_ids = set(head.id) == set(ptrain.id)
    print(f"pilot prefix check: {len(ptrain)} pilot rows, prefix ids identical = {same_ids}", flush=True)
    if not same_ids:
        overlap = len(set(head.id) & set(ptrain.id))
        print(f"  WARNING: only {overlap} ids overlap; subsets will not be nested on the pilot", flush=True)
    tr.to_csv(OUT / "train_all.csv", index=False)
    E.to_csv(OUT / "E.csv", index=False)
    man = {"n_train_all": int(len(tr)), "n_train_prompts": int(tr.prompt_id.nunique()),
           "train_pos_rate": float(tr.judgement.mean()), "subsets": list(SUBSETS) + ["all"],
           "pilot_prefix_identical": bool(same_ids), "n_pilot_train": int(len(ptrain)),
           "n_eval": int((E.split == "eval").sum()), "n_test": int((E.split == "test").sum()),
           "seed": SEED, "source_train": "writingprompts_modeling_clean.csv.gz restricted to dense-train prompt ids (cw_promptid_dense_split.csv)",
           "source_E": "dpilot_cw/rows.csv eval/test rows (verbatim)"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1)); print(json.dumps(man), flush=True)


if __name__ == "__main__":
    main()
