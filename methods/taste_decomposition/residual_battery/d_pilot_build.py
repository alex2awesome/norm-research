#!/usr/bin/env python3
"""Experiment D PILOT, data step (prereg §8; 2026-09-19: D run as a pilot).
Cell: cw_community (story upvotes) — the item (prompt + ~600-word story) is long enough that a
fixed-length description is a real bottleneck.

Builds outputs/residual_battery/dpilot_cw/rows.csv with columns
  id, split (train|eval|test), prompt_id, prompt, story, text, judgement
  train = 6,000 rows sampled by WHOLE PROMPT GROUPS from the dense model's own train prompts
          (closure/cw_community/cw_promptid_dense_split.csv), disjoint from the E prompts;
  eval/test = the 7,008 honest E rows (cw_population_with_splits.csv, dense_split eval/test),
          the rows every other experiment measures on (eval-select / test-report protocol).
Both arms of the pilot (raw text vs description) train on the SAME 6,000 rows, so the contrast
is at matched training size; the record T (full data, .792 on E) is quoted only as context.
Runs on sk3 (corpus lives there).  CPU.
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
OUT = REPO / "outputs" / "residual_battery" / "dpilot_cw"
OUT.mkdir(parents=True, exist_ok=True)
N_TRAIN = 6000
SEED = 20260919


def split_text(t):
    t = str(t)
    if "\n\nSTORY:" in t:
        p, s = t.split("\n\nSTORY:", 1)
        return p.replace("PROMPT:", "", 1).strip(), s.strip()
    return "", t.strip()


def main():
    pop = pd.read_csv(CL / "cw_population_with_splits.csv")
    E = pop[pop.dense_split.isin(["eval", "test"])].copy()
    assert len(E) == 7008, f"E rows {len(E)} != 7008"
    ps = pd.read_csv(CL / "cw_promptid_dense_split.csv")
    scol = "dense_split" if "dense_split" in ps.columns else [c for c in ps.columns if "split" in c][0]
    train_pids = set(ps.loc[ps[scol] == "train", "prompt_id"].astype(str)) - set(E.prompt_id.astype(str))
    corpus = pd.read_csv(CW / "writingprompts_modeling_clean.csv.gz")
    corpus["prompt_id"] = corpus.prompt_id.astype(str)
    cand = corpus[corpus.prompt_id.isin(train_pids)]
    print(f"train candidate rows {len(cand)} over {cand.prompt_id.nunique()} prompts (pos {cand.judgement.mean():.3f})", flush=True)
    rng = random.Random(SEED)
    pids = sorted(cand.prompt_id.unique()); rng.shuffle(pids)
    by = cand.groupby("prompt_id")
    rows, n = [], 0
    for pid in pids:
        g = by.get_group(pid)
        for r in g.itertuples():
            p, s = split_text(r.text)
            rows.append(dict(id=f"tr_{pid}_{len(rows):06d}", split="train", prompt_id=pid, prompt=p, story=s, text=r.text, judgement=int(r.judgement)))
        n += len(g)
        if n >= N_TRAIN:
            break
    tr = pd.DataFrame(rows)
    Erows = pd.DataFrame(dict(id=E.id.astype(str), split=E.dense_split, prompt_id=E.prompt_id.astype(str), prompt=E.prompt, story=E.story,
                              text=E.text, judgement=E.judgement.astype(int)))
    allr = pd.concat([tr, Erows], ignore_index=True)
    allr.to_csv(OUT / "rows.csv", index=False)
    man = {"n_train": int(len(tr)), "n_train_prompts": int(tr.prompt_id.nunique()), "train_pos_rate": float(tr.judgement.mean()),
           "n_eval": int((Erows.split == "eval").sum()), "n_test": int((Erows.split == "test").sum()),
           "story_chars_median": float(allr.story.str.len().median()), "story_words_median": float(allr.story.str.split().str.len().median()),
           "seed": SEED, "source_train": "writingprompts_modeling_clean.csv.gz restricted to dense-train prompt ids (cw_promptid_dense_split.csv)",
           "source_E": "closure/cw_community/cw_population_with_splits.csv dense_split in {eval,test}"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man), flush=True)
    print("DPILOT_BUILD_DONE", flush=True)


if __name__ == "__main__":
    main()
