#!/usr/bin/env python3
"""Training-cause experiment (G4), step 2 (laptop, after tag tr1 is scored and selected): preference pairs with three labels (2026-11-20).

Drafts: Tulu 3 8B after supervised tuning, plain chat, six per prompt (source tulu8b_sft__tr). Pairs: every pair of two drafts of one prompt
among prompts 51 to 150 (pool positions 50 to 149; prompts 1 to 50 are kept for evaluation), with two different, non-empty texts and
different scores on both scorers. The SAME pairs get three labels:
  crit    the draft with the higher criteria-model score is preferred
  full    the draft with the higher full-model score is preferred
  random  a hash coin decides
Pairs on which the two scorers agree are identical in crit and full; the two copies differ only through the disagreement pairs.
10% of prompts (by hash) are held out for the trainer's own check (preference accuracy on unseen pairs).
  python3 train_build_pairs_20261120.py  ->  train/pairs_{crit,full,random}.jsonl  (prompt messages, chosen, rejected, task, split, agree)
"""
import collections, csv, hashlib, json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); os.chdir(HERE)
import numpy as np  # noqa: E402
import gen_spec as G  # noqa: E402
import sizes_readout_lib as L  # noqa: E402
csv.field_size_limit(10 ** 9); h = lambda s: hashlib.sha256(s.encode()).hexdigest(); SRC = "tulu8b_sft__tr"; OUT = HERE / "train"; OUT.mkdir(exist_ok=True)
TASKS = {"so_accepted": "so", "mathse_bounty": "mathse_bounty", "bbc_mostread": "bbc"}
files = {lab: open(OUT / f"pairs_{lab}.jsonl", "w") for lab in ("crit", "full", "random")}; stats = {}
for t, ps in TASKS.items():
    d = L.load(t, tags=("tr1",)); pools = G.load_pools(ps); pos = {p["pool_id"]: k for k, p in enumerate(pools)}; byid = {p["pool_id"]: p for p in pools}
    text = {r["cand_id"]: r["text"].strip() for r in csv.DictReader(open(HERE / f"candidates_{ps}_{SRC}.csv"))}
    m = d["fam"] == SRC; ids, pid, A, D = d["ids"][m], d["pid"][m], d["A"][m], d["D"][m]; n = collections.Counter()
    for p in np.unique(pid):
        if pos.get(p, 0) < 50: continue
        q = [k for k in np.flatnonzero(pid == p) if text.get(str(ids[k]))]
        split = "eval" if int(h(f"g4|{t}|{p}")[:8], 16) % 10 == 0 else "train"
        msgs = [{"role": "system", "content": G.cond(ps, "plain")[0]}, {"role": "user", "content": G.user_msg(ps, byid[p])}]
        for x in range(len(q)):
            for y in range(x + 1, len(q)):
                i, j = q[x], q[y]; ti, tj = text[str(ids[i])], text[str(ids[j])]
                if ti == tj or A[i] == A[j] or D[i] == D[j]: n["dropped (equal text or score)"] += 1; continue
                ci = A[i] > A[j]; fi = D[i] > D[j]; ri = int(h(f"g4|coin|{ids[i]}|{ids[j]}")[:8], 16) % 2 == 0; agree = ci == fi; n["pairs"] += 1; n["agree"] += agree; n[split] += 1
                for lab, first in (("crit", ci), ("full", fi), ("random", ri)):
                    c, r = (ti, tj) if first else (tj, ti)
                    files[lab].write(json.dumps(dict(prompt=msgs, chosen=[{"role": "assistant", "content": c}], rejected=[{"role": "assistant", "content": r}], task=t, split=split, agree=bool(agree),
                                                     pair_id=f"{ids[i]}|{ids[j]}"), ensure_ascii=False) + "\n")
    stats[t] = {k: int(v) for k, v in n.items()}; print("%-14s pairs %5d (train %d, eval %d), scorers agree on %.2f, %s" % (t, n["pairs"], n["train"], n["eval"], n["agree"] / max(n["pairs"], 1), {k: v for k, v in n.items() if k.startswith("dropped")}))
for f in files.values(): f.close()
json.dump(stats, open(OUT / "pairs_stats.json", "w"), indent=1)
