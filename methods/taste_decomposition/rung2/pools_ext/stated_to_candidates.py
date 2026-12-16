#!/usr/bin/env python3
"""Stated-criteria experiment: closed-model outputs -> candidates_<poolset>_<family>__sc.csv (layout of closed_to_candidates.py).
  python3 stated_to_candidates.py sonnet55 gptluna   (reads stated_criteria/out/stated_out_<poolset>__<condition>__<family>.jsonl)"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gen_spec as G, tasks2 as T2, stated_spec as SS
for fam in sys.argv[1:]:
    for ps in SS.POOLSETS:
        keep = [p["pool_id"] for p in G.load_pools(ps)[:50]]; order = {p: i for i, p in enumerate(keep)}; fix = T2.latex_repair if ps in T2.LATEX_SETS else (lambda t: t); rows = {}
        for ci, (c, _) in enumerate(SS.conds(ps)):
            f = HERE / "stated_criteria" / "out" / f"stated_out_{ps}__{c}__{fam}.jsonl"
            for l in (open(f) if f.exists() else []):
                if not l.strip(): continue
                j = json.loads(l); pool, cond = j["id"].split("_codex_")
                if pool in order and cond == c and j["output"].strip(): rows[(order[pool], ci)] = (pool, c, fix(j["output"]).strip())
        with open(HERE / f"candidates_{ps}_{fam}__sc.csv", "w", newline="") as o:
            w = csv.writer(o); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
            for k in sorted(rows):
                pool, c, txt = rows[k]; w.writerow([f"{pool}_{fam}__sc_{c}", pool, f"{fam}__sc", c, txt, len(txt)])
        print(f"{ps:22s} {fam}__sc {len(rows):4d} of {len(keep) * len(SS.conds(ps))} candidates")
