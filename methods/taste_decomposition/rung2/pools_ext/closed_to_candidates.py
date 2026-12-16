#!/usr/bin/env python3
"""Closed-model generations of the size ladder -> candidate files of the standard layout (2026-11-18).

closed_out_<poolset>__<family>.jsonl (closed_batch.py; ids "<pool>_codex_<condition>" from the shared job files) becomes
candidates_<poolset>_<family>.csv with cand_id "<pool>_<family>_<condition>", restricted to the first --n-pools pools of the
pool set (the pools every model of the ladder writes; #HashtagWars jobs cover 200). LaTeX repair as tasks2.std_cands for the
Math.SE sets. Prints one line per file with the number of candidates and of pools with all six conditions.

  python3 closed_to_candidates.py [--n-pools 50] [family ...]
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_spec as G, tasks2 as T2
ap = argparse.ArgumentParser(); ap.add_argument("--n-pools", type=int, default=50); ap.add_argument("families", nargs="*"); a = ap.parse_args()
for f in sorted(HERE.glob("closed_out_*__*.jsonl")):
    ps, fam = f.stem[len("closed_out_"):].rsplit("__", 1)
    if a.families and fam not in a.families: continue
    keep = [p["pool_id"] for p in G.load_pools(ps)[:a.n_pools]]; order = {p: i for i, p in enumerate(keep)}
    fix = T2.latex_repair if ps in T2.LATEX_SETS else (lambda t: t); rows = {}
    for l in open(f):
        if not l.strip(): continue
        j = json.loads(l); pool, cond = j["id"].split("_codex_")
        if pool in order and j["output"].strip(): rows[(pool, cond)] = fix(j["output"]).strip()
    with open(HERE / f"candidates_{ps}_{fam}.csv", "w", newline="") as o:
        w = csv.writer(o); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars"])
        for (pool, cond), txt in sorted(rows.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
            w.writerow([f"{pool}_{fam}_{cond}", pool, fam, cond, txt, len(txt)])
    n = Counter(p for p, _ in rows)
    print(f"{ps:22s} {fam:10s} {len(rows):4d} candidates, {sum(v == 6 for v in n.values()):3d} of {len(keep)} pools complete")
