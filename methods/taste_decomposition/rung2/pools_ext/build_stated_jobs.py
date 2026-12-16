#!/usr/bin/env python3
"""Stated-criteria experiment: job files for the closed-weight models (closed_batch.py), ONE FILE PER CONDITION so that a call never
carries items of two conditions (a call holds several items; a criteria list in one item must not reach a neutral item).
  python3 build_stated_jobs.py [n_pools=50] -> stated_criteria/jobs/stated_jobs_<poolset>__<condition>.jsonl"""
import json, sys
from pathlib import Path
import gen_spec as G, stated_spec as SS
HERE = Path(__file__).resolve().parent; n = int(sys.argv[1]) if len(sys.argv) > 1 else 50; D = HERE / "stated_criteria" / "jobs"; D.mkdir(parents=True, exist_ok=True); tot = 0
for ps in SS.POOLSETS:
    for c, _ in SS.conds(ps):
        with open(D / f"stated_jobs_{ps}__{c}.jsonl", "w") as f:
            for p in G.load_pools(ps)[:n]:
                f.write(json.dumps({"id": f"{p['pool_id']}_codex_{c}", "input": f"INSTRUCTION: {SS.system(ps, c)}\n\n{G.user_msg(ps, p)}"}) + "\n"); tot += 1
print(tot, "jobs in", D)
