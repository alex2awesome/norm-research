#!/usr/bin/env python3
"""Codex generator trial on the existing pools (jokes, mathse): same instructions and personas as
rung2_generate_pools.py; Codex has no temperature control, so the sixth condition is a second
plain sample ("plain_b") instead of "hightemp". First N pools in file order.
  python3 build_codex_jobs_e1.py jokes 100  -> codex_jobs_e1_<cell>.jsonl"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; R2 = HERE.parent
sys.path.insert(0, str(R2))
import rung2_generate_pools as G
cell, n = sys.argv[1], int(sys.argv[2])
pools = json.load(open(R2 / f"rung2_pools_{cell}.json"))["pools"][:n]
if cell == "mathse":
    bodies = json.load(open(R2 / "rung2_mathse_bodies.json"))
    for p in pools:
        b = bodies.get(p["pool_id"]); p["body"] = b["body"] if b else None
conds = ["plain", "human", "veryhuman", "casual", "literary", "plain_b"]
with open(HERE / f"codex_jobs_e1_{cell}.jsonl", "w") as f:
    for c in conds:
        sysmsg = G.BASE[cell] if c == "plain_b" else G.cond(cell, c)[0]
        for p in pools:
            f.write(json.dumps({"id": f"{p['pool_id']}_codex_{c}", "input": f"INSTRUCTION: {sysmsg}\n\n{G.user_msg(cell, p)}"}) + "\n")
print(cell, len(pools) * len(conds), "jobs")
