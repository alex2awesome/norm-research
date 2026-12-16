#!/usr/bin/env python3
"""Codex generator jobs for an extension task: same instructions as gen_spec; the sixth condition is a
second plain sample (Codex has no temperature control).  python3 build_codex_jobs_ext.py <task> <n_pools>"""
import json, sys
from pathlib import Path
import gen_spec as G
HERE = Path(__file__).resolve().parent
task, n = sys.argv[1], int(sys.argv[2])
pools = G.load_pools(task)[:n]
conds = ["plain", "human", "veryhuman", "casual", "literary", "plain_b"]
with open(HERE / f"codex_jobs_{task}.jsonl", "w") as f:
    for c in conds:
        for p in pools:
            f.write(json.dumps({"id": f"{p['pool_id']}_codex_{c}", "input": f"INSTRUCTION: {G.cond(task, c)[0]}\n\n{G.user_msg(task, p)}"}) + "\n")
print(task, len(pools) * len(conds), "jobs")
