#!/usr/bin/env python3
"""Pool extension, second wave: write the pools of a pool set (tasks2.POOLS) and, where the pool set has no
natural prompt, the Codex jobs that write a brief backwards from each human text (tasks2.GEN[...]["brief"]).

  python3 build_pools2.py <poolset> [...]   -> pools_<poolset>.json (+ brief_jobs_<poolset>.jsonl, brief_instruction_<poolset>.txt)
Labels of the human rows are never written. CPU, laptop."""
import json, sys
from pathlib import Path
import tasks2 as T2
HERE = Path(__file__).resolve().parent
for ps in sys.argv[1:] or list(T2.POOLS):
    spec = T2.POOLS[ps](); spec = dict(poolset=ps, n_pools=len(spec["pools"]), **spec)
    json.dump(spec, open(HERE / f"pools_{ps}.json", "w"), indent=1); msg = f"[{ps}] pools {spec['n_pools']}"
    b = T2.GEN[ps].get("brief")
    if b:
        (HERE / f"brief_instruction_{ps}.txt").write_text(b["instruction"].strip() + "\n")
        with open(HERE / f"brief_jobs_{ps}.jsonl", "w") as f:
            for p in spec["pools"]:
                f.write(json.dumps({"id": p["pool_id"], "input": b["input"](p)}) + "\n")
        msg += "; brief jobs written"
    print(msg)
