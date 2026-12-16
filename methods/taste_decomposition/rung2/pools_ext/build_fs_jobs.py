#!/usr/bin/env python3
"""Job files for closed-weight models under the "chat prompt plus the same examples" condition (2026-11-18).

One job per (prompt, sample): the first 50 pools of each pool set x samples s0..s5; the input is doc_spec.fs_message, i.e. the
instruction followed by the SAME document (same human examples) that the pretrained and post-trained open models received.
Ids keep the "<pool>_codex_<condition>" form of the size ladder, condition s0..s5. Jobs are ordered by sample, then pool, so
that one call of closed_batch.py (several jobs per call) never holds two samples of the same prompt.
  python3 build_fs_jobs.py -> fs_jobs_<poolset>.jsonl
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import doc_spec as DS
for ps in DS.POOLSETS:
    P = DS.pools(ps)[:DS.N_TEST]; rows = [dict(id=f"{p['pool_id']}_codex_s{s}", input=DS.fs_message(ps, p, s)) for s in range(6) for p in P]
    with open(HERE / f"fs_jobs_{ps}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = [len(r["input"]) for r in rows]; print(f"{ps:22s} {len(rows)} jobs; characters per job: median {sorted(n)[len(n) // 2]:,}, largest {max(n):,}")
