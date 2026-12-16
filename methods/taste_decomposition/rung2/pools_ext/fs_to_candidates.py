#!/usr/bin/env python3
"""Closed-model generations under "chat prompt plus the same examples" -> candidate files of the document layout (2026-11-18).

fsout_<poolset>__<family>.jsonl (closed_batch.py on fs_jobs_<poolset>.jsonl) becomes candidates_<poolset>_<family>__fs.csv:
cand_id "<pool>_<family>__fs_s<k>", family "<family>__fs", condition s<k>, the text cleaned exactly as a document continuation
(doc_spec.fs_raw, then doc_spec.clean), with the validity flag of doc_spec.check (one draw; closed models are not redrawn).
LaTeX repair as tasks2.std_cands for the Math.SE sets.
  python3 fs_to_candidates.py [family ...]
"""
import csv, json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion"))
import doc_spec as DS, tasks2 as T2
want = sys.argv[1:]
for f in sorted(HERE.glob("fsout_*__*.jsonl")):
    ps, fam = f.stem[len("fsout_"):].rsplit("__", 1)
    if want and fam not in want: continue
    pools = {p["pool_id"]: p for p in DS.pools(ps)[:DS.N_TEST]}; order = {p: i for i, p in enumerate(pools)}; fix = T2.latex_repair if ps in T2.LATEX_SETS else (lambda t: t); rows = {}
    for l in open(f):
        if not l.strip(): continue
        j = json.loads(l); pool, cond = j["id"].split("_codex_")
        if pool not in pools or not j["output"].strip(): continue
        raw = DS.fs_raw(ps, fix(j["output"])); txt = DS.clean(ps, raw)
        if txt: rows[(pool, cond)] = (txt, DS.check(ps, pools[pool], raw, "stop")["valid"])
    src = f"{fam}__fs"
    with open(HERE / f"candidates_{ps}_{src}.csv", "w", newline="") as o:
        w = csv.writer(o); w.writerow(["cand_id", "pool_id", "family", "condition", "text", "n_chars", "draws", "valid"])
        for (pool, cond), (txt, ok) in sorted(rows.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])): w.writerow([f"{pool}_{src}_{cond}", pool, src, cond, txt, len(txt), 1, int(ok)])
    n = Counter(p for p, _ in rows)
    print(f"{ps:22s} {src:16s} {len(rows):4d} candidates, {sum(ok for _, ok in rows.values()):4d} valid, {sum(v == 6 for v in n.values()):3d} of {len(pools)} prompts complete")
