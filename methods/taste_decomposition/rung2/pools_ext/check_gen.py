#!/usr/bin/env python3
"""Completeness of the open-model generations of every second-wave pool set: rows per family against pools x 6 conditions.
  python3 check_gen.py            prints one line per pool set; exit code 1 if anything is missing"""
import csv, sys
from pathlib import Path
import tasks2 as T2, gen_spec as G
HERE = Path(__file__).resolve().parent; csv.field_size_limit(10 ** 9); bad = []
for ps in sorted(T2.GEN):
    try:
        want = len(G.load_pools(ps)) * len(G.CONDITIONS)
    except FileNotFoundError:
        print("%-16s pools file missing" % ps); continue
    got = {}
    for fam in ("qwen14b", "phi4"):
        f = HERE / f"candidates_{ps}_{fam}.csv"; got[fam] = sum(1 for _ in csv.DictReader(open(f))) if f.exists() else 0
    ok = all(v == want for v in got.values()); print("%-16s want %4d  qwen14b %4d  phi4 %4d  %s" % (ps, want, got["qwen14b"], got["phi4"], "ok" if ok else "INCOMPLETE"))
    if not ok: bad.append(ps)
print("INCOMPLETE: " + " ".join(bad) if bad else "ALL_GEN_COMPLETE"); sys.exit(1 if bad else 0)
