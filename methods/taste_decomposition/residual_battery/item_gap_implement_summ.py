#!/usr/bin/env python3
"""One line per task from implement_readout.json. Usage: python item_gap_implement_summ.py [root]"""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/item_gaps_v2"


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


print("task | nM nS | ALL items: T | VA bank -> +M | VAT bank -> +M | gap bank -> +M | within-strata gap bank -> +M | residualized gap bank -> +M")
for f in sorted(glob.glob(root + "/*/annot/implement_readout.json")):
    d = json.load(open(f))
    if "raw_all_items" not in d:
        continue
    a = d["raw_all_items"]; w = d.get("within_strata") or {}; r = d.get("residualized") or {}
    g = lambda fr, t: fr.get(f"gap[{t}]")  # noqa: E731
    print(f"{d['cell']:30s} | {len(d['M_features']):2d} {len(d['S_features']):2d} | {fmt(a.get('T'))} | {fmt(a.get('VA[bank]'))} -> {fmt(a.get('VA[bank+M]'))} | "
          f"{fmt(a.get('VAT[bank]'))} -> {fmt(a.get('VAT[bank+M]'))} | {fmt(g(a, 'bank'))} -> {fmt(g(a, 'bank+M'))} | {fmt(g(w, 'bank'))} -> {fmt(g(w, 'bank+M'))} | {fmt(g(r, 'bank'))} -> {fmt(g(r, 'bank+M'))}")
