#!/usr/bin/env python3
"""One-line-per-task summary of item-gap selections (class balance, topic matching). Usage: python item_gap_summ.py <root>"""
import glob
import json
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/item_gaps"
for f in sorted(glob.glob(root + "/*/summary.json")):
    c = f.split("/")[-2]
    if "." in c:
        continue
    d = json.load(open(f)); g = d["groups"]; t = d.get("topic_matching", {})
    print(f"{c:24s} full={d['full_model_used']:3s} high n={g['high']['n']:3d} pos={g['high']['pos']:3d} | artic n={g['articulable']['n']:3d} pos={g['articulable']['pos']:3d} levels={g['articulable'].get('match_levels')} | neggap n={g['neggap']['n']:2d} | topics={t.get('n_topics')} same-topic share={t.get('same_topic_share')} | mean gap high={g['high']['mean_gap_bits']:.2f}")
