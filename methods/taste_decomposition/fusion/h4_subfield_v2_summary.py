#!/usr/bin/env python3
"""Summarize H4 v2 across cells with Holm correction (per contrast family)."""
import glob, json
import numpy as np
rows = []
for f in sorted(glob.glob('methods/taste_decomposition/results/h4v2_*.json')):
    d = json.load(open(f)); rows.append(d)
fams = ["b_true_sub", "bt_text_pred_sub", "k_text_clusters", "c_true_inter"]
print(f"{'cell':18s} {'T':>5s} {'bank':>5s} " + " ".join(f"{k[:12]:>21s}" for k in fams))
holm = {}
for k in fams:
    ps = [(d['cell'], d['contrasts'][k]['p_two_sided']) for d in rows if k in d['contrasts']]
    m = len(ps); order = sorted(ps, key=lambda x: x[1]); adj = {}
    running = 0
    for i, (c, p) in enumerate(order):
        a = min(1.0, (m - i) * p); running = max(running, a); adj[c] = running
    holm[k] = adj
for d in rows:
    cells = []
    for k in fams:
        c = d['contrasts'].get(k)
        if c is None: cells.append(f"{'—':>21s}"); continue
        sh = c['share_of_gap']; shs = f"{100*sh:+.0f}%" if sh is not None else "n/a"
        star = "*" if holm[k][d['cell']] < .05 else " "
        cells.append(f"{c['delta']:+.4f}{star} ({shs},p{holm[k][d['cell']]:.2f})")
    print(f"{d['cell']:18s} {d['auc_T']:5.3f} {d['aucs']['a_bank']:5.3f} " + " ".join(f"{x:>21s}" for x in cells))
print("\n* = Holm-adjusted p<.05 within contrast family; share = delta/(T-bank)")
