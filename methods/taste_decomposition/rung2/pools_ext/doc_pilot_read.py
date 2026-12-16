#!/usr/bin/env python3
"""Read the document-prompt pilot (doc_pilot/<model>.jsonl): share of usable generations per variant, pool set and model."""
import json, sys, glob, collections
import numpy as np
R = [json.loads(l) for f in sorted(glob.glob("doc_pilot/*.jsonl")) for l in open(f)]
arms = sorted({(r["variant"], r["temp"]) for r in R}); models = sorted({r["model"] for r in R}); sets = list(dict.fromkeys(r["poolset"] for r in R))
m = lambda rows, k: float(np.mean([r[k] for r in rows])) if rows else float("nan")
print(f"{len(R)} generations; models {models}\n")
print("usable share by variant (all models, all pool sets):")
for v, t in arms:
    S = [r for r in R if r["variant"] == v and r["temp"] == t]
    print(f"  {v} @ {t}: valid {m(S, 'valid'):.2f} | empty {m(S, 'empty'):.2f} | stopped at the record end {m(S, 'stopped'):.2f} | length ok {m(S, 'ok_len'):.2f} | loop {m(S, 'loop'):.2f} | frame leak {m(S, 'leak'):.2f} | shape ok {m(S, 'shape'):.2f}")
print("\nvalid share by pool set (rows) and variant (columns):   " + "   ".join(f"{v}@{t}" for v, t in arms))
for ps in sets:
    print(f"  {ps:20s} " + "   ".join(f"{m([r for r in R if r['poolset'] == ps and r['variant'] == v and r['temp'] == t], 'valid'):5.2f}" for v, t in arms)
          + "    words/target (B@1.0): %.2f" % np.median([r["n_words"] / max(r["target"], 1) for r in R if r["poolset"] == ps and r["variant"] == "B" and r["temp"] == 1.0] or [float("nan")]))
print("\nvalid share by model and variant:   " + "   ".join(f"{v}@{t}" for v, t in arms))
for mo in models:
    print(f"  {mo:16s} " + "   ".join(f"{m([r for r in R if r['model'] == mo and r['variant'] == v and r['temp'] == t], 'valid'):5.2f}" for v, t in arms))
if "-v" in sys.argv:
    mo = sys.argv[sys.argv.index("-v") + 1]
    for ps in sets:
        for v, t in arms:
            S = [r for r in R if r["model"] == mo and r["poolset"] == ps and r["variant"] == v and r["temp"] == t][:1]
            for r in S: print(f"\n--- {mo} | {ps} | {v}@{t} | finish {r['finish']} | words {r['n_words']} (target {r['target']}) | valid {r['valid']}\n    " + r["text"][:330].replace("\n", "\n    "))
