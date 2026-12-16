#!/usr/bin/env python3
"""Discovery (folds 0-2) against confirmation (folds 3-4) for the cue nomination table (cue_nomination_20261120.py; 2026-11-20).
Per task: correlation over criteria of r_post and of the drop between the two halves; the three criteria nominated in the discovery half
(largest weight x drop) and their drop in the confirmation half.
  python3 cue_nomination_compare_20261120.py -> ../../results/goodhart_v2/cue_nomination_compare.json"""
import json
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[2] / "results" / "goodhart_v2"
D, C = json.load(open(RES / "cue_nomination.json")), json.load(open(RES / "cue_nomination_confirm.json")); out = {}
for t in D:
    if t not in C: continue
    cd = {e["col"]: e for e in D[t]["criteria"]}; cc = {e["col"]: e for e in C[t]["criteria"]}; cols = [c for c in cd if c in cc]
    pair = lambda f: [(cd[c][f], cc[c][f]) for c in cols if cd[c][f] is not None and cc[c][f] is not None]
    r = lambda p: round(float(np.corrcoef(*zip(*p))[0, 1]), 3) if len(p) > 3 else None
    top = sorted([c for c in cols if cd[c]["nominate"] is not None], key=lambda c: -cd[c]["nominate"])[:3]
    out[t] = dict(n_criteria=len(cols), r_post_agreement=r(pair("r_post")), drop_agreement=r(pair("drop")),
                  top3=[dict(name=cd[c]["name"], drop_discovery=cd[c]["drop"], drop_confirm=cc[c]["drop"], r_post_discovery=cd[c]["r_post"], r_post_confirm=cc[c]["r_post"]) for c in top])
    print(f"{t:34s} criteria {len(cols):2d}  agreement r_post {out[t]['r_post_agreement']}, drop {out[t]['drop_agreement']}")
    for e in out[t]["top3"]: print(f"     {e['name'][:50]:50s} drop {e['drop_discovery']:+.2f} -> {e['drop_confirm']:+.2f}   r_post {e['r_post_discovery']:+.2f} -> {e['r_post_confirm']:+.2f}")
json.dump(out, open(RES / "cue_nomination_compare.json", "w"), indent=1)
