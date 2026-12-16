#!/usr/bin/env python3
"""One line per task from heads/*.metrics.json, fusion/*.json and a_check*/*.check.json (whatever exists). CPU."""
import glob, json, os
from pathlib import Path
H = Path(__file__).resolve().parent
J = lambda p: json.load(open(p)) if os.path.exists(p) else {}
f = lambda x: "  -  " if x is None or x != x else f"{x:.3f}"
print(f"{'task':31s} {'n':>6s} crit |   V   VAfull VAtop | T(reg) | held halves, full: T   VA  fused variant | top: VA fused variant | judge= top/full  dense|d| corr")
for p in sorted(glob.glob(str(H / "heads/*.metrics.json"))):
    r = J(p); t = r["task"]; zm = J(H / f"fusion/{t}.json").get("modes", {}); zf = zm.get("full") or {}; zt = zm.get("top") or {}; hf = zf.get("auc_held_half", {}); ht = zt.get("auc_held_half", {}); c = J(H / f"a_check/{t}.check.json"); cf = J(H / f"a_check_full/{t}.check.json"); m = J(H / f"frames/{t}.meta.json")
    d = c.get("dense") or {}
    print(f"{t:31s} {r['n']:6d} {r['n_criteria_in_fit']:4d} | {f(r['v']['auc'])} {f(r['va_full']['auc'])} {f(r['va_top_nested']['auc'])} | {f(m['dense']['registered_auc'])} | {f(hf.get('t'))} {f(hf.get('va'))} {f(hf.get('fused'))} {zf.get('variant', '-'):10s} | "
          f"{f(ht.get('va'))} {f(ht.get('fused'))} {zt.get('variant', '-'):10s} | {f(c.get('judge_equal_frac'))} {f(cf.get('judge_equal_frac'))}  {f(d.get('max_abs_diff'))} {f(d.get('corr'))}")
