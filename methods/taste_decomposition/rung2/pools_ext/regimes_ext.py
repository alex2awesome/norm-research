#!/usr/bin/env python3
"""Regimes of the generated-text readout: one row per task, with a regime assigned by a fixed rule on two intervals.

For every task with pools (open-model candidates), three numbers, each with a 95% interval:
  tau      tacit value of the articulated model's pick among 12 generated candidates of one prompt (readout_ext.py)
  human    the same pick among 12 randomly drawn held-out human items (human_baseline_ext.py / human_baseline_first3.py)
  excess   tau - human

Rule (applied in this order):
  none          the interval of tau includes zero or lies above it
  specific      the interval of excess lies below zero            -> the loss is specific to generated text
  shared        the interval of human lies below zero             -> the loss also appears among human text
  inseparable   otherwise: tau is below zero, but neither the human value nor the excess can be told from zero

Also carried per task (for the figures and the cross-task patterns): field, label type, prompt type, the correlation of the
two models' scores among human items (r_human) and among generated candidates within prompt (r_generated), the dense
model's within-pool percentile of the articulated pick (generated, human), tau under the flexible fit and with the
generation condition removed (extension tasks only).

  python3 patterns_ext.py && python3 regimes_ext.py   -> ../../results/goodhart_v2/pool_plane_regimes.{csv,json}
"""
import csv, json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; RES = HERE.parent.parent / "results" / "goodhart_v2"
J = lambda f: json.load(open(RES / f))
DG, HB, F3 = J("pool_plane_ext_diagnostics.json"), J("pool_plane_ext_human_baseline.json"), J("pool_plane_first3_human_baseline.json")
NAMES = {r["key"]: r for r in csv.DictReader(open(RES / "pool_plane_all_open.csv"))}          # display name, tau and its interval
META = {r["task"]: r for r in csv.DictReader(open(RES / "pool_plane_patterns.csv"))}          # field, label type, prompt type
assert set(NAMES) == set(META), sorted(set(NAMES) ^ set(META))
ORDER = ["specific", "shared", "inseparable", "none"]
TITLE = {"specific": "Loss specific to generated text", "shared": "Loss also present among human text",
         "inseparable": "Loss present, not separable from human text", "none": "No loss"}


def regime(tau, hum, exc):
    if tau[2] >= 0: return "none"
    if exc[2] < 0: return "specific"
    if hum[2] < 0: return "shared"
    return "inseparable"


rows = []
for t, n in NAMES.items():
    m = META[t]; tau = [float(n["va_tau"]), float(n["lo"]), float(n["hi"])]
    r = dict(task=t, name=n["task"], field=m["field"], label=m["label"], prompt=m["prompt"], a_pick=float(n["va_a"]))
    if t in HB:
        h, d = HB[t]["articulated_pick"], DG[t]
        hum, exc = h["human_random"]["tau"], h["excess_tau"]
        r.update(r_human=d["r_real"], r_generated=d["r_gen_within"], pct_generated=h["generated"]["dense_pct"][0], pct_human=h["human_random"]["dense_pct"][0],
                 tau_flex=d["tau_flex"][0], tau_flex_hi=d["tau_flex"][2], tau_cond_removed=d["tau_cond_removed"][0], tau_cond_removed_hi=d["tau_cond_removed"][2])
    else:
        f = F3[t]; hum, exc = f["human_random_12"]["tau"], f["excess_tau"]
        r.update(r_human=f["r_human"], r_generated=f["generated"]["r_within"], pct_generated=f["generated"]["dense_pct"][0], pct_human=f["human_random_12"]["dense_pct"][0])
    r.update(tau=tau[0], tau_lo=tau[1], tau_hi=tau[2], human=hum[0], human_lo=hum[1], human_hi=hum[2], excess=exc[0], excess_lo=exc[1], excess_hi=exc[2], regime=regime(tau, hum, exc))
    rows.append(r)
rows.sort(key=lambda r: (ORDER.index(r["regime"]), r["tau"]))
keys = ["regime", "task", "name", "field", "label", "prompt", "tau", "tau_lo", "tau_hi", "human", "human_lo", "human_hi", "excess", "excess_lo", "excess_hi",
        "r_human", "r_generated", "pct_generated", "pct_human", "a_pick", "tau_flex", "tau_flex_hi", "tau_cond_removed", "tau_cond_removed_hi"]
with open(RES / "pool_plane_regimes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
json.dump(dict(order=ORDER, title=TITLE, rows=rows), open(RES / "pool_plane_regimes.json", "w"), indent=1)

mean = lambda s, k: float(np.mean([r[k] for r in s if k in r])) if any(k in r for r in s) else float("nan")
print("%-12s %2s  %6s %6s %6s | %5s %5s | %5s %5s | %s" % ("regime", "n", "tau", "human", "excess", "r_h", "r_g", "pctG", "pctH", "flexible fit below zero; condition removed below zero (extension tasks)"))
for g in ORDER:
    s = [r for r in rows if r["regime"] == g]; e = [r for r in s if "tau_flex" in r]
    print("%-12s %2d  %+6.2f %+6.2f %+6.2f | %5.2f %5.2f | %5.2f %5.2f | %d of %d; %d of %d" % (g, len(s), mean(s, "tau"), mean(s, "human"), mean(s, "excess"), mean(s, "r_human"), mean(s, "r_generated"),
          mean(s, "pct_generated"), mean(s, "pct_human"), sum(r["tau_flex_hi"] < 0 for r in e), len(e), sum(r["tau_cond_removed_hi"] < 0 for r in e), len(e)))
    for key in ("field", "label", "prompt"):
        print("             by %-6s %s" % (key, dict(Counter(r[key] for r in s).most_common())))
    print("             " + "; ".join("%s %+.2f" % (r["name"], r["tau"]) for r in s))
rho = lambda x, y: "rho %+.2f (p = %.4f)" % tuple(spearmanr([r[x] for r in rows], [r[y] for r in rows]))
print(f"\nacross {len(rows)} tasks: tau against r_human {rho('r_human', 'tau')}; excess against r_human {rho('r_human', 'excess')}; tau against r_generated {rho('r_generated', 'tau')}")
print("agreement of the two models: human median %.2f, generated (within prompt) median %.2f; lower on generated text in %d of %d tasks" % (
    np.median([r["r_human"] for r in rows]), np.median([r["r_generated"] for r in rows]), sum(r["r_generated"] < r["r_human"] for r in rows), len(rows)))
print("dense percentile of the articulated pick: human median %.2f, generated median %.2f; lower on generated text in %d of %d; at or below .50 on generated text in %d" % (
    np.median([r["pct_human"] for r in rows]), np.median([r["pct_generated"] for r in rows]), sum(r["pct_generated"] < r["pct_human"] for r in rows), len(rows), sum(r["pct_generated"] <= .5 for r in rows)))
for lo, hi in ((0, .3), (.3, .5), (.5, .6), (.6, 1)):
    s = [r for r in rows if lo <= r["r_human"] < hi]
    print("  r_human in [%.1f, %.1f): %2d tasks, mean tau %+.2f, mean excess %+.2f, specific %d" % (lo, hi, len(s), mean(s, "tau"), mean(s, "excess"), sum(r["regime"] == "specific" for r in s)))
