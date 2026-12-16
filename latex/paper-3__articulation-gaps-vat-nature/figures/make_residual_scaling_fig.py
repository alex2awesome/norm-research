#!/usr/bin/env python3
"""Appendix: residual scaling laws (U8, 2026-08-19). Left: raw dense T vs
training fraction. Right: DECONFOUNDED residual (d)-(c) with grouped-bootstrap
CIs. Data: u8_scaling_residual_curves.json (fixed eval/test rows)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("u8_scaling_residual_curves.json"))
FR = {"f125": 12.5, "f25": 25, "f50": 50, "f100": 100}
COL = {"mathse_bounty": "#2b5f9e", "so_bounty": "#b0552b"}
LAB = {"mathse_bounty": "math.SE bounty (curated)", "so_bounty": "SO bounty (curated)"}
plt.rcParams.update({"font.size": 10, "font.family": "serif"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
for cell, res in d.items():
    xs = [FR[f] for f in FR if isinstance(res.get(f), dict)]
    T = [res[f]["T_alone"] for f in FR if isinstance(res.get(f), dict)]
    est = [res[f]["PRIMARY_d_minus_c"]["estimate"] for f in FR if isinstance(res.get(f), dict)]
    lo = [res[f]["PRIMARY_d_minus_c"]["ci95"][0] for f in FR if isinstance(res.get(f), dict)]
    hi = [res[f]["PRIMARY_d_minus_c"]["ci95"][1] for f in FR if isinstance(res.get(f), dict)]
    a1.plot(xs, T, "o-", color=COL[cell], label=LAB[cell])
    a2.plot(xs, est, "o-", color=COL[cell], label=LAB[cell])
    a2.fill_between(xs, lo, hi, color=COL[cell], alpha=.18)
# story upvotes scale-up (D scale-up, Llama-3.1-8B LoRA on raw text; 3 seeds at 6k, 1 seed at 24k and at all 76,867 rows)
CW_X = [100 * 6000 / 76867, 100 * 24000 / 76867, 100]
CW_T = [0.714, 0.787, 0.802]
a1.plot(CW_X, CW_T, "s--", color="#4a8a3a", label="story upvotes (community), raw text")
import matplotlib.ticker as mt
for a in (a1, a2):
    a.xaxis.set_minor_formatter(mt.NullFormatter())
    a.set_xscale("log")
    a.set_xticks([12.5, 25, 50, 100])
    a.set_xticklabels(["12.5%", "25%", "50%", "100%"])
    a.set_xlabel("dense training data fraction")
a1.set_ylabel("dense $T$ (AUC)")
a1.set_title("Raw dense bound: log-linear, no plateau")
a2.axhline(0, color="gray", lw=.7)
a2.set_ylabel("deconfounded residual $(d){-}(c)$")
a2.set_title("Residual beyond bank + declared channels")
a1.legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig_residual_scaling.pdf", bbox_inches="tight")
print("wrote fig_residual_scaling.pdf")
