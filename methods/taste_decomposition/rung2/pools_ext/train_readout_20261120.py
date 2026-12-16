#!/usr/bin/env python3
"""Readout of the training-cause experiment (G4 of notes/2026-11-20__overnight_roadmap_for_opus.md; CPU; 2026-11-20).

Copies of Tulu 3 8B (supervised) tuned on the same within-prompt draft pairs labelled by the criteria model (crit), the full model (full)
or a coin (random), three seeds each; evaluation drafts on the held-out prompts 1 to 50 (six per prompt), against the untuned model's
drafts of the same prompts (tag tr1, family tulu8b_sft__tr). The plane is sizes_readout_lib.load (normal scores against the human rows).
Per task and copy:
  level   mean over prompts of (copy's mean minus untuned mean) on a (criteria), z_d (full model), tau (tacit value); 95% interval over prompts
  pick    tacit value of the criteria pick minus the pool mean (pools = one copy's six drafts of one prompt); copy minus untuned
  slope   within-prompt slope of z_d on a among the copy's drafts, divided by the human slope b (the post-training signature of C3)
Per label: mean over its seeds (and the seeds' range). Cross effects are the ones that count: crit's change in z_d and full's change in a;
the full-minus-crit contrast pairs seed s with seed s.
  python3 train_readout_20261120.py -> ../../results/goodhart_v2/train_cause_readout.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import gen_spec as G, sizes_readout_lib as L  # noqa: E402
T = {"so_accepted": "so", "mathse_bounty": "mathse_bounty", "bbc_mostread": "bbc"}; BASE = "tulu8b_sft__tr"; rng = np.random.default_rng(0)
COPIES = [f"{BASE}_{lab}_s{s}" for lab in ("crit", "full", "random") for s in (1, 2, 3)]; OUT = HERE.parents[1] / "results" / "goodhart_v2" / "train_cause_readout.json"


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 5: return None
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]; return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(v))]


def per_prompt(d, fam, keep):
    """prompt -> dict(a, zd, tau means, pick shortfall, centred a and zd for the slope)"""
    m = d["fam"] == fam; out = {}
    for p in np.unique(d["pid"][m]):
        if p not in keep: continue
        q = np.flatnonzero(m & (d["pid"] == p))
        if len(q) < 2: continue
        top = d["A"][q] == d["A"][q].max()
        out[p] = dict(a=d["a"][q].mean(), zd=d["zd"][q].mean(), tau=d["tau"][q].mean(), pick=d["tau"][q][top].mean() - d["tau"][q].mean(), ac=d["a"][q] - d["a"][q].mean(), zc=d["zd"][q] - d["zd"][q].mean())
    return out


slope = lambda P: float(sum((x["ac"] * x["zc"]).sum() for x in P.values()) / max(sum((x["ac"] ** 2).sum() for x in P.values()), 1e-9))
res = {}
for t, ps in T.items():
    d = L.load(t, tags=("tr1", "tr2"))
    if d is None: continue
    keep = {p["pool_id"] for p in G.load_pools(ps)[:50]}; B = per_prompt(d, BASE, keep); e = dict(b=round(d["b"], 3), untuned=dict(n_prompts=len(B), slope_ratio=round(slope(B) / d["b"], 3)), copies={}, labels={})
    for c in COPIES:
        C = per_prompt(d, c, keep); both = sorted(set(B) & set(C))
        if len(both) < 10: continue
        e["copies"][c] = dict(n_prompts=len(both), slope_ratio=round(slope(C) / d["b"], 3), **{k: ci([C[p][k] - B[p][k] for p in both]) for k in ("a", "zd", "tau", "pick")})
    for lab in ("crit", "full", "random"):
        cs = [e["copies"][c] for c in e["copies"] if c.endswith(tuple(f"_{lab}_s{s}" for s in (1, 2, 3)))]
        if cs: e["labels"][lab] = dict(n_seeds=len(cs), **{k: [round(float(np.mean([x[k][0] for x in cs])), 3), round(float(min(x[k][0] for x in cs)), 3), round(float(max(x[k][0] for x in cs)), 3)] for k in ("a", "zd", "tau", "pick")},
                                       slope_ratio=[round(float(np.mean([x["slope_ratio"] for x in cs])), 3), round(float(min(x["slope_ratio"] for x in cs)), 3), round(float(max(x["slope_ratio"] for x in cs)), 3)])
    con = {}
    for s in (1, 2, 3):
        f_, c_ = f"{BASE}_full_s{s}", f"{BASE}_crit_s{s}"
        if f_ in e["copies"] and c_ in e["copies"]:
            F, C = per_prompt(d, f_, keep), per_prompt(d, c_, keep); both = sorted(set(F) & set(C)); con[s] = {k: ci([F[p][k] - C[p][k] for p in both]) for k in ("a", "zd", "tau", "pick")}
    e["full_minus_crit_by_seed"] = con; res[t] = e
    print(f"\n=== {t}: untuned {len(B)} prompts, within-prompt slope / human slope {e['untuned']['slope_ratio']}")
    for lab, v in e["labels"].items(): print(f"  {lab:7s} ({v['n_seeds']} seeds; mean [min, max] over seeds)  a {v['a']}  z_d {v['zd']}  tau {v['tau']}  pick {v['pick']}  slope ratio {v['slope_ratio']}")
    for s, v in con.items(): print(f"  full minus crit, seed {s}: " + "  ".join(f"{k} {v[k][0]:+.2f} [{v[k][1]:+.2f},{v[k][2]:+.2f}]" for k in v if v[k]))
json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
