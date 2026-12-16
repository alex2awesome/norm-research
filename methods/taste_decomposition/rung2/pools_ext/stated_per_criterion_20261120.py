#!/usr/bin/env python3
"""Which of the five stated criteria rose most under the emphasised instruction (C4 of the overnight roadmap; CPU; 2026-11-20)?

Stated-criteria experiment (stated_readout.py, tags sc1 and sc2): the same 50 prompts written under a neutral note, the five criteria, and
the five with emphasis. Per model, task and stated criterion: mean over prompts of (emphasis minus neutral) and (criteria minus neutral)
of the judge's score for that criterion, in units of its s.d. over the human reference rows; 95% interval over prompts. Next to it, the
criterion's post-trained within-prompt link to the full model from the cue nomination table (both halves) and its weight.
  python3 stated_per_criterion_20261120.py -> ../../results/goodhart_v2/stated_per_criterion.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import sizes_readout_lib as L  # noqa: E402
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
NAME = {"llama8b_base__scdoc": "Llama 3.1 8B pretrained", "llama8bi__sc": "Llama 3.1 8B Instruct", "tulu8b_sft__sc": "Tulu 3 8B SFT", "tulu8b__sc": "Tulu 3 8B final", "llama70b__sc": "Llama 3.1 70B Instruct", "sonnet55__sc": "Claude Sonnet 5.5", "gptluna__sc": "GPT-5.6 Luna"}
CONDS = lambda t: ("sc_neutral", "sc_criteria_acc", "sc_emph_acc") if t == "so_accepted" else ("sc_neutral", "sc_criteria", "sc_emph")
CRIT = json.load(open(HERE / "stated_criteria" / "stated_criteria.json")); RES = HERE.parents[1] / "results" / "goodhart_v2"; rng = np.random.default_rng(0)
CUE = {h: json.load(open(RES / f"cue_nomination{h}.json")) for h in ("", "_confirm") if (RES / f"cue_nomination{h}.json").exists()}
TAGS = ("sc1", "sc2"); out = {}


def ci(v): v = v[np.isfinite(v)]; bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]; return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3), int(len(v))]


for t in T:
    have = [g for g in TAGS if (HERE / f"select_scores_{t}__{g}.csv").exists() and (HERE / f"dense_scores_{t}__{g}.csv").exists()]
    if not have: continue
    d = L.load(t, tags=tuple(have)); ix = {i: k for k, i in enumerate(d["ids"])}; S = {}
    for g in have:
        z = np.load(HERE / f"bank_scores_{t}__{g}.npz", allow_pickle=True); cols = [f"base:{n}" for n in z["base_names"]] + [f"mined:{c}" for c in z["mined_cols"]]
        X = np.column_stack([np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)]); real = np.array([str(k) == "real" for k in z["kind"]])
        for c in CRIT[t]["stated"]:
            if c["col"] not in cols: continue
            v = X[:, cols.index(c["col"])]; sd = np.nanstd(v[real]) or 1.0; vv = (v - np.nanmean(v[real])) / sd
            for i, x in zip((str(i) for i in z["ids"]), vv): S.setdefault(c["col"], {})[i] = x
    n0, c1, c2 = CONDS(t); out[t] = {}
    for s, nm in NAME.items():
        m = d["fam"] == s
        if not m.any(): continue
        rows = []
        for c in CRIT[t]["stated"]:
            if c["col"] not in S: continue
            e = dict(name=c["name"], weight=round(c["weight"], 5))
            for lab, cc in (("criteria", c1), ("emphasis", c2)):
                p0 = {d["pid"][k]: d["ids"][k] for k in np.flatnonzero(m & (d["cond"] == n0))}; p1 = {d["pid"][k]: d["ids"][k] for k in np.flatnonzero(m & (d["cond"] == cc))}
                both = sorted(set(p0) & set(p1))
                if len(both) >= 10: e[lab] = ci(np.array([S[c["col"]].get(p1[p], np.nan) - S[c["col"]].get(p0[p], np.nan) for p in both]))
            for h, J in CUE.items():
                q = next((x for x in J.get(t, {}).get("criteria", []) if x["col"] == c["col"]), None)
                if q: e["r_post" + (h or "_discovery")] = q["r_post"]; e["r_human" + (h or "_discovery")] = q["r_human_wc"] if q["r_human_wc"] is not None else q["r_human"]
            rows.append(e)
        if rows and any("emphasis" in r for r in rows):
            top = max((r for r in rows if "emphasis" in r), key=lambda r: r["emphasis"][0]); out[t][nm] = dict(criteria=rows, rose_most_under_emphasis=top["name"])
    print(f"\n=== {t}")
    for nm, e in out[t].items():
        print(f"  {nm:26s} rose most: {e['rose_most_under_emphasis'][:44]:44s} | " + "  ".join(f"{r['name'][:18]} {r['emphasis'][0]:+.2f}" for r in e["criteria"] if "emphasis" in r))
json.dump(out, open(RES / "stated_per_criterion.json", "w"), indent=1); print("wrote", RES / "stated_per_criterion.json")
