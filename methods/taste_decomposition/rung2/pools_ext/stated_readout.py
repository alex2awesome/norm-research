#!/usr/bin/env python3
"""Readout of the stated-criteria experiment (stated_spec.py; 2026-11-19).

For each model and task, the same 50 prompts were written once under each instruction: a neutral note (sc_neutral), the five criteria
with the largest weight in the task's articulated model (sc_criteria), and the same five with emphasis (sc_emph). Per prompt we take the
difference to the neutral text on four quantities, all in units of the s.d. of held-out human items:
  stated   mean of the five stated criteria as the judge scored them (each standardised on the human reference rows): did the model do it?
  a        articulated score (all criteria and coded features, weights fitted on human text)
  z_d      full (dense) model score
  tau      tacit value: z_d minus what the human relation between a and z_d predicts, (z_d - b a - mu) / sigma
If stating criteria moves text along the direction the criteria measure and the full model follows as it does on human text, tau does not
change. "Instruction following sheds tacit value" predicts: stated and a rise, z_d rises by less than b times the rise in a, tau falls.
Intervals: 2,000 resamples of prompts. Also the length of the text relative to the neutral one.
  python3 stated_readout.py [tags, default sc1,sc2] -> results/goodhart_v2/stated_criteria_readout.json"""
import csv, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import sizes_readout_lib as L
csv.field_size_limit(10 ** 9)
T = ["reedsy_contest", "so_votes", "so_accepted", "mathse_bounty", "peer_bestpaper", "patent_outcome", "hashtagwars_verdict", "bbc_mostread", "homepage_curation_storygrouped"]
NAME = {"llama8b_base__scdoc": "Llama 3.1 8B pretrained (document header)", "llama8bi__sc": "Llama 3.1 8B Instruct", "tulu8b_sft__sc": "Tulu 3 8B SFT", "tulu8b__sc": "Tulu 3 8B final", "llama70b__sc": "Llama 3.1 70B Instruct",
        "sonnet55__sc": "Claude Sonnet 5.5", "gptluna__sc": "GPT-5.6 Luna"}
CONDS = lambda t: ("sc_neutral", "sc_criteria_acc", "sc_emph_acc") if t == "so_accepted" else ("sc_neutral", "sc_criteria", "sc_emph")
CRIT = json.load(open(HERE / "stated_criteria" / "stated_criteria.json")); tags = (sys.argv[1] if len(sys.argv) > 1 else "sc1,sc2").split(","); rng = np.random.default_rng(0)
OUT = HERE.parent.parent / "results" / "goodhart_v2" / "stated_criteria_readout.json"; res = {}


def stated_scores(t, tag):
    """id -> mean of the five stated criteria (standardised on the human reference rows of the same file)"""
    f = HERE / f"bank_scores_{t}__{tag}.npz"
    if not f.exists(): return {}
    z = np.load(f, allow_pickle=True); bn = [f"base:{n}" for n in z["base_names"]]; mc = [f"mined:{c}" for c in z["mined_cols"]]; X = np.column_stack([np.asarray(z["X_base"], float), np.asarray(z["X_mined"], float)]); cols = bn + mc
    real = np.array([str(k) == "real" for k in z["kind"]]); S = []
    for c in CRIT[t]["stated"]:
        if c["col"] not in cols: continue
        v = X[:, cols.index(c["col"])]; mu, sd = np.nanmean(v[real]), np.nanstd(v[real]); S.append((v - mu) / (sd if sd > 0 else 1))
    return dict(zip((str(i) for i in z["ids"]), np.nanmean(np.array(S), axis=0))) if S else {}


def ci(v): bs = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]; return [float(np.nanmean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


for t in T:
    have = [g for g in tags if (HERE / f"select_scores_{t}__{g}.csv").exists() and (HERE / f"dense_scores_{t}__{g}.csv").exists()]
    if not have: continue
    d = L.load(t, tags=tuple(have)); st = {}
    for g in have: st.update(stated_scores(t, g))
    ps = L.TASKS[t]; ln = {}
    for s in NAME:
        f = HERE / f"candidates_{ps}_{s}.csv"
        if f.exists(): ln.update({r["cand_id"]: len(r["text"]) for r in csv.DictReader(open(f))})
    V = dict(stated=np.array([st.get(i, np.nan) for i in d["ids"]]), a=d["a"], zd=d["zd"], tau=d["tau"], loglen=np.log(np.array([max(ln.get(i, 0), 1) for i in d["ids"]], float)))
    n0, c1, c2 = CONDS(t)
    for s in NAME:
        m = d["fam"] == s
        if not m.any(): continue
        e = dict(b=d["b"], n_drafts=int(m.sum()))
        for lab, c in (("criteria", c1), ("emphasis", c2)):
            pid0 = {p: i for i, p in zip(np.flatnonzero(m & (d["cond"] == n0)), d["pid"][m & (d["cond"] == n0)])}; pid1 = {p: i for i, p in zip(np.flatnonzero(m & (d["cond"] == c)), d["pid"][m & (d["cond"] == c)])}
            both = sorted(set(pid0) & set(pid1)); i0 = np.array([pid0[p] for p in both], int); i1 = np.array([pid1[p] for p in both], int)
            if len(both) < 10: continue
            e[lab] = dict(n=len(both), **{k: ci(v[i1] - v[i0]) for k, v in V.items()}, shortfall_zd=ci((d["zd"][i1] - d["zd"][i0]) - d["b"] * (d["a"][i1] - d["a"][i0])))
        k0 = m & (d["cond"] == n0); e["neutral_level"] = {k: float(np.nanmean(v[k0])) for k, v in V.items() if k != "loglen"}
        res.setdefault(s, {})[t] = e
json.dump(res, open(OUT, "w"), indent=1)
f3 = lambda x: "%+.2f [%+.2f, %+.2f]" % tuple(x)
for lab in ("criteria", "emphasis"):
    print(f"\n=== {lab} stated minus neutral instruction, mean over tasks of the per-prompt difference (tasks with the sign shown / tasks)")
    print("%-42s %2s | %-14s %-14s %-14s %-14s | %s" % ("model", "T", "stated five", "articulated a", "full model z_d", "tacit tau", "length ratio"))
    for s, by in res.items():
        tt = [t for t in by if lab in by[t]]
        if not tt: continue
        g = lambda k: np.array([by[t][lab][k][0] for t in tt]); sig = lambda k, sgn: sum((by[t][lab][k][1] > 0) if sgn > 0 else (by[t][lab][k][2] < 0) for t in tt)
        print("%-42s %2d | %+.2f (%d up)   %+.2f (%d up)   %+.2f (%d up)   %+.2f (%d down) | %.2f" % (NAME[s], len(tt), g("stated").mean(), (g("stated") > 0).sum(), g("a").mean(), (g("a") > 0).sum(), g("zd").mean(), (g("zd") > 0).sum(),
              g("tau").mean(), (g("tau") < 0).sum(), float(np.exp(g("loglen").mean()))) + "   | interval excludes zero: a up %d, tau down %d, tau up %d" % (sig("a", 1), sig("tau", -1), sig("tau", 1)))
print("\nby task, emphasis minus neutral, tacit value tau:"); print("%-42s " % "" + " ".join("%8s" % t[:8] for t in T))
for s, by in res.items(): print("%-42s " % NAME[s] + " ".join(("%+8.2f" % by[t]["emphasis"]["tau"][0]) if t in by and "emphasis" in by[t] else "%8s" % "" for t in T))
print("wrote", OUT)
