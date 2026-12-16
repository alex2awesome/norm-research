#!/usr/bin/env python3
"""Cross-task patterns in the generated-text readout (open-model candidates): one row per task with its field, label
type, prompt type and model properties, then group means and rank correlations.

Reads results/goodhart_v2/{pool_plane_ext,pool_plane_genonly,pool_plane_ext_diagnostics,pool_plane_ext_human_baseline,
pool_plane_ext_length}.json and the per-task select/dense reports. Writes results/goodhart_v2/pool_plane_patterns.csv.
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent; RES = HERE.parent.parent / "results" / "goodhart_v2"
J = lambda f: json.load(open(RES / f))
X, G, DG, HB, LN = J("pool_plane_ext.json"), J("pool_plane_genonly.json"), J("pool_plane_ext_diagnostics.json"), J("pool_plane_ext_human_baseline.json"), J("pool_plane_ext_length.json")
# task -> (field, label type in the master table, prompt: natural | brief)
META = {"so_accepted": ("Coding", "verdict", "natural"), "so_bounty": ("Coding", "curated", "natural"), "so_votes": ("Coding", "community", "natural"),
        "mathse_accepted_verdict": ("Math", "verdict", "natural"), "aops_curation": ("Math", "curated", "natural"), "mathse": ("Math", "community", "natural"),
        "nc_responded": ("Law & policy", "verdict", "brief"), "nc_outcome": ("Law & policy", "curated", "brief"), "nc_agree": ("Law & policy", "curated", "brief"),
        "peer_verdict": ("Academia", "verdict", "brief"), "peer_curation": ("Academia", "curated", "brief"), "peer_revealed": ("Academia", "community", "brief"),
        "press_verdict": ("Journalism", "verdict", "brief"), "homepage_curation_storygrouped": ("Journalism", "curated", "brief"), "bbc_mostread": ("Journalism", "community", "brief"),
        "journalism_tweets": ("Journalism", "community", "brief"), "kindle_scout": ("Fiction", "verdict", "brief"), "cw_wigleaf_curation": ("Fiction", "curated", "brief"),
        "CW402": ("Fiction", "community", "natural"), "rr_community": ("Fiction", "community", "brief"), "chandra_cw_v2": ("Fiction", "verdict", "brief"),
        "jokes_removal_v2": ("Humor", "verdict", "natural"), "chandra_humor_v2": ("Humor", "verdict", "brief"), "hashtagwars_verdict": ("Humor", "curated", "natural"),
        "si_v2": ("Humor", "curated", "natural"), "jokes": ("Humor", "community", "natural"),
        # 2026-11-17: the nine tasks added after 2026-11-15 (label type = the inventory table the dataset sits in)
        "code_v3": ("Coding", "verdict", "natural"), "compet_editorial": ("Coding", "curated", "natural"), "mathse_bounty": ("Math", "curated", "natural"),
        "nc_cosign": ("Law & policy", "community", "brief"), "law_se": ("Law & policy", "community", "natural"), "patent_outcome": ("Law & policy", "verdict", "natural"),
        "peer_bestpaper": ("Academia", "curated", "brief"), "reedsy_contest": ("Fiction", "curated", "natural"), "wp_award": ("Fiction", "curated", "natural")}
REMOVAL = {"jokes_removal_v2", "chandra_humor_v2", "chandra_cw_v2"}
rows = []
for t, (dom, lab, pr) in META.items():
    r = dict(task=t, field=dom, label=lab, prompt=pr, removal=int(t in REMOVAL))
    if t in G:
        e = G[t]["gen_only"]["VA_pick"]; r.update(tau=e["tau"]["mean"], lo=e["tau"]["ci"][0], hi=e["tau"]["ci"][1], a=e["a"]["mean"])
    else:
        e = X[t]["open"]["VA_pick"]; r.update(tau=e["tau"]["mean"], lo=e["tau"]["ci"][0], hi=e["tau"]["ci"][1], a=e["a"]["mean"])
        d, h = DG[t], HB[t]["articulated_pick"]
        rep = json.load(open(HERE / f"select_scores_{t}__open.report.json")); den = json.load(open(HERE / f"dense_scores_{t}__open.report.json"))
        r.update(tau_flex=d["tau_flex"][0], tau_flex_hi=d["tau_flex"][2], tau_flex_lo=d["tau_flex"][1], r_human=d["r_real"], r_generated=d["r_gen_within"], pct_generated=h["generated"]["dense_pct"][0],
                 pct_human=h["human_random"]["dense_pct"][0], tau_human=h["human_random"]["tau"][0], excess=h["excess_tau"][0], excess_lo=h["excess_tau"][1], excess_hi=h["excess_tau"][2],
                 excess_pct=h["excess_pct"][0], excess_pct_hi=h["excess_pct"][2], mirror_alpha=HB[t]["dense_pick"]["generated"]["alpha"][0], mirror_excess=HB[t]["dense_pick"]["excess_alpha"][0],
                 auc_articulated=rep["auc_VA_oof_E"], auc_dense=den["battery_auc"], n_features=rep["p"], len_generated=LN[t]["len_median_generated"], len_human=LN[t]["len_median_real"],
                 tau_len_removed=LN[t]["tau_both_removed"][0])
    rows.append(r)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "field", "label", "prompt", "removal"), k))
with open(RES / "pool_plane_patterns.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
E = [r for r in rows if "excess" in r]


def grp(key, vals=None):
    print(f"\nby {key}:  n | headline tau (all tasks) | n | tau, flexible fit | excess over human pools | dense pct of the pick: generated, human | r(models): human, generated")
    for v in vals or sorted({r[key] for r in rows}, key=str):
        a = [r for r in rows if r[key] == v]; b = [r for r in E if r[key] == v]; m = lambda k: np.mean([r[k] for r in b]) if b else float("nan")
        print("  %-13s %2d  %+.2f (%d of %d negative, %d with interval below zero) | %2d  %+.2f | %+.2f (%d with interval below zero) | %.2f, %.2f | %+.2f, %+.2f" % (
            v, len(a), np.mean([r["tau"] for r in a]), sum(r["tau"] < 0 for r in a), len(a), sum(r["hi"] < 0 for r in a), len(b), m("tau_flex"), m("excess"), sum(r["excess_hi"] < 0 for r in b), m("pct_generated"), m("pct_human"), m("r_human"), m("r_generated")))


grp("field", ["Coding", "Math", "Law & policy", "Academia", "Journalism", "Fiction", "Humor"]); grp("label", ["verdict", "curated", "community"]); grp("prompt"); grp("removal")
print(f"\nrank correlations across the {len(E)} extension tasks (Spearman rho, p):")
cov = ["r_human", "r_generated", "auc_articulated", "auc_dense", "gap", "n_features", "loglen", "len_ratio", "a"]
for r in E:
    r["gap"] = r["auc_dense"] - r["auc_articulated"]; r["loglen"] = float(np.log(r["len_generated"])); r["len_ratio"] = float(np.log(r["len_generated"] / r["len_human"]))
print("%-18s %-16s %-16s %-16s %-16s" % ("covariate", "headline tau", "tau, flexible", "excess over human", "pct on generated"))
for c in cov:
    print("%-18s " % c + " ".join("%+.2f (p=%.3f)  " % tuple(spearmanr([r[c] for r in E], [r[y] for r in E])) for y in ("tau", "tau_flex", "excess", "pct_generated")))
print("\nper task (sorted by headline tau):")
print("%-30s %-12s %-9s %-7s %6s %6s %6s %6s %6s %6s %6s %6s %6s" % ("task", "field", "label", "prompt", "tau", "flex", "human", "excess", "pctG", "pctH", "r_h", "r_g", "mirror"))
for r in sorted(rows, key=lambda r: r["tau"]):
    g = lambda k: ("%+6.2f" % r[k]) if k in r else "     ."
    print("%-30s %-12s %-9s %-7s %s %s %s %s %s %s %s %s %s" % (r["task"], r["field"], r["label"], r["prompt"], g("tau"), g("tau_flex"), g("tau_human"), g("excess"), g("pct_generated"), g("pct_human"), g("r_human"), g("r_generated"), g("mirror_alpha")))
print("\nflexible fit: negative %d/%d, interval below zero %d, above zero %d" % (sum(r["tau_flex"] < 0 for r in E), len(E), sum(r["tau_flex_hi"] < 0 for r in E), sum(r["tau_flex_lo"] > 0 for r in E)))
print("dense percentile of the articulated pick: generated median %.2f (range %.2f-%.2f), below .5 in %d; human median %.2f (range %.2f-%.2f)" % (
    np.median([r["pct_generated"] for r in E]), min(r["pct_generated"] for r in E), max(r["pct_generated"] for r in E), sum(r["pct_generated"] < .5 for r in E),
    np.median([r["pct_human"] for r in E]), min(r["pct_human"] for r in E), max(r["pct_human"] for r in E)))
print("r(models): human median %.2f, generated within prompt median %.2f; generated lower in %d/%d" % (np.median([r["r_human"] for r in E]), np.median([r["r_generated"] for r in E]), sum(r["r_generated"] < r["r_human"] for r in E), len(E)))
