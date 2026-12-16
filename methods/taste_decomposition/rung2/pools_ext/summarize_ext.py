#!/usr/bin/env python3
"""One table of the generated-text preference-plane readout over every task that has pools.

Rows: the first three pools (results/goodhart_v2/pool_plane_genonly.json) and every task of the pool
extension (pool_plane_ext.json). Columns: pools, the articulated model's pick (articulated value,
tacit value with its 95% interval), the dense model's pick, and the two checks of the port (held-out
AUC of the refitted articulated model; dense AUC on held-out human rows against the registered value).

  python3 summarize_ext.py [open|codex|qwen14b|phi4]   -> prints a table, writes results/goodhart_v2/pool_plane_all_<set>.csv
"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE.parent.parent / "results" / "goodhart_v2"
SET = sys.argv[1] if len(sys.argv) > 1 else "open"
LEG = {"CW402": ("Story upvotes (WritingPrompts)", "Fiction"), "jokes": ("Joke upvotes (r/Jokes)", "Humor"), "mathse": ("Math.SE answer votes", "Math")}
NAME = {"peer_verdict": "ICLR accept/reject", "press_verdict": "Editorial pickup (press releases)", "hashtagwars_verdict": "#HashtagWars staff picks",
        "aops_curation": "AoPS editorial approach", "nc_responded": "N&C: received a response", "nc_outcome": "N&C: rule change made",
        "nc_agree": "N&C: agency agreed", "peer_curation": "Spotlight/oral pick", "peer_revealed": "Citation percentile",
        "so_accepted": "Stack Overflow accepted answer", "so_votes": "Stack Overflow answer votes", "so_bounty": "Stack Overflow bounty award",
        "mathse_accepted_verdict": "Math.SE accepted answer", "bbc_mostread": "BBC most-read", "journalism_tweets": "Tweet engagement",
        "homepage_curation_storygrouped": "Homepage placement", "cw_wigleaf_curation": "Wigleaf Top 50", "kindle_scout": "Kindle Scout publisher accept",
        "rr_community": "RoyalRoad follower count", "chandra_cw_v2": "Macro-norm removals (4 long-form subs)", "jokes_removal_v2": "r/Jokes moderator removal",
        "chandra_humor_v2": "Macro-norm removals (5 humor subs)", "si_v2": "Style Invitational tiers",
        "nc_cosign": "N&C: comment co-signing", "mathse_bounty": "Math.SE bounty award", "peer_bestpaper": "Best-paper award",
        "code_v3": "GitHub PR merged", "law_se": "Law.SE accepted answer", "reedsy_contest": "Reedsy contest shortlist",
        "compet_editorial": "Competition editorial approach", "wp_award": "WritingPrompts awards", "patent_outcome": "Patent granted"}
ORDER = ["Coding", "Math", "Law & policy", "Academia", "Journalism", "Fiction", "Humor"]
rows = []
if SET == "open":
    G = json.load(open(RES / "pool_plane_genonly.json"))
    for k, (nm, dom) in LEG.items():
        e = G[k]["gen_only"]; rows.append(dict(task=nm, key=k, domain=dom, pools=e.get("n_pools", ""), va_a=e["VA_pick"]["a"]["mean"], va_tau=e["VA_pick"]["tau"]["mean"],
                                               lo=e["VA_pick"]["tau"]["ci"][0], hi=e["VA_pick"]["tau"]["ci"][1], d_a=e["dense_pick"]["a"]["mean"], d_tau=e["dense_pick"]["tau"]["mean"], auc_va="", dense="", wave="first three"))
X = json.load(open(RES / "pool_plane_ext.json"))
for k, r in X.items():
    if SET not in r:
        continue
    e = r[SET]; rep = {}; den = {}
    for tag in ("open", "codex"):
        f = HERE / f"select_scores_{k}__{tag}.report.json"; g = HERE / f"dense_scores_{k}__{tag}.report.json"
        if f.exists() and not rep: rep = json.load(open(f))
        if g.exists() and not den: den = json.load(open(g))
    rows.append(dict(task=NAME.get(k, k), key=k, domain=r["domain"], pools=e["n_pools"], va_a=e["VA_pick"]["a"]["mean"], va_tau=e["VA_pick"]["tau"]["mean"],
                     lo=e["VA_pick"]["tau"]["ci"][0], hi=e["VA_pick"]["tau"]["ci"][1], d_a=e["dense_pick"]["a"]["mean"], d_tau=e["dense_pick"]["tau"]["mean"],
                     auc_va=("%.3f" % rep["auc_VA_oof_E"]) if rep else "", dense=("%.3f / %.3f%s" % (den["battery_auc"], den["registered_heldout_auc"], " VOID" if den.get("battery_void") else "")) if den else "", wave="extension"))
rows.sort(key=lambda r: (ORDER.index(r["domain"]), r["task"]))
print(f"generator set: {SET}   ({len(rows)} tasks)")
print("%-13s %-40s %5s  %-28s %-14s %-7s %s" % ("domain", "task", "pools", "articulated pick: a, tacit [95% CI]", "dense pick: a, tacit", "VA AUC", "dense check / registered"))
for r in rows:
    print("%-13s %-40s %5s  %+.2f, %+.2f [%+.2f, %+.2f]      %+.2f, %+.2f   %-7s %s" % (r["domain"], r["task"][:40], r["pools"], r["va_a"], r["va_tau"], r["lo"], r["hi"], r["d_a"], r["d_tau"], r["auc_va"], r["dense"]))
neg = sum(r["va_tau"] < 0 for r in rows); sig = sum(r["hi"] < 0 for r in rows); pos = sum(r["lo"] > 0 for r in rows)
print(f"articulated pick's tacit value: negative in {neg} of {len(rows)} tasks; interval below zero in {sig}; interval above zero in {pos}")
with open(RES / f"pool_plane_all_{SET}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
