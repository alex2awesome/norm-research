#!/usr/bin/env python3
"""Build the ALL-TASKS selection-regret appendix table (Table 3 contains
only the five individually significant tasks) from every
results/rung1_selection_regret_<cell>.json, plus the family-wise sign test.
Prints LaTeX rows + summary; writes results/rung1_appendix_table.json."""
import glob, json, os
import numpy as np
from scipy.stats import binomtest
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LABEL = {
 "peer_revealed": "peer review: citations", "peer_verdict": "peer review: accept/reject",
 "peer_curation": "peer review: spotlight", "mathse_accepted_verdict": "math.SE: accepted answers",
 "mathse_vote_score": "math.SE: answer votes", "cw_community": "creative writing: upvotes",
 "jokes_community": "humor: joke upvotes", "hashtagwars_verdict": "humor: \\#HashtagWars picks",
 "press_verdict": "journalism: editorial pickup", "nc_responded": "N\\&C: received response",
 "nc_outcome": "N\\&C: rule change", "nc_agree": "N\\&C: cosigner agreement",
 "cap_finalist": "humor: caption finalist$^{\\dagger}$", "cap_crowd": "humor: caption crowd$^{\\dagger}$",
 "aops_curation": "math: AoPS editorial approach", "code_v3": "code: GitHub PR merged",
}
rows = []
for f in sorted(glob.glob(os.path.join(R, "rung1_selection_regret_*.json"))):
    d = json.load(open(f)); p = d["point"]
    cell = d["cell"]
    mode = d.get("mode") or ("pairwise" if "n_pairs" in p else "grouped")
    n_unit = p.get("n_pairs") if mode == "pairwise" else p.get("n_decidable", d.get("n_decidable"))
    rows.append(dict(cell=cell, label=LABEL.get(cell, cell), mode=mode, n=n_unit,
                     n_E=d["n_E"], n_groups=d["n_groups"],
                     hit_bank=p["hit_bank"], hit_dense=p["hit_dense"], hit_random=p.get("hit_random"),
                     regret=p["regret"], ci=d["regret_ci95"], p_gt_0=d["regret_p_gt_0"],
                     swap=p["swap_rate"], dw=p["dense_wins_on_disagree"], bw=p["bank_wins_on_disagree"]))
rows.sort(key=lambda r: -r["regret"])
def f3(x): return f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")
def g3(x): return "---" if x is None else f"{x:.3f}".lstrip("0")
tex = []
for r in rows:
    sig = "$^{*}$" if (r["ci"][0] > 0 or r["ci"][1] < 0) else ""
    unit = f"{r['n']:,}" + (" pairs" if r["mode"] == "pairwise" else " groups")
    tex.append(f"{r['label']}{sig} & {r['mode']} & {unit} & {g3(r['hit_bank'])} & {g3(r['hit_dense'])} & {g3(r['hit_random'])} & "
               f"{f3(r['regret'])} & [{f3(r['ci'][0])}, {f3(r['ci'][1])}] & {r['swap']:.2f} & {r['dw']}:{r['bw']} \\\\")
n = len(rows); npos = sum(r["regret"] > 0 for r in rows); nneg = sum(r["regret"] < 0 for r in rows); nz = n - npos - nneg
nsig = sum(1 for r in rows if r["ci"][0] > 0); nsigneg = sum(1 for r in rows if r["ci"][1] < 0)
bt = binomtest(npos, npos + nneg, 0.5, alternative="greater") if (npos + nneg) else None
print("\n".join(tex))
print(f"\nN={n} cells: regret>0 in {npos}, <0 in {nneg}, =0 in {nz}; CI excludes 0 (positive) in {nsig}, (negative) in {nsigneg}")
if bt: print(f"sign test (positive vs negative, ties dropped): p={bt.pvalue:.4f}")
json.dump({"rows": rows, "n": n, "n_pos": npos, "n_neg": nneg, "n_zero": nz, "n_sig_pos": nsig,
           "n_sig_neg": nsigneg, "sign_test_p": bt.pvalue if bt else None}, open(os.path.join(R, "rung1_appendix_table.json"), "w"), indent=1)
print("RUNG1_APPENDIX_TABLE_DONE")
