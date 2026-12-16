import json, os, sys, csv
import numpy as np
P = "/Users/spangher/Projects/stanford-research/norm-research/methods/taste_decomposition/rung2/pools_ext"; os.chdir(P); sys.path.insert(0, P); sys.path.insert(0, os.path.dirname(P))
R = json.load(open("../../results/goodhart_v2/pool_plane_poolsize_within_prompt.json"))
GEN = ["generated, open models, same prompt", "post-trained open (chat), mixed sources, same prompt"]; HUM = ["human, same context (all held-out rows)", "human, same context (reference rows)"]
print("k | tasks with both | mean generated (same tasks) | mean human | mean difference | generated lower in | intervals apart | all-task mean generated")
for k in ("2", "4", "6", "12"):
    g, h, apart, allg = [], [], 0, []
    for t, e in R.items():
        r = e["k"].get(k, {}); G = next((r[x] for x in GEN if x in r), None); H = next((r[x] for x in HUM if x in r), None)
        if G: allg.append(G["shortfall"])
        if G and H: g.append(G["shortfall"]); h.append(H["shortfall"]); apart += G["hi"] < H["lo"]
    g, h = np.array(g), np.array(h)
    print(f"{k:>2} | {len(g):2d} | {g.mean():+.3f} | {h.mean():+.3f} | {(g - h).mean():+.3f} | {(g < h).sum()} of {len(g)} | {apart} | {np.mean(allg):+.3f} ({len(allg)})")
print("\nper task at k=12 and k=6 (generated / human, clusters):")
for k in ("6", "12"):
    for t, e in R.items():
        r = e["k"].get(k, {}); G = next((r[x] for x in GEN if x in r), None); H = next(((x, r[x]) for x in HUM if x in r), None)
        if G and H: print(f"  k={k} {t:34s} gen {G['shortfall']:+.3f} [{G['lo']:+.3f},{G['hi']:+.3f}]  human {H[1]['shortfall']:+.3f} [{H[1]['lo']:+.3f},{H[1]['hi']:+.3f}] ({H[1]['n_clusters']} contexts; {'held-out' if 'held' in H[0] else 'reference'})")
# held-out human rows: are the full-model scores of the reference rows the ones in the preds files?
import sizes_readout_lib as L
csv.field_size_limit(10 ** 9); REPO = "/Users/spangher/Projects/stanford-research/norm-research/"
HELD = {"so_accepted": ("datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/split", "datasets/stackoverflow-votes/so_accepted/dense_standard_so_accepted_qtrunc/rm_out_seed42", "row_id"),
        "mathse_bounty": ("datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/split", "datasets/math-se/mathse_bounty/dense_standard_mathse_bounty/rm_out_seed42", "row_id"),
        "reedsy_contest": ("datasets/creative-writing/reedsy_prompts/dense_standard/split", "datasets/creative-writing/reedsy_prompts/dense_standard/rm_out_seed42_retrain20261115", "id")}
import tasks2 as T2
for t, (sd, rd, idk) in HELD.items():
    d = L.load(t, tags=("open",)); full = {}; lab = {}
    for s in ("eval", "test"):
        S = list(csv.DictReader(open(REPO + sd + f"/{s}.csv"))); Q = list(csv.DictReader(open(REPO + rd + f"/preds_{s}.csv")))
        for x, q in zip(S, Q): full[x[idk]] = float(q["prob"]); lab[x[idk]] = x["judgement"]
    ref = [(i, D) for i, D, r in zip(d["ids"], d["D"], d["real"]) if r]; m = [(full[i], D) for i, D in ref if i in full]
    x, y = np.array(m).T; flip = bool(t in T2.REG and T2.get(t).get("flip"))
    print(f"{t}: reference rows {len(ref)}, found in preds {len(m)}, corr(preds prob, plane D) {np.corrcoef(x, y)[0,1]:+.4f}, max abs diff {np.abs(x - y).max():.4f}, flip flag {flip}, labels {sorted(set(lab.values()))[:4]}")
