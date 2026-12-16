"""Where does each model's favorite fall in the OTHER model's ranking? 35 tasks, pools of generated candidates of one prompt (the pools of human_baseline_ext.py and
human_baseline_first3.py, i.e. panel a of the consequences figure), and pools of 12 human-written rows drawn at random. Written 2026-11-30 for the sentence in the paper's
Goodhart section ("on average the full model's favorite sits at the ... percentile of the articulated model's ranking").

  python3 favorite_cross_rank.py  -> ../../results/goodhart_v2/favorite_cross_rank_35tasks.json
"""
import csv, json, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; R2 = HERE.parent
sys.path.insert(0, str(R2)); sys.path.insert(0, str(R2.parent / "fusion")); sys.path.insert(0, str(HERE))
import goodhart_pool_readout as GP, goodhart_v2_pools as VP, tasks2 as T2
csv.field_size_limit(10 ** 9)
RES = R2.parent / "results" / "goodhart_v2"; H = json.load(open(RES / "pool_plane_ext_human_baseline.json")); F3 = json.load(open(RES / "pool_plane_first3_human_baseline.json"))
rng = np.random.default_rng(20261130); NP_ = 4000
pct = lambda v, j: (v < v[j]).mean() + .5 * (v == v[j]).mean()              # share of the pool the other model scores lower (ties one half); 0.5 = a text picked at random


def both(P, A, D, w=None):
    x = np.array([pct(D[ix], np.argmax(A[ix])) for ix in P]); y = np.array([pct(A[ix], np.argmax(D[ix])) for ix in P])
    if w is not None: x = np.bincount(w, x) / np.bincount(w); y = np.bincount(w, y) / np.bincount(w)
    return float(x.mean()), float(y.mean())


def human(A, D, ri, k):
    M = np.array([rng.choice(ri, k, replace=False) for _ in range(NP_)]); return both(list(M), A, D)


out = {}; DEV = {}
for t in H:
    fa, fd = HERE / f"select_scores_{t}__open.csv", HERE / f"dense_scores_{t}__open.csv"
    A_ = {r["id"]: r for r in csv.DictReader(open(fa))}; D_ = {r["id"]: float(r["dense_prob"]) for r in csv.DictReader(open(fd))}
    ids = [i for i in A_ if i in D_]; fam = np.array([A_[i]["family"] for i in ids]); pid = np.array([A_[i]["pool_id"] for i in ids]); real = fam == "real"; g = ~real
    ar = np.array([float(A_[i]["bank_score"]) for i in ids]); dr = np.array([D_[i] for i in ids])
    if t in T2.REG and T2.get(t).get("flip"): dr = 1 - dr
    P = [np.flatnonzero((pid == u) & g) for u in np.unique(pid[g])]; P = [ix for ix in P if len(ix) >= 2]; K = int(np.median([len(ix) for ix in P]))
    uf = T2.get(t).get("unit") if t in T2.REG else None
    U = np.array([(uf(pid[ix[0]]) if uf else pid[ix[0]].split("__s")[0] if t == "hashtagwars_verdict" else pid[ix[0]]) for ix in P]); _, inv = np.unique(U, return_inverse=True)
    gx, gy = both(P, ar, dr, inv); hx, hy = human(ar, dr, np.flatnonzero(real), K)
    DEV[t] = gx - H[t]["articulated_pick"]["generated"]["dense_pct"][0]
    out[t] = dict(K=K, n=len(P), gen_art_pick_in_full=gx, gen_full_pick_in_art=gy, hum_art_pick_in_full=hx, hum_full_pick_in_art=hy)
for name, cfg in GP.SETS.items():
    if name == "CW150": continue
    z = np.load(R2 / f"goodhart_pool_ladder_{cfg['cell']}.npz", allow_pickle=True); pts = json.load(open(R2 / f"goodhart_pool_ladder_{cfg['cell']}.points.json"))
    jall = [i for i, p in enumerate(pts) if p["k"] == max(q["k"] for q in pts)][0]
    ids, src = [str(i) for i in z["ids"]], [str(s) for s in z["src"]]; rowmap = {i: r for r, (i, s) in enumerate(zip(ids, src)) if s == cfg["src"]}
    dense = {r[cfg["key"]]: float(r[cfg["dense"][1]]) for r in csv.DictReader(open(R2 / cfg["dense"][0]))}
    rows = list({r[cfg["key"]]: r for r in csv.DictReader(open(R2 / cfg["pool"])) if r["family"] != "llama8b" and r[cfg["key"]] in dense and r[cfg["key"]] in rowmap}.values())
    A = np.array([z["S"][rowmap[r[cfg["key"]]]] for r in rows])[:, jall]; D = np.array([dense[r[cfg["key"]]] for r in rows])
    real = np.array([r["family"] == "real" for r in rows]); pid = np.array([r[cfg["pid"]] for r in rows])
    P = [np.flatnonzero((pid == u) & ~real) for u in np.unique(pid[~real])]; P = [ix for ix in P if len(ix) >= 2]
    gx, gy = both(P, A, D); hx, hy = human(A, D, np.flatnonzero(real), 12)
    DEV[name] = gx - F3[name]["generated"]["dense_pct"][0]
    out[name] = dict(K=12, n=len(P), gen_art_pick_in_full=gx, gen_full_pick_in_art=gy, hum_art_pick_in_full=hx, hum_full_pick_in_art=hy)
assert len(out) == 35
print('largest difference from the stored percentile of the articulated pick: %.4f (%s); tasks differing by more than 1e-6: %d' % (max(map(abs, DEV.values())), max(DEV, key=lambda k: abs(DEV[k])), sum(abs(v) > 1e-6 for v in DEV.values())))
KS = ["gen_art_pick_in_full", "gen_full_pick_in_art", "hum_art_pick_in_full", "hum_full_pick_in_art"]; M = np.array([[out[t][k] for k in KS] for t in out]); bs = M[rng.integers(0, 35, (10000, 35))].mean(1)
print("35 tasks; pool size (median over prompts) by task: %s" % sorted(set(v["K"] for v in out.values())))
for j, k in enumerate(KS): print("%-22s mean %.3f (%.3f to %.3f) | tasks above .5: %d of 35 | min %.2f max %.2f" % (k, M[:, j].mean(), *np.percentile(bs[:, j], [2.5, 97.5]), (M[:, j] > .5).sum(), M[:, j].min(), M[:, j].max()))
d = M[:, :2] - M[:, 2:]; bd = d[rng.integers(0, 35, (10000, 35))].mean(1)
for j, k in enumerate(("generated minus human, articulated pick in full ranking", "generated minus human, full pick in articulated ranking")): print("%-58s %+.3f (%+.3f to %+.3f) | tasks below 0: %d of 35" % (k, d[:, j].mean(), *np.percentile(bd[:, j], [2.5, 97.5]), (d[:, j] < 0).sum()))
for t in ("CW402", "jokes", "mathse"): print(t, {k: round(out[t][k], 3) for k in KS})
json.dump(dict(definition="percentile = share of the pool the other model scores lower, ties one half; 0.5 = a text picked at random; 12 texts: top = 0.958", tasks=out,
               mean={k: [float(M[:, j].mean()), *[float(x) for x in np.percentile(bs[:, j], [2.5, 97.5])]] for j, k in enumerate(KS)}), open(sys.argv[1] if len(sys.argv) > 1 else RES / "favorite_cross_rank_35tasks.json", "w"), indent=1)
