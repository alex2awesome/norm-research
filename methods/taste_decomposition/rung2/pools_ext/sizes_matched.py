#!/usr/bin/env python3
"""Generator size ladder: pairs of texts with the same criteria score (2026-11-18).

Question: two texts written for the same prompt by two different generators receive the same score from the articulated
model. Which does the dense model prefer? This is "what is left over at equal articulated value", measured without human
items: both scores are used raw (the articulated model's probability, the dense model's probability); no axis, slope or
unit is taken from human rows.

Per task, prompt (the first 50 pools) and pair of generators: every cross pair of candidates whose raw articulated scores
differ by at most CAL x s.d. (the s.d. of the raw articulated score among the task's generated candidates). The first
generator wins a pair if the dense model scores its text higher (tie = 0.5). Each (prompt, generator pair) with at least one
matched pair counts once (the mean over its matched pairs). Bootstrap over prompts within tasks; tasks weigh equally.
  matched     win share at equal criteria score (0.5 = no difference)
  unmatched   win share over all cross pairs of the same prompts (the dense model's overall preference)

  python3 sizes_matched.py [--cal 0.1] -> ../../results/goodhart_v2/pool_plane_sizes_matched.json
"""
import argparse, json, sys
from itertools import combinations
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "fusion")); sys.path.insert(0, str(HERE))
import gen_spec as G
from sizes_readout_lib import TASKS, FAM, load
ap = argparse.ArgumentParser(); ap.add_argument("--cal", type=float, default=.1); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--no-copies", action="store_true")  # drop candidates that reproduce the human original of their prompt (copies_of_human_original.json)
ap.add_argument("--five", action="store_true")      # only the five instruction conditions every generator shares (drops the sixth sample: temperature 1.3 for open models, a second plain sample for closed ones)
a = ap.parse_args()
rng = np.random.default_rng(7); GEN = list(FAM)
CLOSED = {f for f in FAM if FAM[f][0] in ("Claude", "OpenAI")}; SMALL = {f for f in FAM if (f not in CLOSED and FAM[f][1] <= 8) or (f in CLOSED and FAM[f][1] == 1)}
group = lambda f: ("closed" if f in CLOSED else "open") + "_" + ("small" if f in SMALL else "large"); GROUPS = ["open_small", "open_large", "closed_small", "closed_large"]
LINES = ["Qwen 2.5", "Llama 3", "Gemma 3", "Phi-4", "Claude", "OpenAI"]
gi = {g: i for i, g in enumerate(GEN)}; nG = len(GEN)
# per task: arrays [pool, g1, g2] of the win share of g1 over g2 (nan = no matched pair), matched and unmatched; counts
cells = {}; stats = dict(pairs=0, matched=0, gap=[])
for t, ps in TASKS.items():
    d = load(t)
    if d is None: continue
    pools = [p["pool_id"] for p in G.load_pools(ps)[:50]]; A, D, fam, pid = d["A"], d["D"], d["fam"], d["pid"]
    gen = np.isin(fam, GEN) & np.isin(pid, pools)
    if a.five: gen &= ~np.isin(d["cond"], ["hightemp", "plain_b"])
    if a.no_copies: gen &= ~np.isin(d["ids"], list(json.load(open(HERE / "copies_of_human_original.json"))))
    cal = a.cal * A[gen].std()
    Wm = np.full((len(pools), nG, nG), np.nan); Wu = np.full((len(pools), nG, nG), np.nan)
    for k, p in enumerate(pools):
        ix = {g: np.flatnonzero(gen & (pid == p) & (fam == g)) for g in GEN}
        for g1, g2 in combinations([g for g in GEN if len(ix[g])], 2):
            dA = A[ix[g1]][:, None] - A[ix[g2]][None, :]; dD = D[ix[g1]][:, None] - D[ix[g2]][None, :]; win = (dD > 0) + .5 * (dD == 0); M = np.abs(dA) <= cal
            i, j = gi[g1], gi[g2]; Wu[k, i, j] = win.mean(); Wu[k, j, i] = 1 - win.mean(); stats["pairs"] += M.size; stats["matched"] += int(M.sum())
            if M.any(): Wm[k, i, j] = win[M].mean(); Wm[k, j, i] = 1 - win[M].mean(); stats["gap"].append(float(np.abs(dA[M]).mean() / A[gen].std()))
    cells[t] = (Wm, Wu)
nm = lambda x, ax=None: np.nanmean(x, axis=ax)


def per_gen(W, sel=None):
    """mean over opponents and prompts, per task, then over tasks -> one value per generator"""
    out = []
    for t, (Wm, Wu) in W.items():
        X = Wm if sel is None else Wm[sel[t]]
        with np.errstate(all="ignore"): out.append(nm(nm(X, 2), 0))                 # [g]: over opponents, then prompts
    with np.errstate(all="ignore"): return nm(np.array(out), 0)


def block(W, rows, cols, sel=None):
    out = []
    for t, (Wm, Wu) in W.items():
        X = Wm if sel is None else Wm[sel[t]]
        with np.errstate(all="ignore"): out.append(nm(X[:, rows][:, :, cols]))
    with np.errstate(all="ignore"): return float(nm(np.array(out)))


M = {t: (v[0], v[1]) for t, v in cells.items()}; U = {t: (v[1], v[0]) for t, v in cells.items()}
pg, pu = per_gen(M), per_gen(U); boots = []
gidx = {g: [gi[f] for f in GEN if group(f) == g] for g in GROUPS}; lidx = {l: [gi[f] for f in GEN if FAM[f][0] == l] for l in LINES}
bg = {(r, c): [] for r in GROUPS for c in GROUPS if r != c}; bl = {(r, c): [] for r in LINES for c in LINES if r != c}
for _ in range(a.boot):
    sel = {t: rng.integers(0, len(v[0]), len(v[0])) for t, v in cells.items()}; boots.append(per_gen(M, sel))
    for (r, c) in bg: bg[(r, c)].append(block(M, gidx[r], gidx[c], sel))
    for (r, c) in bl: bl[(r, c)].append(block(M, lidx[r], lidx[c], sel))
boots = np.array(boots); lo, hi = np.nanpercentile(boots, 2.5, 0), np.nanpercentile(boots, 97.5, 0)
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
res = dict(caliper_sd=a.cal, share_of_cross_pairs_matched=stats["matched"] / stats["pairs"], mean_gap_in_matched_pairs_sd=float(np.mean(stats["gap"])), n_tasks=len(cells),
           generators={f: dict(line=FAM[f][0], label=FAM[f][2], group=group(f), matched=[float(pg[gi[f]]), float(lo[gi[f]]), float(hi[gi[f]])], unmatched=float(pu[gi[f]])) for f in GEN},
           groups={f"{r}>{c}": [block(M, gidx[r], gidx[c])] + ci(bg[(r, c)]) + [block(U, gidx[r], gidx[c])] for (r, c) in bg},
           lines={f"{r}>{c}": [block(M, lidx[r], lidx[c])] + ci(bl[(r, c)]) + [block(U, lidx[r], lidx[c])] for (r, c) in bl},
           per_task={t: {f: float(x) for f, x in zip(GEN, per_gen({t: M[t]}))} for t in cells})
ci_ = [gi[f] for f in GEN if f in CLOSED]; oi_ = [gi[f] for f in GEN if f not in CLOSED]; res["closed_over_open_by_task"] = {}
for t, (Wm, Wu) in cells.items():
    with np.errstate(all="ignore"): pm = np.array([nm(Wm[k][ci_][:, oi_]) for k in range(len(Wm))]); pu_ = np.array([nm(Wu[k][ci_][:, oi_]) for k in range(len(Wu))])
    pm = pm[~np.isnan(pm)]; bs = [rng.choice(pm, len(pm)).mean() for _ in range(a.boot)]
    res["closed_over_open_by_task"][t] = dict(matched=[float(pm.mean())] + ci(bs), unmatched=float(np.nanmean(pu_)), n_prompts=int(len(pm)))
suffix = ("" if a.cal == .1 else f"_cal{a.cal:g}") + ("_five" if a.five else "") + ("_nocopies" if a.no_copies else "")
json.dump(res, open(HERE.parent.parent / "results" / "goodhart_v2" / f"pool_plane_sizes_matched{suffix}.json", "w"), indent=1)
print(f"caliper {a.cal} s.d. of the raw articulated score: {100 * res['share_of_cross_pairs_matched']:.1f}% of cross pairs matched; mean gap inside matched pairs {res['mean_gap_in_matched_pairs_sd']:.3f} s.d.; tasks {len(cells)}\n")
print("%-9s %-13s %-22s %s" % ("line", "model", "matched win share", "unmatched"))
for l in LINES:
    for f in sorted((f for f in GEN if FAM[f][0] == l), key=lambda f: FAM[f][1]):
        g = res["generators"][f]; print("%-9s %-13s %.3f [%.3f, %.3f]   %.3f" % (l, FAM[f][2], *g["matched"], g["unmatched"]))
print("\nsize groups, row beats column at equal criteria score (unmatched in brackets):")
for r in GROUPS: print("  %-13s " % r + "  ".join("%-13s %.2f [%.2f,%.2f] (%.2f)" % (c, *res["groups"][f"{r}>{c}"]) for c in GROUPS if c != r))
print("\nclosed over open at equal criteria score, by task:"); [print("  %-32s %.2f [%.2f, %.2f]  unmatched %.2f" % (t, *v["matched"], v["unmatched"])) for t, v in res["closed_over_open_by_task"].items()]
print("\nfamilies, row beats column at equal criteria score:")
print("  %-9s " % "" + " ".join("%9s" % c for c in LINES))
for r in LINES: print("  %-9s " % r + " ".join("%9s" % ("" if c == r else "%.2f" % res["lines"][f"{r}>{c}"][0]) for c in LINES))
