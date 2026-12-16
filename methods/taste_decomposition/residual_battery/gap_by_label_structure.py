"""H10 / H12 / H13 readouts (prereg notes/2026-09-22__gap-explanations-prereg-H10-H16.md).

All on the E rows of the frozen frames, articulated model refit with the paper's own
aggregator (fusion/direction1_mirror.fit_arm, imported).  Item covariates are joined from
the source corpora by the same keys the frames were built with, and every join reports its
match rate.  Descriptive readouts with group-paired bootstraps where a contrast is named.

  H10  gap by label-reliability tercile: N&C responded by n_labels (ICLR by reviewer std is
       already in iclr_disagreement.json)
  H12  within-group vs pooled gap on the tasks whose frame groups are real decision groups
       (question for Math.SE accepted, hashtag for HashtagWars); cross-task relative-vs-
       absolute contrast on the anatomy table
  H13  gap by item-year tercile on peer_verdict, peer_curation, nc_responded, nc_outcome,
       press_verdict
"""
from __future__ import annotations
import importlib.util, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

TD = Path(__file__).resolve().parents[1]
ROOT = TD.parents[1]
F = TD / "fusion" / "t0_rows"
R = TD / "results" / "residual_battery"
spec = importlib.util.spec_from_file_location("d1_mirror", TD / "fusion" / "direction1_mirror.py")
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def frame(task):
    z = np.load(F / f"{task}.npz", allow_pickle=True); meta = json.load(open(F / f"{task}.meta.json"))
    return dict(ids=np.array([str(i) for i in z["ids"]]), y=z["y"].astype(int), groups=z["groups"].astype(str),
                dense=z["dense"].astype(float), VA=z["VA_raw"].astype(float), family=meta["family"])


def va_oof(fr):
    r = M.fit_arm(fr["family"], fr["VA"], fr["dense"], fr["y"], fr["groups"])
    return r["_oof_VA_nl0"], r["VA_nl_mean"], r["VAT_nl_mean"]


def norm(s, n=None):
    s = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip())
    return s[:n] if n else s


def block(y, dense, va, mask):
    m = mask & ~np.isnan(va)
    if m.sum() < 60 or len(set(y[m])) < 2:
        return None
    t, v = roc_auc_score(y[m], dense[m]), roc_auc_score(y[m], va[m])
    return {"n": int(m.sum()), "pos": round(float(y[m].mean()), 3), "T": round(t, 3), "VA": round(v, 3), "gap": round(t - v, 3)}


def terciles(name, cov, y, dense, va, out, labels=("low", "mid", "high")):
    q = np.nanquantile(cov, [1 / 3, 2 / 3])
    masks = [cov <= q[0], (cov > q[0]) & (cov <= q[1]), cov > q[1]]
    out[name] = {}
    for lab, mk in zip(labels, masks):
        b = block(y, dense, va, mk & ~np.isnan(cov)); out[name][lab] = b
        if b: print(f"    {lab:6s} n={b['n']:5d} pos={b['pos']:.2f} T={b['T']:.3f} VA={b['VA']:.3f} gap={b['gap']:+.3f}")


results = {}

# ------------------------------------------------------------------ year joins (H13) and n_labels (H10)
def join_nc(task):
    d = pd.read_json(ROOT / "datasets/notice-and-comment/v4/nc_vat_sample.jsonl", lines=True)
    d = d.drop_duplicates("doc_id")
    return d.set_index(d.doc_id.astype(str))  # index from the DEDUPLICATED frame, not the original


for task in ["nc_responded", "nc_outcome"]:
    fr = frame(task); print(f"\n== {task} (n={len(fr['y'])})")
    oof, vanl, vat = va_oof(fr)
    d = join_nc(task)
    hit = pd.Series(fr["ids"]).isin(d.index).mean(); print(f"  doc_id join match rate {hit:.3f}")
    year = pd.Series(fr["ids"]).map(d["year"]).astype(float).values
    nl = pd.Series(fr["ids"]).map(d["n_labels"]).astype(float).values
    out = {"n": int(len(fr["y"])), "join_rate": float(hit), "T": float(roc_auc_score(fr["y"], fr["dense"])), "VA_nl": vanl}
    print("  H13 by year tercile:"); terciles("year", year, fr["y"], fr["dense"], oof, out, ("oldest", "middle", "newest"))
    if task == "nc_responded":
        print("  H10 by n_labels (label reliability):")
        out["n_labels"] = {}
        for v in sorted(set(nl[~np.isnan(nl)])):
            b = block(fr["y"], fr["dense"], oof, nl == v); out["n_labels"][str(int(v))] = b
            if b: print(f"    n_labels={int(v)} n={b['n']:5d} pos={b['pos']:.2f} T={b['T']:.3f} VA={b['VA']:.3f} gap={b['gap']:+.3f}")
    results[task] = out

for task, keyspec in [("peer_verdict", ("abstract", 200)), ("peer_curation", ("title_in_text", None))]:
    fr = frame(task); print(f"\n== {task} (n={len(fr['y'])})")
    oof, vanl, vat = va_oof(fr)
    if task == "peer_verdict":
        u = pd.read_csv(ROOT / "datasets/peer-review/unified_papers.csv.gz", usecols=["venue_key", "abstract", "year"])
        u = u[u.venue_key == "iclr"]; key = u.abstract.map(lambda s: norm(s, 200)); yr = pd.Series(u.year.values, index=key.values)
    else:
        o = pd.concat([pd.read_csv(ROOT / f"datasets/peer-review/oral_spotlight/{s}.csv.gz") for s in ("train", "eval", "test")])
        ttl = o.text.astype(str).str.extract(r"^TITLE:\s*(.*?)\s*\n\nABSTRACT:", flags=re.S)[0]
        yr = pd.Series(o.year.values, index=ttl.map(lambda s: norm(s)).values)
    yr = yr[~yr.index.duplicated()]
    year = pd.Series(fr["ids"]).map(yr).astype(float).values
    hit = float(np.mean(~np.isnan(year))); print(f"  year join match rate {hit:.3f}")
    out = {"n": int(len(fr["y"])), "join_rate": hit, "T": float(roc_auc_score(fr["y"], fr["dense"])), "VA_nl": vanl}
    print("  H13 by year tercile:"); terciles("year", year, fr["y"], fr["dense"], oof, out, ("oldest", "middle", "newest"))
    results[task] = out

fr = frame("press_verdict"); print(f"\n== press_verdict (n={len(fr['y'])})")
oof, vanl, vat = va_oof(fr)
p = pd.read_csv(ROOT / "datasets/press-releases/press_release_modeling_dataset.csv.gz", usecols=["press_release_id", "press_release_date"], low_memory=False)
p["press_release_id"] = p.press_release_id.astype(str); p = p.drop_duplicates("press_release_id").set_index("press_release_id")
year = pd.to_datetime(pd.Series(fr["ids"]).map(p.press_release_date), errors="coerce").dt.year.astype(float).values
hit = float(np.mean(~np.isnan(year))); print(f"  date join match rate {hit:.3f}")
out = {"n": int(len(fr["y"])), "join_rate": hit, "T": float(roc_auc_score(fr["y"], fr["dense"])), "VA_nl": vanl}
print("  H13 by year tercile:"); terciles("year", year, fr["y"], fr["dense"], oof, out, ("oldest", "middle", "newest"))
results["press_verdict"] = out

# ------------------------------------------------------------------ H12 within-group vs pooled
for task in ["mathse_accepted_verdict", "hashtagwars_verdict"]:
    fr = frame(task); print(f"\n== {task} within-group (groups = {json.load(open(F / f'{task}.meta.json'))['group_column']})")
    oof, vanl, vat = va_oof(fr)
    y, g, dense = fr["y"], fr["groups"], fr["dense"]
    pooled = {"T": roc_auc_score(y, dense), "VA": roc_auc_score(y, oof)}
    wt, wv, ng, nrows = [], [], 0, 0
    for grp in np.unique(g):
        m = g == grp
        if m.sum() >= 2 and len(set(y[m])) == 2:
            wt.append(roc_auc_score(y[m], dense[m])); wv.append(roc_auc_score(y[m], oof[m])); ng += 1; nrows += int(m.sum())
    within = {"T": float(np.mean(wt)), "VA": float(np.mean(wv)), "n_groups": ng, "n_rows": nrows}
    print(f"  pooled  T={pooled['T']:.3f} VA={pooled['VA']:.3f} gap={pooled['T']-pooled['VA']:+.3f}")
    print(f"  within  T={within['T']:.3f} VA={within['VA']:.3f} gap={within['T']-within['VA']:+.3f}  ({ng} groups with both classes, {nrows} rows)")
    results[task] = {"pooled": pooled, "within_group": within}

# ------------------------------------------------------------------ H12 cross-task
ga = pd.read_csv(R / "gap_anatomy_table.csv")
REL = {"so_bounty", "mathse_bounty", "peer_curation", "hashtagwars_verdict", "si_v2", "so_accepted", "mathse_accepted_verdict"}
ga["relative"] = ga.cell.isin(REL)
a, b = ga[ga.relative].rel_gap, ga[~ga.relative].rel_gap
print(f"\n== H12 cross-task: relative labels mean tacit share {a.mean():.3f} (n={len(a)}) vs absolute {b.mean():.3f} (n={len(b)}); "
      f"one-sided MWU (relative < absolute) p = {mannwhitneyu(a, b, alternative='less').pvalue:.3f}")
results["H12_cross_task"] = {"relative_mean": float(a.mean()), "n_rel": int(len(a)), "absolute_mean": float(b.mean()), "n_abs": int(len(b)),
                             "p_one_sided": float(mannwhitneyu(a, b, alternative="less").pvalue),
                             "relative_tasks": sorted(ga[ga.relative].cell.tolist())}
json.dump(results, open(R / "gap_by_label_structure.json", "w"), indent=1)
print("\nsaved", R / "gap_by_label_structure.json")
