#!/usr/bin/env python3
"""ROB-1 readout part 2 — per-criterion cross-judge agreement.

Joins the Gemma-4-31B and Qwen2.5-14B scored matrices for a cell BY ROW ID and
reports, per criterion: Spearman rho (finite-both rows), NA-pattern agreement,
mean score under each judge. Plus matrix-level summaries (median rho, rho of
per-row bank means — the aggregate the ladder actually consumes).

Usage: python rob1_judge_agreement.py --cell mathse_bounty
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(os.environ.get("NR_REPO", "/lfs/skampere3/0/alexspan/norm-research"))


def load_dir(d):
    Xs, ids = [], []
    for f in sorted(glob.glob(str(d / "*_shard*.npz"))):
        z = np.load(f, allow_pickle=True)
        Xs.append(z["X"]); ids.append(z["ids"])
        names = [str(x) for x in z["a_names"]]
    return np.vstack(Xs), np.concatenate(ids).astype(str), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--tag", default="qwen14b",
                    help="judge tag; compares rob1_<tag>_banks_<cell> vs the Gemma record")
    a = ap.parse_args()
    Xg, idg, names_g = load_dir(REPO / f"outputs/va_gemma_banks_{a.cell}")
    Xq, idq, names_q = load_dir(REPO / f"outputs/rob1_{a.tag}_banks_{a.cell}")
    assert names_g == names_q, "bank mismatch"
    pos = {i: k for k, i in enumerate(idg)}
    keep = [i for i in idq if i in pos]
    Xg = Xg[[pos[i] for i in keep]]
    Xq = Xq[[np.where(idq == i)[0][0] for i in keep]] if len(keep) != len(idq) else Xq
    print(f"[{a.cell}] joined {len(keep)}/{len(idq)} rows x {Xg.shape[1]} criteria")

    rows = []
    for c, nm in enumerate(names_g):
        g, q = Xg[:, c], Xq[:, c]
        both = np.isfinite(g) & np.isfinite(q)
        rho = float(spearmanr(g[both], q[both]).statistic) if both.sum() > 30 else np.nan
        na_agree = float((np.isfinite(g) == np.isfinite(q)).mean())
        rows.append({"criterion": nm, "rho": rho, "n_both": int(both.sum()),
                     "na_agree": na_agree,
                     "mean_gemma": float(np.nanmean(g)), "mean_qwen": float(np.nanmean(q))})
        print(f"  {nm[:52]:54s} rho={rho:+.3f} n={both.sum():5d} naAg={na_agree:.2f}")

    mg = np.nanmean(Xg, axis=1); mq = np.nanmean(Xq, axis=1)
    rhos = np.array([r["rho"] for r in rows], dtype=float)
    summ = {"cell": a.cell, "n_rows": len(keep), "n_criteria": len(names_g),
            "median_criterion_rho": float(np.nanmedian(rhos)),
            "iqr_criterion_rho": [float(np.nanpercentile(rhos, 25)),
                                  float(np.nanpercentile(rhos, 75))],
            "bankmean_rho": float(spearmanr(mg, mq).statistic),
            "per_criterion": rows}
    out = REPO / f"outputs/rob1_judge_agreement_{a.cell}_{a.tag}.json"
    out.write_text(json.dumps(summ, indent=1))
    print(f"[{a.cell}] median criterion rho {summ['median_criterion_rho']:.3f} "
          f"IQR {summ['iqr_criterion_rho']} | bank-mean rho {summ['bankmean_rho']:.3f}")
    print(f"saved -> {out}\nAGREEMENT_DONE")


if __name__ == "__main__":
    main()
