#!/usr/bin/env python3
"""Comparable appendix estimates from completed predictions, without LaTeX writes.

Preserve the earlier readouts. These outputs use the same predictions for each
point estimate and interval, and the same rows for every arm in a comparison.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/paper3_table_completion_20260929"
TD = ROOT / "methods/taste_decomposition"


def save(name, result):
    path = OUT / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(path)
    print("COMPLETION_JOB_DONE", name, flush=True)


def paired(y, groups, arms, differences, draws=2000):
    """AUCs and paired differences with whole-group percentile resampling."""
    y = np.asarray(y, int)
    _, group_index = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    ng = int(group_index.max()) + 1
    assert set(np.unique(y)) == {0, 1}
    assert all(len(p) == len(y) and np.isfinite(p).all() for p in arms.values())
    estimates = {k: float(roc_auc_score(y, p)) for k, p in arms.items()}
    samples = {k: [] for k in arms}
    rng = np.random.default_rng(7)
    for _ in range(draws):
        counts = np.bincount(rng.integers(ng, size=ng), minlength=ng)
        weights = counts[group_index]
        if not all(weights[y == c].sum() for c in (0, 1)):
            continue
        for k, p in arms.items():
            samples[k].append(float(roc_auc_score(y, p, sample_weight=weights)))
    result = dict(n=len(y), positives=int(y.sum()), groups=ng,
                  n_boot_used=len(next(iter(samples.values()))), auc=estimates,
                  ci95={k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in samples.items()})
    result["differences"] = {}
    for label, (a, b) in differences.items():
        d = np.array(samples[a]) - np.array(samples[b])
        result["differences"][label] = dict(estimate=estimates[a]-estimates[b],
                                           ci95=np.percentile(d, [2.5, 97.5]).tolist())
    return result


def temporal(cell):
    new = OUT / "temporal" / cell
    old = ROOT / "outputs/residual_battery/temporal" / cell
    directory = new if (new / "rm_out_seed42/preds_test.csv").exists() else old
    z = np.load(directory / "va_preds.npz", allow_pickle=True)
    read = json.loads((directory / "readout.json").read_text())
    split = pd.read_csv(directory / "split/test.csv")
    pred = pd.read_csv(directory / "rm_out_seed42/preds_test.csv")
    assert np.array_equal(split.judgement, pred.judgement)
    late = np.isfinite(z["year"]) & (z["year"] > read["cutoff_year"])
    wanted = set(map(str, z["ids"][late]))
    # Legacy title-prefix ids can collide outside the published E population.
    # Require unique source records for every identifier actually evaluated.
    assert split.loc[split.row_id.astype(str).isin(wanted), "row_id"].astype(str).is_unique
    lookup = {str(k): (int(y), float(p)) for k, y, p in zip(split.row_id, split.judgement, pred.prob)}
    ids, y, g = z["ids"][late], z["y"][late], z["groups"][late]
    assert all(str(i) in lookup for i in ids), "Missing published late rows"
    assert np.array_equal(y, [lookup[str(i)][0] for i in ids])
    arms = dict(T_paper=z["dense"][late], T_early=np.array([lookup[str(i)][1] for i in ids]),
                VA_paper=z["VA_record"][late], VA_early=z["VA_temporal_mean"][late])
    result = paired(y, g, arms, dict(T_drift=("T_paper", "T_early"),
                    VA_drift=("VA_paper", "VA_early"), gap_paper=("T_paper", "VA_paper"),
                    gap_early=("T_early", "VA_early")))
    result.update(cell=cell, cutoff_year=read["cutoff_year"], source=str(directory.relative_to(ROOT)),
                  protocol="Same late E rows; VA early uses three-seed mean predictions for both AUC and CI; both gaps compare T to VA")
    save("temporal_final_" + cell, result)


def small(cell):
    z = np.load(OUT / "small_cv" / cell / "predictions.npz", allow_pickle=True)
    result = paired(z["y"], z["groups"], {k: z[k] for k in ("V", "VA", "T", "VAT")},
                    dict(T_minus_VA=("T", "VA"), VAT_minus_VA=("VAT", "VA")))
    result.update(cell=cell, protocol="All four models on identical group-held-out outer folds; validation-only selection")
    save("small_final_" + cell, result)


def fusion(cell):
    p = pd.read_csv(OUT / (cell + "_fusion_predictions.csv"))
    name = cell + ("_oof_with_ids.npz" if cell == "si_v2" else "_va_oof.npz")
    z = np.load(TD / "results" / name, allow_pickle=True)
    ids = {str(i): j for j, i in enumerate(z["ids"])}
    positions = [ids[str(i)] for i in p.id]
    assert np.array_equal(z["y"][positions], p.y)
    vk = next((k for k in ("V_nl", "V_nl_mean3", "V") if k in z), None)
    if vk is not None:
        p["V"] = z[vk][positions]
    else:
        assert cell == "cw_royalroad_verdict"
        from sklearn.model_selection import GroupKFold
        sys.path.insert(0, str(TD))
        import cw_expert_layer1 as cw
        b = cw.cell_cw_royalroad_verdict()
        folds = list(GroupKFold(5).split(b["V"], b["y"], b["groups"]))
        v = np.mean([cw.gbm_oof_gated(b["V"], b["y"], b["groups"], folds, s)["oof"]
                     for s in (0, 1, 2)], axis=0)
        lookup = {str(i): (int(y), float(q)) for i, y, q in zip(b["ids"], b["y"], v)}
        assert np.array_equal(p.y, [lookup[str(i)][0] for i in p.id])
        p["V"] = [lookup[str(i)][1] for i in p.id]
    te = p[p.leg.eq("test")]
    result = paired(te.y, te.group, {k: te[k].to_numpy() for k in ("V", "VA", "T", "VAT")},
                    dict(T_minus_VA=("T", "VA"), VAT_minus_VA=("VAT", "VA")))
    result.update(cell=cell, protocol="Same frozen test rows; stored V/VA OOF scores, three-seed T mean; rank-fusion weight selected on eval")
    save("fusion_final_" + cell, result)


def verify_bootstrap():
    # Weighted group resampling must equal explicitly duplicated rows, including ties.
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([.1, .5, .5, .9, .2, .1])
    gi = np.repeat(np.arange(3), 2)
    weights = np.array([2, 0, 1])[gi]
    ix = np.repeat(np.arange(6), weights)
    assert abs(roc_auc_score(y, p, sample_weight=weights)-roc_auc_score(y[ix], p[ix])) < 1e-12


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["temporal", "small", "fusion"])
    ap.add_argument("--cell", required=True)
    args = ap.parse_args()
    verify_bootstrap()
    globals()[args.job](args.cell)
