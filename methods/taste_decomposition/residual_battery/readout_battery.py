#!/usr/bin/env python3
"""CPU readout for Experiments C (C0/C1), E (E1-E3) and F of the residual battery
(notes/2026-09-19__residual-identification-battery-prereg.md).  Consumes the matrices written by
rescoring_battery.py under outputs/residual_battery/<cell>/ and the fusion E frame.

Frames.  "ledger" = direction1_mirror.fit_arm on the enriched bank alone (VA_nl, VAT_nl = bank + T),
the master-table frame; "F2" = the same on [bank, nuisance] ((c), (d) of f2_deconf).  Every rung
replaces the bank's LLM-judged columns (everything after the V block) by the rescored readout,
column-aligned by (block, criterion id); the V block and the nuisance block are untouched.

  C0  reproduction: per-criterion Spearman between the record-leg rescoring and the stored bank
      columns (median, IQR; a misaligned column shows up as ~0 and aborts the readout).
  C1  gap under the sampled expected-score readout vs the record readout, both frames, with a
      group-paired bootstrap of the difference of gaps.
  E1  within-item spread of the 8 draws (per criterion mean SD) and the one-way ICC of the draws.
  E2  ICC across the 4 paraphrase readouts (sampled-original + para1..3) on the 500-row subsample.
  E3  ICC across the 3 frames (sampled-original + critfirst + neutral).
  E   disattenuation: VA_nl on the subsample using the mean of k readouts (k = 1..6, random
      subsets), fit VA(k) = a - b/k and extrapolate VA_inf = a; gap_inf = VAT_nl(record) - VA_inf.
  F   AUC of the holistic judge (P(yes), 0-10) on E; placement vs VA_nl and the full model;
      VA + holistic column as one more arm.

Usage: python readout_battery.py --cell jokes_community [--n-boot 2000]
Output: results/residual_battery/readout_<cell>.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = TD.parents[1]
FUSION = TD / "fusion"
CLOSURE = TD / "closure"
RESULTS = TD / "results" / "residual_battery"
RESULTS.mkdir(parents=True, exist_ok=True)
OUT = REPO / "outputs" / "residual_battery"
N_V = {"jokes_community": 27, "cw_community": 15, "peer_verdict": 17, "peer_revealed": 17}


def _mod(path: Path, alias: str, extra=()):
    for p in extra:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(alias, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    return m


F2 = _mod(FUSION / "f2_deconf.py", "f2_deconf_mod")
fit_arm, gboot = F2.fit_arm, F2.gboot
sys.argv_backup = sys.argv; sys.argv = ["x"]
RB = _mod(HERE / "rescoring_battery.py", "rb_mod")
sys.argv = sys.argv_backup


# ------------------------------------------------------------------ loading
def load_leg(cell, leg, blocks):
    """Concatenate the leg's block matrices in block order -> (X, ids, col_keys, extras)."""
    Xs, keys, extras = [], [], {}
    ids = None
    for blk in blocks:
        f = OUT / cell / f"{leg}__{blk['tag']}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=True)
        # Citation pilot scored species order; F2 assembles routing order.
        # Align by frozen criterion IDs, never by positional similarity.
        from scaling_alignment import canonical_order, column_indices
        wanted=canonical_order(cell,blk["tag"],z["crit_ids"].astype(str))
        ix=column_indices(z["crit_ids"],wanted)
        Xs.append(z["X"][:,ix].astype(float))
        keys += [(blk["tag"], c) for c in wanted]
        if ids is None:
            ids = [str(i) for i in z["ids"]]
        else:
            assert ids == [str(i) for i in z["ids"]], f"{cell}/{leg}: row order differs across blocks"
        for k in ("X_sd", "X_na"):
            if k in z.files:
                extras.setdefault(k, []).append(z[k][:,ix].astype(float))
    return np.column_stack(Xs), ids, keys, {k: np.column_stack(v) for k, v in extras.items()}


def icc1(M):
    """One-way random-effects ICC(1) over readouts (columns) for items (rows); NaN-safe rows dropped."""
    M = M[np.isfinite(M).all(axis=1)]
    n, k = M.shape
    if n < 10 or k < 2:
        return np.nan
    gm = M.mean()
    msb = k * ((M.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)) if (msb + (k - 1) * msw) > 0 else np.nan


def gboot_dd(y, d1, c1, d0, c0, groups, n_boot, seed=12345):
    y = np.asarray(y); uq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uq}
    rng = np.random.default_rng(seed)
    point = (roc_auc_score(y, d1) - roc_auc_score(y, c1)) - (roc_auc_score(y, d0) - roc_auc_score(y, c0))
    vals, tries = [], 0
    while len(vals) < n_boot and tries < 4 * n_boot:
        tries += 1
        gs = rng.choice(uq, size=len(uq), replace=True)
        idx = np.concatenate([idx_by[g] for g in gs]); ys = y[idx]
        if ys.min() == ys.max():
            continue
        vals.append((roc_auc_score(ys, d1[idx]) - roc_auc_score(ys, c1[idx])) - (roc_auc_score(ys, d0[idx]) - roc_auc_score(ys, c0[idx])))
    vals = np.array(vals)
    return {"estimate": float(point), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_lt_0": float((vals < 0).mean()), "n_boot_used": int(len(vals))}


def arms(family, V, A, nuis, dense, y, groups):
    """ledger frame (bank alone) and F2 frame (bank + nuisance)."""
    bank = np.column_stack([V, A])
    r1 = fit_arm(family, bank, dense, y, groups)
    r2 = fit_arm(family, np.column_stack([bank, nuis]), dense, y, groups) if nuis.shape[1] else r1
    return {"ledger": {"VA_nl": r1["VA_nl_mean"], "VAT_nl": r1["VAT_nl_mean"], "gap": float(r1["VAT_nl_mean"] - r1["VA_nl_mean"]),
                       "VA_lin": r1["VA_lin"], "VAT_lin": r1["VAT_lin"], "_c": r1["_oof_VA_nl0"], "_d": r1["_oof_VAT_nl0"]},
            "F2": {"c_VA_nl": r2["VA_nl_mean"], "d_VAT_nl": r2["VAT_nl_mean"], "gap": float(r2["VAT_nl_mean"] - r2["VA_nl_mean"]),
                   "_c": r2["_oof_VA_nl0"], "_d": r2["_oof_VAT_nl0"]}}


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def run(cell, n_boot):
    t0 = time.time()
    meta, ids_E, y, groups, dense, _t0 = F2.load_E(cell)
    family = meta["family"]
    a = F2.F2C.ADAPTERS[cell]()
    bank, nuis, _join = F2.align(cell, a, ids_E, y, groups)
    nV = N_V[cell]
    V, A_rec = bank[:, :nV], bank[:, nV:]
    b = RB.BUILDERS[cell]()
    blocks = b["blocks"]
    K = sum(len(x["crits"]) for x in blocks)
    assert A_rec.shape[1] == K, f"{cell}: bank A-side {A_rec.shape[1]} != rebuilt K {K}"
    out = {"cell": cell, "prereg": "notes/2026-09-19__residual-identification-battery-prereg.md", "family": family,
           "n_E": int(len(y)), "n_V": nV, "K": K, "blocks": [(x["tag"], x["scale"], len(x["crits"])) for x in blocks],
           "T_E": float(roc_auc_score(y, dense))}

    rec = load_leg(cell, "record", blocks)
    if rec is None:
        print(f"[{cell}] record leg not complete; nothing to read", flush=True); return out
    X_rec, ids_rec, keys, _ = rec
    assert ids_rec == list(map(str, ids_E)), f"{cell}: record rows != E rows"
    # ---- C0 reproduction ----------------------------------------------------------
    rho = []
    for j in range(K):
        m = np.isfinite(X_rec[:, j]) & np.isfinite(A_rec[:, j])
        rho.append(spearmanr(X_rec[m, j], A_rec[m, j]).correlation if m.sum() > 30 and np.std(X_rec[m, j]) > 0 and np.std(A_rec[m, j]) > 0 else np.nan)
    rho = np.array(rho, dtype=float)
    out["C0_reproduction"] = {"median_rho": float(np.nanmedian(rho)), "q25": float(np.nanpercentile(rho, 25)), "q75": float(np.nanpercentile(rho, 75)),
                              "n_below_0.8": int(np.nansum(rho < 0.8)), "n_nan": int(np.isnan(rho).sum()),
                              "na_rate_record": float(np.isnan(X_rec).mean()), "na_rate_stored": float(np.isnan(A_rec).mean()),
                              "worst": [(keys[j], float(rho[j])) for j in np.argsort(np.nan_to_num(rho, nan=1.0))[:5]]}
    print(f"[{cell}] C0 median rho {out['C0_reproduction']['median_rho']:.3f} (n<.8: {out['C0_reproduction']['n_below_0.8']})", flush=True)
    if out["C0_reproduction"]["median_rho"] < 0.8:
        print(f"[{cell}] !! column alignment suspect; aborting the rung readouts", flush=True)
        (RESULTS / f"readout_{cell}.json").write_text(json.dumps(out, indent=1)); return out

    # ---- C1: record vs sampled readout ------------------------------------------------
    R_stored = arms(family, V, A_rec, nuis, dense, y, groups)
    R_rec = arms(family, V, X_rec, nuis, dense, y, groups)
    out["rungs"] = {"stored_bank": {k: strip(v) for k, v in R_stored.items()}, "C0_record": {k: strip(v) for k, v in R_rec.items()}}
    smp = load_leg(cell, "sampled", blocks)
    if smp is not None:
        X_s, _, _, ex = smp
        R_s = arms(family, V, X_s, nuis, dense, y, groups)
        out["rungs"]["C1_sampled"] = {k: strip(v) for k, v in R_s.items()}
        out["C1"] = {fr: {"gap_record": R_rec[fr]["gap"], "gap_sampled": R_s[fr]["gap"], "delta_record_minus_sampled": float(R_rec[fr]["gap"] - R_s[fr]["gap"]),
                          "boot_dd": gboot_dd(y, R_rec[fr]["_d"], R_rec[fr]["_c"], R_s[fr]["_d"], R_s[fr]["_c"], groups, n_boot)}
                     for fr in ("ledger", "F2")}
        out["E1"] = {"mean_within_sd": float(np.nanmean(ex["X_sd"])) if "X_sd" in ex else None,
                     "na_rate_all8": float(np.isnan(X_s).mean()),
                     "per_criterion_within_sd_median": float(np.nanmedian(np.nanmean(ex["X_sd"], axis=0))) if "X_sd" in ex else None}
        print(f"[{cell}] C1 ledger gap record {R_rec['ledger']['gap']:+.4f} -> sampled {R_s['ledger']['gap']:+.4f}; F2 {R_rec['F2']['gap']:+.4f} -> {R_s['F2']['gap']:+.4f}", flush=True)

    # ---- E2/E3 + disattenuation on the subsample -------------------------------------------
    sub_p = OUT / cell / "subsample.json"
    legs = {"para1": None, "para2": None, "para3": None, "frame_critfirst": None, "frame_neutral": None}
    if sub_p.exists() and smp is not None:
        sub_spec = json.loads(sub_p.read_text()); sub_ids = sub_spec["ids"]
        from scaling_subsample_alignment import subsample_positions
        si = subsample_positions(ids_rec, y, sub_ids, sub_spec["seed"], RB.SUBSAMPLE)
        base_sub = X_s[si]
        have = {}
        for leg in legs:
            L = load_leg(cell, leg, blocks)
            if L is not None:
                Xl, idl, _, _ = L
                assert idl == [str(i) for i in sub_ids], f"{cell}/{leg}: subsample order differs"
                have[leg] = Xl
        def icc_over(mats):
            return np.array([icc1(np.column_stack([m[:, j] for m in mats])) for j in range(K)])
        E = {}
        paras = [have[k] for k in ("para1", "para2", "para3") if k in have]
        frames = [have[k] for k in ("frame_critfirst", "frame_neutral") if k in have]
        if paras:
            ic = icc_over([base_sub] + paras)
            E["E2_paraphrase_icc"] = {"n_readouts": 1 + len(paras), "median": float(np.nanmedian(ic)), "q25": float(np.nanpercentile(ic, 25)), "q75": float(np.nanpercentile(ic, 75)),
                                      "frac_below_0.5": float(np.nanmean(ic < 0.5)), "per_block": {}}
            j0 = 0
            for blk in blocks:
                k = len(blk["crits"]); E["E2_paraphrase_icc"]["per_block"][blk["tag"]] = float(np.nanmedian(ic[j0:j0 + k])); j0 += k
        if frames:
            ic = icc_over([base_sub] + frames)
            E["E3_frame_icc"] = {"n_readouts": 1 + len(frames), "median": float(np.nanmedian(ic)), "q25": float(np.nanpercentile(ic, 25)), "q75": float(np.nanpercentile(ic, 75)),
                                 "frac_below_0.5": float(np.nanmean(ic < 0.5))}
        allr = [base_sub] + paras + frames
        if len(allr) >= 3:
            ic = icc_over(allr); E["E_all_readouts_icc"] = {"n_readouts": len(allr), "median": float(np.nanmedian(ic))}
            ys, gs, ds, Vs, nuis_s = y[si], groups[si], dense[si], V[si], nuis[si]
            rng = np.random.default_rng(7)
            curve = {}
            for k in range(1, len(allr) + 1):
                vals = []
                draws = 1 if k in (1, len(allr)) else 3
                for _ in range(draws):
                    pick = rng.choice(len(allr), size=k, replace=False) if k < len(allr) else np.arange(len(allr))
                    if k == 1:
                        pick = np.array([0])                       # k=1 is the original readout
                    Xk = np.nanmean(np.stack([allr[p] for p in pick]), axis=0)
                    r = fit_arm(family, np.column_stack([Vs, Xk]), ds, ys, gs)
                    vals.append((r["VA_nl_mean"], r["VAT_nl_mean"]))
                curve[k] = {"VA_nl": float(np.mean([v[0] for v in vals])), "VAT_nl": float(np.mean([v[1] for v in vals]))}
            ks = np.array(sorted(curve)); va = np.array([curve[k]["VA_nl"] for k in ks])
            # VA(k) = a - b/k  (independent readout noise averaging); a = VA_inf
            Amat = np.column_stack([np.ones_like(ks, dtype=float), -1.0 / ks])
            coef, *_ = np.linalg.lstsq(Amat, va, rcond=None)
            r_rec_sub = fit_arm(family, np.column_stack([Vs, X_rec[si]]), ds, ys, gs)
            icc_med = float(np.nanmedian(ic))
            sb = {int(k): float(k * icc_med / (1 + (k - 1) * icc_med)) for k in (1, 2, 3, 4, 6, 8)}
            E["spearman_brown"] = {"icc_single_readout_median": icc_med, "reliability_of_mean_of_k": sb,
                                   "note": "classical reliability of the k-readout mean; the AUC curve below is DIAGNOSTIC ONLY "
                                           "(500-row fits of a 100+-feature stack are noisy and paraphrased readouts can shift the construct; "
                                           "jokes: the curve DECREASED with k). The clean empirical disattenuation is C1's full-E seed averaging."}
            E["disattenuation"] = {"n_sub": int(len(si)), "curve_VA_nl_by_k": {int(k): curve[k] for k in ks},
                                   "VA_inf_extrapolated_DIAGNOSTIC_ONLY": float(coef[0]), "b": float(coef[1]),
                                   "curve_monotone_increasing": bool(np.all(np.diff(va) >= -0.005)),
                                   "VA_nl_record_sub": r_rec_sub["VA_nl_mean"], "VAT_nl_record_sub": r_rec_sub["VAT_nl_mean"],
                                   "gap_record_sub": float(r_rec_sub["VAT_nl_mean"] - r_rec_sub["VA_nl_mean"]),
                                   "gap_inf": float(r_rec_sub["VAT_nl_mean"] - coef[0]),
                                   "share_of_gap_closed_at_k_inf": float((coef[0] - r_rec_sub["VA_nl_mean"]) / max(r_rec_sub["VAT_nl_mean"] - r_rec_sub["VA_nl_mean"], 1e-9)),
                                   "kill_rule": "attribute/retitle if a credible disattenuated ceiling closes more than ONE THIRD of the gap; the extrapolation is only credible when the curve is monotone increasing"}
            print(f"[{cell}] E disattenuation: VA_rec {r_rec_sub['VA_nl_mean']:.4f} -> VA_inf {coef[0]:.4f}; gap {E['disattenuation']['gap_record_sub']:+.4f} -> {E['disattenuation']['gap_inf']:+.4f}", flush=True)
        out["E"] = E

    # ---- F: holistic judge ------------------------------------------------------------------
    hp = OUT / cell / "holistic.npz"
    if hp.exists():
        z = np.load(hp, allow_pickle=True)
        assert [str(i) for i in z["ids"]] == list(map(str, ids_E)), f"{cell}: holistic rows != E rows"
        py, s10 = z["p_yes"].astype(float), z["score010_mean"].astype(float)
        def auc_nan(v):
            m = np.isfinite(v); return float(roc_auc_score(y[m], v[m])) if m.sum() > 30 and len(set(y[m])) == 2 else None
        Fcols = np.column_stack([py, s10])
        rF = fit_arm(family, np.column_stack([V, A_rec, Fcols]), dense, y, groups)
        out["F"] = {"auc_p_yes": auc_nan(py), "p_yes_na_rate": float(np.isnan(py).mean()), "auc_score010": auc_nan(s10),
                    "VA_nl_record": R_stored["ledger"]["VA_nl"], "full_model_T": out["T_E"], "VAT_nl_record": R_stored["ledger"]["VAT_nl"],
                    "VA_plus_holistic_nl": rF["VA_nl_mean"], "VA_plus_holistic_plus_T_nl": rF["VAT_nl_mean"],
                    "T0_base_llama_auc": float(roc_auc_score(y, _t0)) if np.isfinite(_t0).all() else None,
                    "placement": ("holistic > VA: criteria are the bottleneck" if (auc_nan(s10) or 0) > R_stored["ledger"]["VA_nl"] else "holistic <= VA: the frozen judge does not reach the label-trained model")}
        print(f"[{cell}] F: p_yes {out['F']['auc_p_yes']} score010 {out['F']['auc_score010']} vs VA {R_stored['ledger']['VA_nl']:.3f} full {out['T_E']:.3f}; VA+F {rF['VA_nl_mean']:.3f}", flush=True)

    out["runtime_sec"] = time.time() - t0
    (RESULTS / f"readout_{cell}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[{cell}] -> {RESULTS / f'readout_{cell}.json'} ({out['runtime_sec']:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    for c in args.cell:
        run(c, args.n_boot)
    print("READOUT_DONE", flush=True)
