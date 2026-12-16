#!/usr/bin/env python3
"""Implement every insight from the item-level reads and see whether anything changes (2026-09-26).

Author: "for all of the spurious and measurable ones, see if actually implementing them, incorporating them into our
banks / etc. changes anything". Per task, with the insight list and indicators of item_gap_prevalence.py:
  M block = every GENUINE or MEASURABLE insight (pattern, structure or judge-scored) -> added to the bank as columns
  S block = every SPURIOUS insight (pattern, structure or judge-scored)              -> declared as nuisances
Readouts on the items no reader saw (the high / articulable / negative-gap / placebo groups are dropped):
  raw           AUC of T, VA, VAT; gap = max(T, VAT) - VA
  +M            VA and VAT refit with the M block in the bank (fit_arm, grouped 5-fold)
  -S            both models deconfounded on the S block: AUC pooled within the joint strata of the (up to four most
                prevalent) binary S indicators, and cross-fitted residualization of every model's calibrated logit on
                the whole S block (the paper's 'stratify' and 'residualize' rules)
  +M -S         both
CPU, one task per process (closure-module collision). Usage: ITEM_GAPS_OUT=item_gaps_v2 python item_gap_implement.py --cell X
Output: outputs/item_gaps_v2/<cell>/annot/implement_readout.json (+ one JSON line on stdout)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps_v2")
sys.path.insert(0, str(HERE))


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def seen_ids(cell):
    s = set()
    # the insights came from reading these three groups; the placebo groups were never read for this purpose
    for f in ("high", "articulable", "neggap"):
        p = OUT / cell / f"{f}.jsonl"
        if p.exists():
            s |= {str(json.loads(l)["id"]) for l in open(p) if l.strip()}
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True); a = ap.parse_args(); cell = a.cell
    HG = _mod(HERE / "h_gap_localization.py", "h_gap_localization_mod"); F2 = HG.F2
    SEL = _mod(HERE / "item_gap_select.py", "item_gap_select_mod")
    NU = _mod(HERE / "item_gap_nuisance.py", "item_gap_nuisance_mod")
    PV = _mod(HERE / "item_gap_prevalence.py", "item_gap_prevalence_mod")
    meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
    adp = F2.F2C.ADAPTERS[cell](); bank, nuis, _ = F2.align(cell, adp, ids_E, y, groups)
    ids = [str(i) for i in ids_E]; y = np.asarray(y).astype(int); groups = np.asarray(groups); dense = np.asarray(dense, float)
    items, _groups, feat = PV.load_task(cell)
    assert items.id.tolist() == ids, f"{cell}: items.csv order differs from the E ledger"
    M, Mn, S, Sn = [], [], [], []
    for prop in PV.P.get(cell, []):
        label, bin_, method, spec = prop
        if method == "none":
            continue
        v = PV.indicator(cell, items, prop, feat)
        if v is None or np.nanstd(v) == 0:
            continue
        (S if bin_ == "SPURIOUS" else M).append(v); (Sn if bin_ == "SPURIOUS" else Mn).append(label)
    unseen = np.array([i not in seen_ids(cell) for i in ids])
    res = {"cell": cell, "n": int(len(y)), "n_unseen": int(unseen.sum()), "M_features": Mn, "S_features": Sn}

    def calib(p):
        return SEL.calibrate_oof(np.asarray(p, float), y, groups)

    def auc(p, mask=None):
        m = unseen if mask is None else (unseen & mask)
        return float(roc_auc_score(y[m], np.asarray(p)[m]))

    fits = {"bank": HG.fit_arm(meta["family"], bank, dense, y, groups)}
    if M:
        Mb = np.column_stack(M)
        fits["bank+M"] = HG.fit_arm(meta["family"], np.column_stack([bank, Mb]), dense, y, groups)
    preds = {"T": calib(dense)}
    for k, r in fits.items():
        preds[f"VA[{k}]"] = calib(r["_oof_VA_nl0"]); preds[f"VAT[{k}]"] = calib(r["_oof_VAT_nl0"])
    res["raw"] = {k: auc(v) for k, v in preds.items()}
    res["raw_all_items"] = {k: float(roc_auc_score(y, np.asarray(v))) for k, v in preds.items()}
    # spurious channels that the task's declared nuisance ledger already carries (tab:ledgers); the rest are new
    LEDGER_OLD = {
        "jokes_community": {"Worn-out standard (stock-material score 8 or more)", "A well-worn standard (judge)"},
        "hashtagwars_verdict": {"Opens with @midnight or the hashtag (punchline last)"},
        "mathse_vote_score": {"Not the first answer on the thread"},
        "mathse_accepted_verdict": {"Not the first answer on the thread"},
        "peer_verdict": {"Repository or anonymised code link"},
    }.get(cell, set())
    np.savez_compressed(OUT / cell / "annot" / "implement_preds.npz", ids=np.array(ids, dtype=object), y=y, unseen=unseen,
                        **{k.replace("[", "_").replace("]", "").replace("+", "p"): v for k, v in preds.items()})
    new_idx = [j for j, nm in enumerate(Sn) if nm not in LEDGER_OLD]
    res["S_features_new"] = [Sn[j] for j in new_idx]
    if new_idx:
        Zn = np.column_stack([S[j] for j in new_idx])
        bn = [j for j in range(Zn.shape[1]) if set(np.unique(Zn[np.isfinite(Zn[:, j]), j])) <= {0.0, 1.0}]
        bn = sorted(bn, key=lambda j: -np.nanmean(Zn[:, j]))[:4]
        if bn:
            kn = np.array(["|".join(str(int(Zn[i, j])) if np.isfinite(Zn[i, j]) else "na" for j in bn) for i in range(len(y))])
            res["within_strata_new_all_items"] = {k: NU.within_auc(y, np.asarray(v), kn) for k, v in preds.items()}
        Znf = np.where(np.isnan(Zn), np.nanmedian(Zn, axis=0), Zn)
        res["residualized_new_all_items"] = {k: float(roc_auc_score(y, NU.residualize(NU.logit(v), Znf, groups))) for k, v in preds.items()}
    if S:
        Z = np.column_stack(S)
        bins = [j for j in range(Z.shape[1]) if set(np.unique(Z[np.isfinite(Z[:, j]), j])) <= {0.0, 1.0}]
        bins = sorted(bins, key=lambda j: -abs(np.nanmean(Z[:, j]) - .5) * 0 - np.nanmean(Z[:, j]))[:4]
        key = np.array(["|".join(str(int(Z[i, j])) if np.isfinite(Z[i, j]) else "na" for j in bins) for i in range(len(y))]) if bins else None
        res["within_strata_on"] = [Sn[j] for j in bins]
        if key is not None:
            res["within_strata"] = {k: NU.within_auc(y[unseen], np.asarray(v)[unseen], key[unseen]) for k, v in preds.items()}
        Zf = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
        res["residualized"] = {k: auc(NU.residualize(NU.logit(v), Zf, groups)) for k, v in preds.items()}
    for frame in ("raw", "raw_all_items", "within_strata", "residualized", "within_strata_new_all_items", "residualized_new_all_items"):
        f = res.get(frame)
        if not f:
            continue
        for tag in ("bank", "bank+M"):
            if f"VA[{tag}]" in f and f.get(f"VA[{tag}]") is not None:
                f[f"gap[{tag}]"] = max(f["T"], f[f"VAT[{tag}]"]) - f[f"VA[{tag}]"]
    (OUT / cell / "annot" / "implement_readout.json").write_text(json.dumps(res, indent=1))
    short = {fr: {k: round(v, 3) for k, v in res[fr].items() if v is not None} for fr in ("raw", "raw_all_items", "within_strata", "residualized") if res.get(fr)}
    print(json.dumps({"cell": cell, "n_unseen": res["n_unseen"], "n_M": len(Mn), "n_S": len(Sn), **short}), flush=True)


if __name__ == "__main__":
    main()
