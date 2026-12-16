#!/usr/bin/env python3
"""Spurious channels found by the item-level reads (2026-09-25): declare them and re-read the gap.

For each task, build the new nuisance columns that a regex or a structural join can compute (the ones a judge
must read are scored by item_gap_close.py --features-json under the 'spurious_judge' arm and can be passed in
via --judge-npz), then report, on every E item:
  raw           AUC(T), AUC(VA), gap
  within-strata AUC pooled within strata of each binary nuisance (Mann-Whitney weighted), and of all binaries jointly
  residualized  AUC after cross-fitted residualization of BOTH models' calibrated logits on the nuisance block
                (GroupKFold(5) HistGB on Z; the paper's 'residualize' rule), for T, VA and VAT
Nuisances per task (see NUIS below): story feature-thread tag; Math.SE self-situating prose; N&C non-rule instrument;
PR bot / status marker / member-comment share; ICLR (anonymised) repository link; press issuer coverage rate (leave-
one-out over the company's other releases); homepage kicker/module marker.
CPU. Usage: ITEM_GAPS_OUT=item_gaps_v2 python item_gap_nuisance.py --cell cw_community [...] [--judge-npz TAG]
Output: outputs/<ITEM_GAPS_OUT>/<cell>/annot/nuisance_readout.json (+ stdout)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
TD = HERE.parent
REPO = Path(os.environ.get("NR_REPO", TD.parents[1]))
OUT = REPO / "outputs" / os.environ.get("ITEM_GAPS_OUT", "item_gaps")
sys.path.insert(0, str(HERE))


def _mod(path, alias):
    spec = importlib.util.spec_from_file_location(alias, str(path)); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); return m


def rx(pat, flags=re.I | re.S):
    r = re.compile(pat, flags)
    return lambda t, g: float(bool(r.search(t)))


def member_share(t, g):
    m = len(re.findall(r"\[MEMBER\]|\[OWNER\]|\[COLLABORATOR\]", t)); c = len(re.findall(r"\[CONTRIBUTOR\]|\[NONE\]|\[FIRST_TIME", t))
    return (m / (m + c)) if (m + c) else np.nan


NUIS = {
    "cw_community": {"feature_thread_tag": rx(r"^\s*PROMPT:\s*\[(?!WP\])[A-Za-z]{2,3}\]")},
    "mathse_vote_score": {"self_situating": rx(r"other answers?|as noted in|as .{0,30} (pointed out|noted|showed|mentioned)|already (been )?(answered|shown|proved|given)|another (way|approach|proof)|(simpler|shorter|alternative) (proof|approach|way)|complement(ary)? (to|note)")},
    "mathse_accepted_verdict": {"self_situating": rx(r"other answers?|as noted in|as .{0,30} (pointed out|noted|showed|mentioned)|already (been )?(answered|shown|proved|given)|another (way|approach|proof)|(simpler|shorter|alternative) (proof|approach|way)|complement(ary)? (to|note)")},
    "nc_responded": {"non_rule_instrument": rx(r"policy guide|information collection|paperwork reduction|permit application|foreign air carrier|environmental (assessment|analysis|impact statement)|guideline|draft guidance")},
    "nc_outcome": {"non_rule_instrument": rx(r"policy guide|information collection|paperwork reduction|permit application|foreign air carrier|environmental (assessment|analysis|impact statement)|guideline|draft guidance")},
    "code_v3": {"bot_update": rx(r"dependabot|renovate\[bot\]|renovate bot|Bumps? \[|Automerge"),
                "status_marker": rx(r"\[(WIP|DRAFT|DO ?N'?T MERGE|IGNORE|OBSOLETE|CLOSED)\]|^Title:\s*(WIP|DRAFT)\b|autoclosed|DO NOT MERGE|Automerge: Disabled"),
                "member_comment_share": member_share},
    "peer_verdict": {"repo_link": rx(r"anonymous\.4open\.science|github\.com|gitee\.com|gitlab\.com|anonymized (link|url|repository)|code (is|will be) (publicly )?available")},
    # case-SENSITIVE: a kicker is glued to the headline ("OldburySikh groups", "NorwayTwo senior") -> lowercase
    # letter immediately followed by an uppercase letter inside the first word run; plus explicit format labels
    "homepage_curation_storygrouped": {"kicker_marker": rx(r"^\s*HEADLINE:\s*(?:[A-Z][A-Za-z&'-]{1,24}[a-z](?=[A-Z][a-z])|Exclusive|Contributor:|Live\b|Analysis:|Opinion:|Review:|Podcast|Full report|Match report|Player ratings)", re.S)},
    "press_verdict": {},  # issuer coverage rate is structural, built below
}


def issuer_rate_loo(groups, y):
    g = np.asarray(groups).astype(str); y = np.asarray(y, float); out = np.full(len(y), np.nan)
    for gg in np.unique(g):
        m = g == gg; n = m.sum()
        if n > 1:
            s = y[m].sum(); out[m] = (s - y[m]) / (n - 1)
    return out


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def residualize(v, Z, groups):
    out = np.zeros_like(v)
    Zf = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
    for tr, te in GroupKFold(5).split(Zf, v, groups):
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05).fit(Zf[tr], v[tr])
        out[te] = v[te] - m.predict(Zf[te])
    return out


def within_auc(y, s, strata):
    num = den = 0.0
    for t in np.unique(strata):
        m = strata == t
        if m.sum() < 8 or len(set(y[m])) < 2:
            continue
        w = float((y[m] == 1).sum() * (y[m] == 0).sum()); num += w * roc_auc_score(y[m], s[m]); den += w
    return float(num / den) if den else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", action="append", required=True)
    ap.add_argument("--judge-npz", default=None, help="tag of a close_<tag>_scores.npz whose 'spurious_judge' arm joins the nuisance block")
    a = ap.parse_args()
    HG = _mod(HERE / "h_gap_localization.py", "h_gap_localization_mod"); F2 = HG.F2
    SEL = _mod(HERE / "item_gap_select.py", "item_gap_select_mod")
    for cell in a.cell:
        meta, ids_E, y, groups, dense, _ = F2.load_E(cell)
        adp = F2.F2C.ADAPTERS[cell](); bank, nuis, _ = F2.align(cell, adp, ids_E, y, groups)
        r = HG.fit_arm(meta["family"], bank, dense, y, groups)
        ids = list(map(str, ids_E)); y = np.asarray(y).astype(int); groups = np.asarray(groups); dense = np.asarray(dense, float)
        texts = HG.texts_for(cell, ids)
        pT = SEL.calibrate_oof(dense, y, groups); pVA = SEL.calibrate_oof(np.asarray(r["_oof_VA_nl0"], float), y, groups)
        pVAT = SEL.calibrate_oof(np.asarray(r["_oof_VAT_nl0"], float), y, groups)
        cols, names = [], []
        for name, fn in NUIS.get(cell, {}).items():
            cols.append(np.array([fn(t, g) for t, g in zip(texts, groups)], float)); names.append(name)
        if cell == "press_verdict":
            cols.append(issuer_rate_loo(groups, y)); names.append("issuer_coverage_rate_loo")
        if a.judge_npz:
            f = OUT / cell / "annot" / f"close_{a.judge_npz}_scores.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True); arm = list(z["arm"]); X = z["X"].astype(float)
                assert [str(i) for i in z["ids"]] == ids
                for j, (st, ar) in enumerate(zip(z["statements"], arm)):
                    if ar == "spurious_judge":
                        cols.append(X[:, j]); names.append("judge: " + str(st)[:70])
        if not cols:
            print(json.dumps({"cell": cell, "note": "no nuisance channels defined"})); continue
        Z = np.column_stack(cols)
        res = {"cell": cell, "n": int(len(y)), "nuisances": {}, "raw": {"T": float(roc_auc_score(y, pT)), "VA": float(roc_auc_score(y, pVA)), "VAT": float(roc_auc_score(y, pVAT))}}
        res["raw"]["gap_T_VA"] = res["raw"]["T"] - res["raw"]["VA"]
        for j, name in enumerate(names):
            col = Z[:, j]; m = np.isfinite(col)
            d = {"prevalence_or_mean": float(np.nanmean(col)), "alone_auc": float(roc_auc_score(y[m], col[m])) if len(set(y[m])) == 2 and np.nanstd(col) > 0 else None}
            if set(np.unique(col[m])) <= {0.0, 1.0}:
                d["within_strata"] = {"T": within_auc(y, pT, np.where(m, col, -1)), "VA": within_auc(y, pVA, np.where(m, col, -1)), "VAT": within_auc(y, pVAT, np.where(m, col, -1))}
            res["nuisances"][name] = d
        rT, rVA, rVAT = (residualize(logit(pT), Z, groups), residualize(logit(pVA), Z, groups), residualize(logit(pVAT), Z, groups))
        res["residualized"] = {"T": float(roc_auc_score(y, rT)), "VA": float(roc_auc_score(y, rVA)), "VAT": float(roc_auc_score(y, rVAT))}
        res["residualized"]["gap_T_VA"] = res["residualized"]["T"] - res["residualized"]["VA"]
        bins = [j for j, nm in enumerate(names) if set(np.unique(Z[np.isfinite(Z[:, j]), j])) <= {0.0, 1.0}]
        if bins:
            key = np.array(["|".join(str(int(v)) if np.isfinite(v) else "na" for v in Z[i, bins]) for i in range(len(y))])
            res["within_all_binary_strata"] = {"T": within_auc(y, pT, key), "VA": within_auc(y, pVA, key), "VAT": within_auc(y, pVAT, key)}
        if cell == "press_verdict":  # the clean readout for an issuer effect: AUC pooled WITHIN company (no label use in the nuisance)
            res["within_company"] = {"T": within_auc(y, pT, groups.astype(str)), "VA": within_auc(y, pVA, groups.astype(str)), "VAT": within_auc(y, pVAT, groups.astype(str)),
                                     "n_companies_with_both_classes": int(sum(1 for gg in np.unique(groups.astype(str)) if len(set(y[groups.astype(str) == gg])) == 2))}
        (OUT / cell / "annot").mkdir(parents=True, exist_ok=True)
        (OUT / cell / "annot" / "nuisance_readout.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "nuisances"}), flush=True)
        for nm, d in res["nuisances"].items():
            print(f"   {nm}: prev/mean {d['prevalence_or_mean']:.3f} alone AUC {d['alone_auc']} within-strata {d.get('within_strata')}", flush=True)


if __name__ == "__main__":
    main()
