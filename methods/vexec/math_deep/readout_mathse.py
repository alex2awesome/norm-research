#!/usr/bin/env python3
"""Readout for the three Math.SE cells (no tuning).

  mathse_accepted : features from outputs/vexec/math_deep/mathse_va, y = y_accepted (13,001 rows / 4,960 questions)
  mathse_votes    : same features, y = y_vote (11,629 rows; median-tied rows dropped)
  mathse_bounty   : outputs/vexec/math_deep/mathse_bounty, y = judgement (23,972 rows / 8,278 questions)

Arms: (i) EXEC alone, (ii) SURFACE alone, (iii) existing 28-column V bank
alone (outputs/va_gemma_banks_scaleupC/mathse_multiy_shard*.npz, or
outputs/va_gemma_banks_mathse_bounty/), (iv) V + EXEC; for votes/bounty
additionally (v) EXEC + answer_agrees_with_accepted (ADMISSIBILITY-GATED)
and (vi) V + EXEC + gated. The accepted-answer cell NEVER sees
answer_agrees_with_accepted (its features.parquet copy drops the column).
GroupKFold(5) by question_id. Per-column univariate AUC + coverage.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "methods/taste_decomposition"))
from methods.vexec.math_deep.readout_common import arm, arm_matrix, univariate, dump  # noqa: E402

EXEC_CORE = ["share_equalities_hold", "any_equality_fails", "share_chain_equalities_hold", "any_chain_equality_fails",
             "share_const_identities_hold", "share_equalities_hold_loose", "n_equality_fails",
             "share_numeric_claims_hold", "any_numeric_claim_fails",
             "latex_balanced", "braces_balanced", "envs_balanced", "left_right_balanced", "display_delims_balanced", "inline_dollars_balanced",
             "answer_agrees_with_plurality", "n_siblings_agreeing", "agrees_with_any_sibling"]
EXEC_GATED = ["answer_agrees_with_accepted"]
SURFACE = ["n_math_fragments", "n_equalities", "n_chain_equalities", "n_boxed", "n_numeric_claims"]
COVERAGE = ["n_equalities_checked", "parse_rate", "identity_checkable", "has_extractable_answer", "n_comparable_answers", "accepted_answer_extractable", "n_definitions", "n_ambiguous_equations"]


def load_bank(name: str, root: Path):
    from scaleupC_layer1 import load_scaleupC_bank
    meta, A, V, groups, shard, ids = load_scaleupC_bank(name, out=root)
    return meta, V, ids


def run_cell(cell: str, feat: pd.DataFrame, y: np.ndarray, groups: np.ndarray, V: np.ndarray, vnames, out: Path, gated_ok: bool):
    out.mkdir(parents=True, exist_ok=True)
    res = {"cell": cell, "n_rows": int(len(feat)), "n_groups": int(pd.Series(groups).nunique()), "pos_rate": float(np.mean(y)),
           "cv": "GroupKFold(5) by question_id", "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)"}
    res["arms"] = {
        "EXEC_alone": arm(feat, EXEC_CORE, y, groups),
        "SURFACE_alone": arm(feat, SURFACE, y, groups),
        "V_alone": arm_matrix(V, vnames, y, groups),
        "V_plus_EXEC": arm_matrix(V, vnames, y, groups, extra=feat, extra_cols=EXEC_CORE),
        "EXEC_identity_only_A1": arm(feat, ["share_equalities_hold", "any_equality_fails", "share_chain_equalities_hold", "any_chain_equality_fails", "share_const_identities_hold", "share_equalities_hold_loose", "n_equality_fails"], y, groups),
        "EXEC_balance_only_A2": arm(feat, ["latex_balanced", "braces_balanced", "envs_balanced", "left_right_balanced", "display_delims_balanced", "inline_dollars_balanced"], y, groups),
        "EXEC_sibling_agreement_only_A3_labelfree": arm(feat, ["answer_agrees_with_plurality", "n_siblings_agreeing", "agrees_with_any_sibling"], y, groups),
        "EXEC_numeric_claims_only_A4": arm(feat, ["share_numeric_claims_hold", "any_numeric_claim_fails"], y, groups),
    }
    if gated_ok:
        res["arms"]["EXEC_plus_GATED_agrees_with_accepted"] = arm(feat, EXEC_CORE + EXEC_GATED, y, groups)
        res["arms"]["V_plus_EXEC_plus_GATED"] = arm_matrix(V, vnames, y, groups, extra=feat, extra_cols=EXEC_CORE + EXEC_GATED)
        res["gated_caveat"] = ("answer_agrees_with_accepted compares against the ACCEPTED answer's final expression; the accepted row itself is never scored. "
                               "Acceptance is another community verdict on the same question, so this column is label-ADJACENT for votes/bounty and INADMISSIBLE for the accepted cell.")
    res["univariate"] = univariate(feat, EXEC_CORE + (EXEC_GATED if gated_ok else []) + SURFACE + COVERAGE, y)
    res["V_bank"] = {"n_columns": len(vnames), "names": list(vnames)}
    dump(out / "readout.json", res)
    print(f"[{cell}] n={len(feat)} pos={np.mean(y):.3f} | " + " | ".join(f"{k}={v['auc']:.3f}" if v.get("auc") is not None else f"{k}=NA" for k, v in res["arms"].items()), flush=True)
    return res


def main():
    root = REPO / "outputs/vexec/math_deep"
    # ---------------- accepted + votes (shared features) ----------------
    fa = pd.read_parquet(root / "mathse_va/features.parquet")
    meta, V, ids = load_bank("mathse_multiy", REPO / "outputs/va_gemma_banks_scaleupC")
    vnames = meta["v_names"]
    pos = {d: i for i, d in enumerate(ids)}
    order = np.array([pos[r] for r in fa["row_id"].astype(str)])
    Vf = V[order]
    assert len(order) == len(fa) and len(set(order)) == len(fa), "id misalignment with the V bank"
    groups = fa["question_id"].values
    # accepted cell: physically drop the gated column
    acc_dir = root / "mathse_accepted"; acc_dir.mkdir(parents=True, exist_ok=True)
    fa_acc = fa.drop(columns=["answer_agrees_with_accepted", "accepted_answer_extractable", "_accepted_flag", "_acc_source"], errors="ignore")
    fa_acc.to_parquet(acc_dir / "features.parquet", index=False)
    for fn in ("manifest.json", "funnel.json", "audit_failing_identities.csv", "audit_numeric_claims.csv", "audit_holding_identities_sample.csv"):
        if (root / "mathse_va" / fn).exists():
            shutil.copy(root / "mathse_va" / fn, acc_dir / fn)
    if not (acc_dir / "manifest.json").exists(): json.dump({"columns": {c: "see mathse_features.py" for c in fa.columns}, "note": "minimal manifest (stage-1 assembly hung; features assembled from 52/53 chunks)"}, open(acc_dir / "manifest.json", "w"))
    m = json.load(open(acc_dir / "manifest.json")); m["cell"] = "mathse_accepted"; m["label"] = "y_accepted"
    m["columns"].pop("answer_agrees_with_accepted", None); m["columns"].pop("accepted_answer_extractable", None)
    m["admissibility_note"] = "answer_agrees_with_accepted is NOT present in this cell: the accepted answer IS the label."
    json.dump(m, open(acc_dir / "manifest.json", "w"), indent=2)
    run_cell("mathse_accepted", fa_acc, fa["y_accepted"].values.astype(int), groups, Vf, vnames, acc_dir, gated_ok=False)
    # votes cell
    vot_dir = root / "mathse_votes"; vot_dir.mkdir(parents=True, exist_ok=True)
    keep = np.isfinite(fa["y_vote"].values.astype(float))
    fv = fa.loc[keep].reset_index(drop=True)
    fv.to_parquet(vot_dir / "features.parquet", index=False)
    for fn in ("manifest.json", "funnel.json", "audit_failing_identities.csv", "audit_numeric_claims.csv", "audit_holding_identities_sample.csv"):
        if (root / "mathse_va" / fn).exists():
            shutil.copy(root / "mathse_va" / fn, vot_dir / fn)
    if not (vot_dir / "manifest.json").exists(): json.dump({"columns": {c: "see mathse_features.py" for c in fv.columns}}, open(vot_dir / "manifest.json", "w"))
    m = json.load(open(vot_dir / "manifest.json")); m["cell"] = "mathse_votes"; m["label"] = "y_vote (median-tied rows dropped)"; m["n_rows"] = int(keep.sum())
    json.dump(m, open(vot_dir / "manifest.json", "w"), indent=2)
    run_cell("mathse_votes", fv, fv["y_vote"].values.astype(int), fv["question_id"].values, Vf[keep], vnames, vot_dir, gated_ok=("answer_agrees_with_accepted" in fv.columns))
    # ---------------- bounty ----------------
    if not (root / "mathse_bounty/features.parquet").exists():
        print("[mathse_bounty] features not built (stage 1 hung before this cell); skipped"); return
    fb = pd.read_parquet(root / "mathse_bounty/features.parquet")
    meta_b, Vb, ids_b = load_bank("mathse_bounty", REPO / "outputs/va_gemma_banks_mathse_bounty")
    pos_b = {d: i for i, d in enumerate(ids_b)}
    order_b = np.array([pos_b[r] for r in fb["row_id"].astype(str)])
    assert len(set(order_b)) == len(fb)
    run_cell("mathse_bounty", fb, fb["judgement"].values.astype(int), fb["question_id"].values, Vb[order_b], meta_b["v_names"], root / "mathse_bounty", gated_ok=True)


if __name__ == "__main__":
    main()
