#!/usr/bin/env python3
"""Readout for the mathlib PR merged cell (no tuning): GroupKFold(5) by
area; arms EXEC alone / SURFACE alone / V' alone / V' + EXEC; the post-hoc
B2 columns are reported univariately with a leak warning and kept OUT of the
model arms."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from methods.vexec.math_deep.readout_common import arm, arm_matrix, univariate, dump  # noqa: E402

OUT = REPO / "outputs/vexec/math_deep/mathlib"
EXEC = ["has_sorry", "n_sorry_lines", "has_admit", "has_debug_cmds", "n_debug_cmd_lines", "has_sorry_math", "n_sorry_lines_math", "has_debug_cmds_math", "n_debug_cmd_lines_math",
        "decl_headers_wellformed_share", "any_decl_header_malformed",
        "brackets_balanced", "brackets_balanced_share", "ns_ends_match", "new_files_registered_share", "any_new_file_unregistered", "deprecated_since_share", "dup_decl_in_new_files"]
POSTHOC = ["posthoc_share_new_names_present_same_file", "posthoc_share_new_names_present_other_file", "posthoc_any_new_name_in_other_file"]
SURFACE = ["n_files", "n_lean_files", "n_new_lean_files", "n_added_lines", "n_removed_lines", "n_decls", "n_decls_touched", "n_deprecated_attrs", "n_names_new_files"]
COVER = ["diff_truncated", "n_decls_judged", "n_decls_incomplete", "n_blocks_bracket_judged", "n_new_files_ns_judged", "n_new_mathlib_files", "n_new_files_ns_unclosed_eof"]


def main():
    feat = pd.read_parquet(OUT / "features.parquet")
    vp = pd.read_parquet(OUT / "vprime.parquet")
    assert (vp["number"].values == feat["number"].values).all()
    vnames = [c for c in vp.columns if c != "number"]
    V = vp[vnames].values.astype(float)
    y = feat["judgement"].values.astype(int)
    groups = feat["area"].values
    res = {"cell": "mathlib_verdict", "n_rows": int(len(feat)), "n_groups": int(pd.Series(groups).nunique()), "pos_rate": float(y.mean()),
           "cv": "GroupKFold(5) by area", "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)"}
    res["arms"] = {
        "EXEC_alone": arm(feat, EXEC, y, groups),
        "SURFACE_alone": arm(feat, SURFACE, y, groups),
        "Vprime_alone": arm_matrix(V, vnames, y, groups),
        "Vprime_plus_EXEC": arm_matrix(V, vnames, y, groups, extra=feat, extra_cols=EXEC),
        "EXEC_hygiene_only_sorry_admit_debug": arm(feat, ["has_sorry", "n_sorry_lines", "has_admit", "has_debug_cmds", "n_debug_cmd_lines"], y, groups),
        "EXEC_hygiene_math_files_only": arm(feat, ["has_sorry_math", "n_sorry_lines_math", "has_debug_cmds_math", "n_debug_cmd_lines_math"], y, groups),
        "EXEC_defect_grade_sorry_math_debug_math_unregistered": arm(feat, ["has_sorry_math", "has_debug_cmds_math", "any_new_file_unregistered"], y, groups),
        "EXEC_syntax_only_headers_brackets_ns": arm(feat, ["decl_headers_wellformed_share", "any_decl_header_malformed", "brackets_balanced", "brackets_balanced_share", "ns_ends_match"], y, groups),
        "EXEC_registration_deprecation_dup": arm(feat, ["new_files_registered_share", "any_new_file_unregistered", "deprecated_since_share", "dup_decl_in_new_files"], y, groups),
        "DIAGNOSTIC_ONLY_posthoc_B2_alone_LEAK": arm(feat, POSTHOC, y, groups),
    }
    res["univariate"] = univariate(feat, EXEC + POSTHOC + SURFACE + COVER, y)
    res["posthoc_B2_warning"] = ("posthoc_* columns look names up in mathlib4 at HEAD (2026-09-09), AFTER every PR in the population was decided. "
                                 "A merged PR's new names exist at HEAD by construction (same file), so posthoc_share_new_names_present_same_file ~ the label; "
                                 "the other-file variant is also contaminated (later moves of merged names; later re-implementations of rejected ones). "
                                 "Reported for transparency only; excluded from EXEC arms. A time-matched index needs the mathlib tree at each PR's base commit.")
    res["by_label"] = {c: {str(k): float(v) for k, v in feat.groupby("judgement")[c].mean().items()} for c in EXEC + POSTHOC if c in feat.columns}
    res["Vprime"] = {"n_columns": len(vnames), "names": vnames}
    dump(OUT / "readout.json", res)
    print(" | ".join(f"{k}={v['auc']:.3f}" if v.get("auc") is not None else f"{k}=NA" for k, v in res["arms"].items()))
    for c in EXEC + POSTHOC:
        u = res["univariate"].get(c, {})
        print(f"  {c:45s} cov={u.get('coverage', 0):.3f} auc={u.get('auc')}")


if __name__ == "__main__":
    main()
