#!/usr/bin/env python3
"""Step 4 (readout), DEEP pass. Runs on the LAPTOP (not sk3) -- the existing
V bank (V_matrix_v3.parquet, the join target for the "existing V + new
EXEC" arms) lives only locally, so rather than moving it to sk3 this script
reuses the shallow pass's readout.py pattern locally on the rsynced
outputs/vexec/code_deep/features.parquet.

5-fold GroupKFold(repo) OOF AUC, LogisticRegression + StandardScaler + mean
imputation, exactly like methods/vexec/code/readout.py (reused, not
reimplemented). Two populations:

  POP_FULL_DEEP  every row of features.parquet (n=52,745, 1,182 repos) --
    (i) new-deep-EXEC alone, (iv) new-deep-SURFACE alone.
  POP_ALIGNED_DEEP  the subset whose row_id also appears in V_matrix_v3 --
    same 8-repo overlap the shallow pass found (the existing bank's own
    coverage, not something this pass can widen) -- (i)-(vi) as before, PLUS
    a combined arm folding in the shallow pass's own new-EXEC columns
    (features.parquet from the code/ shallow run) so the two passes' value-add
    can be read together.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs/vexec/code_deep"
SHALLOW_OUT_DIR = REPO_ROOT / "outputs/vexec/code"
V_MATRIX_V3 = (REPO_ROOT / "methods/taste_decomposition/closure/code_v3/"
               "abank_rescore/V_matrix_v3.parquet")

NEW_DEEP_EXEC_COLS = [
    "base_sha_present", "patch_applies_clean", "patch_applies_3way",
    "share_deps_exist", "share_dep_versions_existed_at_pr_date",
    "n_new_security_findings", "any_new_high_severity",
    "n_new_type_errors", "build_lite_go_rust_share", "build_lite_java_share",
]
NEW_DEEP_SURFACE_COLS = ["n_added_deps", "n_added_deps_checkable"]

EXISTING_V_EXEC_COLS = [
    "ve_rc", "ve_p2f", "ve_f2p", "ve_has_signal", "ve_env_bad",
    "ve_v_runner_no_output", "ve_v_env_broken_no_tests", "ve_v_no_change_all_pass",
    "ve_v_no_change_still_broken", "ve_v_env_broken_collection",
    "ve_v_baseline_build_failed", "ve_v_unknown_build_tool", "ve_v_new_passing",
    "ve_v_wall_timeout", "ve_v_no_gradle", "ve_v_fix", "ve_v_regression",
]
EXISTING_V_TEXT_COLS = [
    "vt_len_total", "vt_len_title", "vt_len_desc", "vt_len_comments", "vt_len_diff",
    "vt_n_comment_bullets", "vt_comment_mean_len", "vt_n_code_suggestions",
    "vt_n_files", "vt_n_test_files", "vt_test_file_frac", "vt_n_hunks",
    "vt_lines_added", "vt_lines_removed", "vt_add_del_ratio", "vt_desc_has_issue_ref",
    "vt_desc_n_bullets", "vt_title_has_tag", "n_review_comments",
]
SHALLOW_NEW_EXEC_COLS = [
    "patch_wellformed", "hunk_headers_consistent", "conflict_markers_present",
    "added_python_parses_share", "added_config_valid_share", "compiles_share",
    "go_parses_share", "rust_parses_share", "lint_error_count", "has_lint_error",
]


def oof_auc(X, y, groups, n_splits=5):
    if X.shape[1] == 0 or len(np.unique(y)) < 2:
        return None, None, 0
    n_splits_eff = min(n_splits, len(np.unique(groups)))
    if n_splits_eff < 2:
        return None, None, 0
    gkf = GroupKFold(n_splits=n_splits_eff)
    oof = np.full(len(y), np.nan)
    fold_aucs = []
    for tr, te in gkf.split(X, y, groups=groups):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                            LogisticRegression(max_iter=2000))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof[te] = p
        if len(np.unique(y[te])) > 1:
            fold_aucs.append(roc_auc_score(y[te], p))
    valid = ~np.isnan(oof)
    if valid.sum() == 0 or len(np.unique(y[valid])) < 2:
        return None, (float(np.mean(fold_aucs)) if fold_aucs else None), n_splits_eff
    pooled = float(roc_auc_score(y[valid], oof[valid]))
    meanf = float(np.mean(fold_aucs)) if fold_aucs else None
    return pooled, meanf, n_splits_eff


def univariate_auc(col: pd.Series, y: np.ndarray):
    s = col.astype(float)
    mask = s.notna().values
    cov = float(mask.mean())
    if mask.sum() < 5 or len(np.unique(y[mask])) < 2 or s[mask].std() == 0:
        return {"coverage": cov, "n_applicable": int(mask.sum()), "auc": None}
    auc = float(roc_auc_score(y[mask], s[mask]))
    return {"coverage": cov, "n_applicable": int(mask.sum()), "auc": auc}


def run_arm(df: pd.DataFrame, cols: list, label_col="judgement", group_col="repo"):
    cols_present = [c for c in cols if c in df.columns]
    dropped_all_nan = [c for c in cols_present if df[c].notna().sum() == 0]
    cols_present = [c for c in cols_present if c not in dropped_all_nan]
    if not cols_present:
        return {"n_cols": 0, "pooled_oof_auc": None, "mean_fold_auc": None,
                "n_folds": 0, "cols_used": [], "dropped_all_nan": dropped_all_nan}
    X = df[cols_present].astype(float).values
    y = df[label_col].astype(int).values
    groups = df[group_col].astype(str).values
    pooled, meanf, nf = oof_auc(X, y, groups)
    return {"n_cols": len(cols_present), "cols_used": cols_present,
            "n_rows": int(len(df)), "n_repos": int(df[group_col].nunique()),
            "pos_rate": float(y.mean()),
            "pooled_oof_auc": pooled, "mean_fold_auc": meanf, "n_folds": nf,
            "dropped_all_nan": dropped_all_nan}


def main():
    feat = pd.read_parquet(OUT_DIR / "features.parquet")
    feat = feat[~feat["size_capped"]].reset_index(drop=True)
    # bool -> float so LogisticRegression/imputer treat them uniformly
    for c in ["base_sha_present", "patch_applies_clean", "patch_applies_3way",
              "any_new_high_severity"]:
        if c in feat.columns:
            feat[c] = feat[c].astype("float")

    vm = pd.read_parquet(V_MATRIX_V3)
    vm["row_id"] = vm["repo"].astype(str) + "/" + vm["pr_number"].astype(str)

    shallow_path = SHALLOW_OUT_DIR / "features.parquet"
    shallow_feat = None
    if shallow_path.exists():
        shallow_feat = pd.read_parquet(shallow_path)
        shallow_feat = shallow_feat[~shallow_feat["size_capped"]]

    results = {"pop_full_deep": {"n": int(len(feat)), "n_repos": int(feat["repo"].nunique())},
              "pop_aligned_deep": {}}

    print(f"POP_FULL_DEEP: n={len(feat)} repos={feat['repo'].nunique()}")
    results["pop_full_deep"]["arms"] = {}
    for name, cols in [("i_new_deep_exec_alone", NEW_DEEP_EXEC_COLS),
                       ("iv_new_deep_surface_alone", NEW_DEEP_SURFACE_COLS)]:
        r = run_arm(feat, cols)
        results["pop_full_deep"]["arms"][name] = r
        print(f"  [full n={len(feat)}] {name:32s} cols={r['n_cols']:2d} "
              f"pooled={r['pooled_oof_auc']} mean_fold={r['mean_fold_auc']}")

    print("\nunivariate AUC (POP_FULL_DEEP) per new deep-EXEC column:")
    uni = {}
    y_full = feat["judgement"].astype(int).values
    for c in NEW_DEEP_EXEC_COLS + NEW_DEEP_SURFACE_COLS:
        if c not in feat.columns:
            continue
        u = univariate_auc(feat[c], y_full)
        uni[c] = u
        print(f"  {c:42s} coverage={u['coverage']:.3f} n={u['n_applicable']:5d} auc={u['auc']}")
    results["univariate_pop_full_deep"] = uni

    # ---------------------------------------------------------- POP_ALIGNED
    aligned = feat.merge(vm, on="row_id", how="inner", suffixes=("", "_vbank"))
    print(f"\nPOP_ALIGNED_DEEP: n={len(aligned)} repos={aligned['repo'].nunique()}")
    results["pop_aligned_deep"] = {"n": int(len(aligned)),
                                    "n_repos": int(aligned["repo"].nunique()), "arms": {}}
    arms = {
        "i_new_deep_exec_alone": NEW_DEEP_EXEC_COLS,
        "ii_existing17_exec_alone": EXISTING_V_EXEC_COLS,
        "iii_existing17_plus_new_deep_exec": EXISTING_V_EXEC_COLS + NEW_DEEP_EXEC_COLS,
        "iv_new_deep_surface_alone": NEW_DEEP_SURFACE_COLS,
        "v_existing_full_V_alone": EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS,
        "vi_full_V_plus_new_deep_exec": EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS + NEW_DEEP_EXEC_COLS,
    }
    for name, cols in arms.items():
        r = run_arm(aligned, cols)
        results["pop_aligned_deep"]["arms"][name] = r
        print(f"  [aligned n={len(aligned)}] {name:38s} cols={r['n_cols']:2d} "
              f"pooled={r['pooled_oof_auc']} mean_fold={r['mean_fold_auc']}")

    if shallow_feat is not None:
        aligned_both = aligned.merge(shallow_feat[["row_id"] + SHALLOW_NEW_EXEC_COLS],
                                     on="row_id", how="inner", suffixes=("", "_shallow"))
        r = run_arm(aligned_both,
                   EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS + SHALLOW_NEW_EXEC_COLS
                   + NEW_DEEP_EXEC_COLS)
        results["pop_aligned_deep"]["arms"]["vii_full_V_plus_shallow_exec_plus_deep_exec"] = r
        print(f"  [aligned+shallow n={len(aligned_both)}] "
              f"vii_full_V_plus_shallow_exec_plus_deep_exec cols={r['n_cols']:2d} "
              f"pooled={r['pooled_oof_auc']} mean_fold={r['mean_fold_auc']}")

    (OUT_DIR / "readout.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"\nwrote {OUT_DIR / 'readout.json'}")


if __name__ == "__main__":
    main()
