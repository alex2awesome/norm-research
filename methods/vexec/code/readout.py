#!/usr/bin/env python3
"""Step 4: no-tuning readout. 5-fold GroupKFold (group=repo) out-of-fold AUC,
sklearn LogisticRegression(max_iter=2000) + StandardScaler + mean imputation,
for six feature-matrix variants, run on TWO populations:

  POP_ALIGNED (n=675, 8 repos) -- the subset of our new-feature population that
    also appears in the existing V bank (V_matrix_v3.parquet), so (ii),(iii),
    (v),(vi) can be computed at all, and so (i)/(iv) are reported on the SAME
    rows for an apples-to-apples comparison against the existing-bank arms
    (standing rule: same split/same input or no claim).
  POP_FULL (n=5,919, 24 repos) -- every row we could compute the new checks
    for, reported for (i) and (iv) only (no existing V bank to join), as a
    higher-power secondary check.

Also: per-new-EXEC-column univariate AUC + coverage (on POP_FULL, for power),
and the ve_builds diagnostic (derived from the EXISTING bank, reported but
excluded from all "new EXEC" arms).
"""
from __future__ import annotations

import json
import sys
import warnings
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

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs/vexec/code"
V_MATRIX_V3 = (REPO_ROOT / "methods/taste_decomposition/closure/code_v3/"
               "abank_rescore/V_matrix_v3.parquet")

NEW_EXEC_COLS = [
    "patch_wellformed", "hunk_headers_consistent", "conflict_markers_present",
    "added_python_parses_share", "added_config_valid_share", "compiles_share",
    "lint_error_count", "has_lint_error",
]
# Coordinator follow-up (2026-09-08): go_parses_share/rust_parses_share are
# already folded into compiles_share (pooled py+js+go+rust); kept as their
# own columns too and added here as an EXTRA arm (v2) alongside, not instead
# of, the original 8-column v1 bundle, so the before/after is comparable.
NEW_EXEC_COLS_V2 = NEW_EXEC_COLS + ["go_parses_share", "rust_parses_share"]
NEW_SURFACE_COLS = [
    "n_test_files_touched", "n_added_test_functions",
    "debug_artifact_count", "has_debug_artifact",
]
EXISTING_V_EXEC_COLS = [  # the 17 test-execution columns, unmodified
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


def oof_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5):
    """GroupKFold OOF AUC. Columns are mean-imputed + standardized inside each
    fold (fit on train only). Returns (pooled_oof_auc, mean_fold_auc, n_folds_used)
    or (None, None, 0) if there's no usable signal (e.g. zero columns, or a
    single class overall)."""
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
    # drop columns that are 100% NaN on this population (e.g. rust_parses_share,
    # 0% coverage -- no .rs files anywhere in this corpus): SimpleImputer's
    # per-fold mean of an all-NaN column is itself NaN, which would otherwise
    # propagate NaNs into StandardScaler/LogisticRegression and crash the fit.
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
    vm = pd.read_parquet(V_MATRIX_V3)
    vm["row_id"] = vm["repo"].astype(str) + "/" + vm["pr_number"].astype(str)

    # ---------------------------------------------------------- POP_ALIGNED
    aligned = feat.merge(vm, on="row_id", how="inner", suffixes=("", "_vbank"))
    aligned = aligned[~aligned["size_capped"]].reset_index(drop=True)
    print(f"POP_ALIGNED: n={len(aligned)} repos={aligned['repo'].nunique()}")

    results = {"pop_aligned": {"n": int(len(aligned)),
                                "n_repos": int(aligned["repo"].nunique())},
               "pop_full": {}}

    arms_aligned = {
        "i_new_exec_alone": NEW_EXEC_COLS,
        "ii_existing17_exec_alone": EXISTING_V_EXEC_COLS,
        "iii_existing17_plus_new_exec": EXISTING_V_EXEC_COLS + NEW_EXEC_COLS,
        "iv_surface_alone": NEW_SURFACE_COLS,
        "v_existing_full_V_alone": EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS,
        "vi_full_V_plus_new_exec": EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS + NEW_EXEC_COLS,
    }
    results["pop_aligned"]["arms"] = {}
    for name, cols in arms_aligned.items():
        r = run_arm(aligned, cols)
        results["pop_aligned"]["arms"][name] = r
        print(f"  [aligned n={len(aligned)}] {name:32s} cols={r['n_cols']:2d} "
              f"pooled_oof_auc={r['pooled_oof_auc']} mean_fold_auc={r['mean_fold_auc']}")

    # EXTRA LINE (coordinator follow-up, 2026-09-08): go_parses_share/
    # rust_parses_share folded in -- rerun (i) and (vi) as v2, reported
    # alongside (not replacing) the v1 arms above for a clean before/after.
    arms_aligned_v2 = {
        "i_new_exec_alone_v2_plus_go_rust": NEW_EXEC_COLS_V2,
        "vi_full_V_plus_new_exec_v2_plus_go_rust":
            EXISTING_V_EXEC_COLS + EXISTING_V_TEXT_COLS + NEW_EXEC_COLS_V2,
    }
    for name, cols in arms_aligned_v2.items():
        r = run_arm(aligned, cols)
        results["pop_aligned"]["arms"][name] = r
        print(f"  [aligned n={len(aligned)}] {name:38s} cols={r['n_cols']:2d} "
              f"pooled_oof_auc={r['pooled_oof_auc']} mean_fold_auc={r['mean_fold_auc']} "
              f"dropped_all_nan={r.get('dropped_all_nan')}")

    # ----------------------------------------------------------- POP_FULL
    full = feat[~feat["size_capped"]].reset_index(drop=True)
    print(f"\nPOP_FULL: n={len(full)} repos={full['repo'].nunique()}")
    results["pop_full"]["n"] = int(len(full))
    results["pop_full"]["n_repos"] = int(full["repo"].nunique())
    results["pop_full"]["arms"] = {}
    for name, cols in [("i_new_exec_alone", NEW_EXEC_COLS),
                       ("iv_surface_alone", NEW_SURFACE_COLS),
                       ("i_new_exec_alone_v2_plus_go_rust", NEW_EXEC_COLS_V2)]:
        r = run_arm(full, cols)
        results["pop_full"]["arms"][name] = r
        print(f"  [full n={len(full)}] {name:38s} cols={r['n_cols']:2d} "
              f"pooled_oof_auc={r['pooled_oof_auc']} mean_fold_auc={r['mean_fold_auc']}")

    # ------------------------------------------------ univariate + coverage
    print("\nunivariate AUC (POP_FULL, larger n) per new EXEC column:")
    uni = {}
    y_full = full["judgement"].astype(int).values
    for c in NEW_EXEC_COLS_V2 + NEW_SURFACE_COLS:
        if c not in full.columns:
            continue
        u = univariate_auc(full[c], y_full)
        uni[c] = u
        print(f"  {c:32s} coverage={u['coverage']:.3f} n={u['n_applicable']:5d} auc={u['auc']}")
    results["univariate_pop_full"] = uni

    # ve_builds diagnostic (derived from existing bank; NOT part of any arm above)
    if "ve_builds" in full.columns:
        u = univariate_auc(full["ve_builds"], y_full)
        results["ve_builds_diagnostic_pop_full"] = u
        print(f"\nve_builds (derived, diagnostic only): coverage={u['coverage']:.3f} "
              f"n={u['n_applicable']} auc={u['auc']}")
        # cross-check against existing ve_env_bad on the aligned population
        if "ve_env_bad" in aligned.columns and "ve_builds" in aligned.columns:
            both = aligned[["ve_builds", "ve_env_bad"]].dropna()
            if len(both):
                implied_builds = 1 - both["ve_env_bad"]
                agree = float((both["ve_builds"] == implied_builds).mean())
                results["ve_builds_vs_existing_ve_env_bad_agreement_aligned"] = {
                    "n": int(len(both)), "agreement_rate": agree,
                }
                print(f"ve_builds vs (1-ve_env_bad) agreement on aligned overlap "
                      f"(n={len(both)}): {agree:.4f}")

    (OUT_DIR / "readout.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"\nwrote {OUT_DIR / 'readout.json'}")


if __name__ == "__main__":
    main()
