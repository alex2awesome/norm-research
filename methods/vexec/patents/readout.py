#!/usr/bin/env python3
"""STEP 3/4 readout (no tuning) for the patents claim-fell V-exec features.

5-fold GroupKFold (group = app_id) out-of-fold AUC for:
  (i)   EXEC (+EXEC-lite/EXEC-formal) columns alone
  (ii)  SURFACE count columns alone (n_dependent_refs, n_definite_phrases,
        claim_depth -- per task step 1f)
  (iii) the EXISTING 7-column lexical-overlap V bank alone (notebooks/data/
        patents_va_features.csv, row-order-aligned with the population file --
        INADMISSIBLE: built against a label-conditional candidate set, see
        notes/2026-09-10__vexec_audit.md sec 3.2/A.7. Reported here ONLY
        because the task asked for it when alignment is easy; never to be
        read as a legitimate baseline.)
  (iv)  existing V bank + EXEC columns (same inadmissibility caveat)
plus univariate AUC per EXEC column with coverage.

Pipeline for every arm: SimpleImputer(strategy="mean") -> StandardScaler() ->
LogisticRegression(max_iter=2000). No hyperparameter search.

`claim_num` is NEVER used as a feature anywhere in this script (see
checks.py / build_features.py docstrings: patents_verdict_layer1.py's own
"special_rule" documents this cell's dense-model AUC as ~70-85% driven by
the printed claim ordinal, a construction artifact).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "outputs/vexec/patents"
FEATURES_PATH = OUT_DIR / "features.parquet"
CLAIMS_PATH = REPO_ROOT / "methods/taste_decomposition/data_cache/patents_option3_claims_slim.jsonl"
EXISTING_V_CSV = REPO_ROOT / "notebooks/data/patents_va_features.csv"
READOUT_PATH = OUT_DIR / "readout.json"

EXEC_COLS = [
    "dep_precedes",
    "dep_category_compatible",
    "dependency_resolves",
    "no_multiple_dependency_on_multiple",
    "antecedent_basis_share",
    "any_missing_antecedent",
    "independent_claim_has_transition",
    "app_claim_numbering_contiguous_in_corpus",
]
# corpus-availability diagnostic, NOT scored as EXEC (see manifest.json class)
DIAGNOSTIC_COLS = ["dep_target_present_in_corpus"]
SURFACE_COLS = ["n_dependent_refs", "n_definite_phrases", "claim_depth"]

V_EXISTING_COLS = ["v_max_lexoverlap", "v_mean_lexoverlap", "v_count_lexhit",
                   "v_element_wordlen", "v_n_refs", "v_max_spanlen", "v_mean_spanlen"]

N_SPLITS = 5


def oof_auc(X, y, groups):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, groups):
        pipe = make_pipeline(
            SimpleImputer(strategy="mean"),
            StandardScaler(),
            LogisticRegression(max_iter=2000),
        )
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof


def univariate(col_vals, y, name):
    mask = ~np.isnan(col_vals)
    n_avail = int(mask.sum())
    if n_avail < 20 or len(np.unique(col_vals[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return {"n_available": n_avail, "auc": None, "note": "insufficient variation/coverage for a stable AUC"}
    return {"n_available": n_avail, "auc": float(roc_auc_score(y[mask], col_vals[mask]))}


def main():
    feat = pd.read_parquet(FEATURES_PATH)

    labels = []
    with open(CLAIMS_PATH) as fh:
        for line in fh:
            labels.append(json.loads(line)["label"])
    assert len(labels) == len(feat), "row-count mismatch between features.parquet and the population file"
    y = np.array([1.0 if lab == "pos" else 0.0 for lab in labels])
    groups = feat["app_id"].values
    n = len(feat)

    result = {
        "cell": "patents_verdict (claim-fell)",
        "n_claims": n,
        "n_applications": int(feat["app_id"].nunique()),
        "pos_rate": float(y.mean()),
        "cv": f"GroupKFold(n_splits={N_SPLITS}), group=app_id",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "exec_cols_used": EXEC_COLS,
        "surface_cols_used": SURFACE_COLS,
        "diagnostic_cols_not_scored_as_exec": DIAGNOSTIC_COLS,
        "coverage": {
            "share_dependent": float(feat["is_dependent"].mean()),
            "share_multiple_dependent": float(feat["is_multiple_dependent"].mean()),
            "share_omnibus_reference": float(feat["is_omnibus_reference"].mean()),
            "share_dep_precedes_checkable": float(feat["dep_precedes"].notna().mean()),
            "share_dependency_resolves_checkable": float(feat["dependency_resolves"].notna().mean()),
            "share_no_multi_on_multi_checkable": float(feat["no_multiple_dependency_on_multiple"].notna().mean()),
            "share_antecedent_share_checkable": float(feat["antecedent_basis_share"].notna().mean()),
            "share_independent_transition_checkable": float(feat["independent_claim_has_transition"].notna().mean()),
            "share_target_present_in_corpus_among_dependent": float(
                feat.loc[feat["is_dependent"] == 1.0, "dep_target_present_in_corpus"].mean()),
            "share_claim_depth_censored_among_dependent": float(
                feat.loc[feat["is_dependent"] == 1.0, "claim_depth_censored"].mean()),
        },
    }

    # univariate AUC per EXEC column (+ the non-EXEC diagnostic, reported separately)
    uni = {}
    for c in EXEC_COLS:
        uni[c] = univariate(feat[c].values.astype(float), y, c)
    result["univariate_auc_per_exec_col"] = uni
    result["univariate_auc_diagnostic_not_exec"] = {
        c: univariate(feat[c].values.astype(float), y, c) for c in DIAGNOSTIC_COLS
    }
    result["univariate_auc_per_surface_col"] = {
        c: univariate(feat[c].values.astype(float), y, c) for c in SURFACE_COLS
    }

    # (i) EXEC alone
    auc_exec, _ = oof_auc(feat[EXEC_COLS].values, y, groups)
    result["auc_EXEC_alone"] = float(auc_exec)

    # (ii) SURFACE alone
    auc_surface, _ = oof_auc(feat[SURFACE_COLS].values, y, groups)
    result["auc_SURFACE_alone"] = float(auc_surface)

    # --- confound diagnostic: app_n_claims_in_corpus (how many of an
    # application's claims got SAMPLED into this file) is not a claim-
    # structure check at all -- it is a corpus-construction fact -- yet it
    # alone predicts the label about as well as, or better than, the EXEC/
    # SURFACE arms above (see notes/2026-09-10__vexec_patents.md caveats).
    # Reported here so the headline EXEC/SURFACE numbers are never read
    # without this context, mirroring the already-documented claim-ordinal
    # landmine in patents_verdict_layer1.py's own special_rule.
    nclaims = feat[["app_n_claims_in_corpus"]].values
    auc_conf, _ = oof_auc(nclaims, y, groups)
    auc_exec_conf, _ = oof_auc(np.hstack([feat[EXEC_COLS].values, nclaims]), y, groups)
    auc_surf_conf, _ = oof_auc(np.hstack([feat[SURFACE_COLS].values, nclaims]), y, groups)
    result["confound_diagnostic"] = {
        "note": (
            "app_n_claims_in_corpus (a pure corpus-sampling-density fact, computed "
            "with NO claim-drafting content at all) predicts the fell/not-fell label "
            "on its own about as well as, or better than, the EXEC arm below. This is "
            "a NEW landmine parallel to patents_verdict_layer1.py's documented finding "
            "that this cell's dense AUC is 70-85% driven by the printed claim ordinal: "
            "applications contributing more sampled claim-rows to this file skew "
            "heavily toward higher fell-rates (pos_rate rises monotonically from 0.32 "
            "at app_n_claims_in_corpus=1 to 0.85-0.89 at 10-14; see notes). "
            "dep_target_present_in_corpus correlates r=+0.43 with this confound, so "
            "several EXEC columns' COVERAGE (not their computed VALUE) is entangled "
            "with it via mean-imputation's missingness-as-a-level effect. The EXEC-"
            "plus-confound and SURFACE-plus-confound arms below show the residual "
            "lift once the confound is included as an explicit covariate: EXEC's "
            "headline 'alone' AUC should be read in that light, not as clean evidence "
            "that the formal checks predict examiner rejection."
        ),
        "auc_app_n_claims_in_corpus_ALONE": float(auc_conf),
        "auc_EXEC_plus_confound": float(auc_exec_conf),
        "auc_SURFACE_plus_confound": float(auc_surf_conf),
        "exec_incremental_over_confound_alone": float(auc_exec_conf - auc_conf),
        "surface_incremental_over_confound_alone": float(auc_surf_conf - auc_conf),
        "pos_rate_by_app_n_claims_in_corpus": {
            str(int(k)): {"pos_rate": float(v), "n": int(c)}
            for k, v, c in (
                feat.assign(_y=y)
                .groupby("app_n_claims_in_corpus")["_y"]
                .agg(["mean", "count"])
                .reset_index()
                .query("app_n_claims_in_corpus <= 15")
                .itertuples(index=False, name=None)
            )
        },
    }

    # (iii)/(iv) existing (inadmissible) 7-column V bank, row-order-aligned
    if EXISTING_V_CSV.exists():
        vcsv = pd.read_csv(EXISTING_V_CSV)
        assert len(vcsv) == n, f"row-count mismatch: existing V csv={len(vcsv)} features={n}"
        # alignment sanity check on shared fields (mirrors patents_verdict_layer1.py's
        # own CSV<->jsonl join check): fell (label) and v_n_refs must agree row-for-row
        claims_raw = [json.loads(l) for l in open(CLAIMS_PATH)]
        mism = 0
        for c, j in zip(vcsv.itertuples(index=False), claims_raw):
            fell_ok = int(c.fell) == (1 if j["label"] == "pos" else 0)
            nrefs_ok = int(c.v_n_refs) == int(j["n_refs"])
            mism += not (fell_ok and nrefs_ok)
        result["existing_V_bank"] = {
            "path": str(EXISTING_V_CSV.relative_to(REPO_ROOT)),
            "cols": V_EXISTING_COLS,
            "n_rows": int(len(vcsv)),
            "alignment_mismatches_on_fell_and_v_n_refs": int(mism),
            "admissibility": "INADMISSIBLE -- built against a label-conditional candidate set "
                              "(positives get the examiner's gold reference appended; negatives "
                              "never do). Reported here only because the task asked for it when "
                              "alignment is easy; see notes/2026-09-10__vexec_audit.md sec 3.2/A.7.",
        }
        if mism == 0:
            Vmat = vcsv[V_EXISTING_COLS].values
            auc_v, _ = oof_auc(Vmat, y, groups)
            result["auc_V_existing_INADMISSIBLE"] = float(auc_v)
            Vexec = np.hstack([Vmat, feat[EXEC_COLS].values])
            auc_vexec, _ = oof_auc(Vexec, y, groups)
            result["auc_V_existing_INADMISSIBLE_plus_EXEC"] = float(auc_vexec)
        else:
            result["existing_V_bank"]["note"] = "alignment check FAILED -- (iii)/(iv) skipped"
    else:
        result["existing_V_bank"] = None

    READOUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
