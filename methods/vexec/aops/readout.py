#!/usr/bin/env python3
"""STEP 4 quick readout (no tuning) for the AoPS 'editorial approach' V-exec
features.

5-fold GroupKFold (group = population `group` column == `problem`) out-of-
fold AUC for:
  (i)   EXEC columns alone (answer_matches_key, answer_matches_key_strict,
        latex_compiles_share, unbalanced_braces_or_envs)
  (ii)  the existing 24 deterministic V columns alone
        (outputs/va_gemma_banks_scaleupC/aops_curation_shard{0..5}.npz,
        datasets/math/aops/va/v_features.py)
  (iii) (ii) + (i)
  (iv)  for reference only: the quoted published-V ladder, i.e. (ii) PLUS the
        3 PROXY columns that sit inside the .706/.708 number in the paper
        (is_correct_f, has_answer_f -- LLM-judge flags; p_ed -- a learned
        OOF editorial-register score). Reconstructed by hashing
        approach_verdicts_joined.parquet's `body_noquote` the same way
        build_va_population.py derived `row_id` (sha1(problem|body)[:20]),
        since that file carries no row_id of its own. This arm is NEVER an
        EXEC/SURFACE comparison -- it exists only to show what the OLD
        number actually contained, per notes/2026-09-10__vexec_audit.md
        S3.3/A.5.

Also: univariate AUC of answer_matches_key (+ its coverage), and agreement
(confusion counts) between answer_matches_key and the old LLM-judged
is_correct_f, on the subset where both exist.

Pipeline for every arm: SimpleImputer(strategy="mean") -> StandardScaler() ->
LogisticRegression(max_iter=2000). No hyperparameter search.
"""
from __future__ import annotations

import hashlib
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
OUT_DIR = REPO_ROOT / "outputs/vexec/aops"
FEATURES_PATH = OUT_DIR / "features.parquet"
READOUT_PATH = OUT_DIR / "readout.json"

V_BANK_GLOB = "outputs/va_gemma_banks_scaleupC/aops_curation_shard*.npz"
APPROACH_VERDICTS_PATH = REPO_ROOT / "datasets/math/aops/approach_verdicts_joined.parquet"
EDITORIAL_OOF_PATH = REPO_ROOT / "datasets/math/aops/editorial_register_oof.parquet"

EXEC_COLS = ["answer_matches_key", "answer_matches_key_strict",
             "latex_compiles_share", "unbalanced_braces_or_envs"]
N_SPLITS = 5


def sha1(x: str) -> str:
    return hashlib.sha1(x.encode("utf-8")).hexdigest()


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
    return float(roc_auc_score(y, oof))


def load_existing_v_bank():
    """outputs/va_gemma_banks_scaleupC/aops_curation_shard{0..5}.npz -> a
    (row_id -> 24-vector) map, v_names, in the bank's own column order."""
    files = sorted(REPO_ROOT.glob(V_BANK_GLOB))
    ids_all, V_all, v_names = [], [], None
    for f in files:
        d = np.load(f, allow_pickle=True)
        ids_all.append(np.asarray(d["ids"]).astype(str))
        V_all.append(d["V"])
        v_names = list(d["v_names"])
    ids_all = np.concatenate(ids_all)
    V_all = np.concatenate(V_all, axis=0)
    return dict(zip(ids_all, V_all)), v_names


def build_proxy_map(pop: pd.DataFrame):
    """row_id -> {is_correct_f, has_answer_f, p_ed}, reconstructed by hashing
    approach_verdicts_joined.parquet's body_noquote the same way
    build_va_population.py derived population.csv.gz's `row_id`."""
    if not APPROACH_VERDICTS_PATH.exists() or not EDITORIAL_OOF_PATH.exists():
        return {}, 0.0
    av = pd.read_parquet(APPROACH_VERDICTS_PATH)
    av = av[av["same_approach"].notna() & av["body_noquote"].notna()].drop_duplicates("post_id").copy()
    av["problem"] = av["problem"].astype(str)
    av["row_id_try"] = [sha1(f"{p}|{b.strip()}")[:20] for p, b in zip(av["problem"], av["body_noquote"])]
    oof = pd.read_parquet(EDITORIAL_OOF_PATH)[["post_id", "p_ed"]].drop_duplicates("post_id")
    av = av.merge(oof, on="post_id", how="left")
    av["is_correct_f"] = av["is_correct"].fillna(False).astype(int)
    av["has_answer_f"] = av["has_answer"].fillna(False).astype(int)
    av = av.drop_duplicates("row_id_try")
    proxy_map = av.set_index("row_id_try")[["is_correct_f", "has_answer_f", "p_ed"]].to_dict("index")
    match_rate = float(pop["row_id"].isin(proxy_map).mean())
    return proxy_map, match_rate


def main():
    feat = pd.read_parquet(FEATURES_PATH)
    y = feat["judgement"].values
    groups = feat["group"].values
    n = len(feat)

    result = {
        "n_rows": n,
        "n_groups": int(feat["group"].nunique()),
        "cv": f"GroupKFold(n_splits={N_SPLITS}), group=population `group` column (== problem)",
        "model": "SimpleImputer(mean) -> StandardScaler -> LogisticRegression(max_iter=2000)",
        "label": "judgement (same-approach-as-editorial curation label)",
        "coverage": {
            "key_available_rate": float(feat["key_available"].mean()),
            "has_extractable_answer_rate": float(feat["has_extractable_answer"].mean()),
            "checkable_rate_key_and_extract": float((feat["key_available"] & feat["has_extractable_answer"]).mean()),
            "latex_compiles_share_coverage": float(feat["latex_compiles_share"].notna().mean()),
        },
        "exec_cols_used": EXEC_COLS,
    }

    # univariate AUC of answer_matches_key (+ its strict twin), rows with a value only
    uni = {}
    for c in ["answer_matches_key", "answer_matches_key_strict"]:
        mask = feat[c].notna()
        n_avail = int(mask.sum())
        if n_avail < 20 or feat.loc[mask, c].nunique() < 2 or len(np.unique(y[mask.values])) < 2:
            uni[c] = {"n_available": n_avail, "auc": None, "note": "insufficient variation/coverage for a stable AUC"}
            continue
        auc = roc_auc_score(y[mask.values], feat.loc[mask, c].values)
        uni[c] = {"n_available": n_avail, "coverage": n_avail / n, "auc": float(auc)}
    result["univariate_auc"] = uni

    # (i) EXEC alone
    result["auc_EXEC_alone"] = oof_auc(feat[EXEC_COLS].values, y, groups)

    # (ii)/(iii) existing 24-column V bank
    v_map, v_names = load_existing_v_bank()
    feat_ids = feat["row_id"].astype(str).values
    matched = np.array([i in v_map for i in feat_ids])
    result["existing_V_bank"] = {
        "path": V_BANK_GLOB,
        "n_features": len(v_names),
        "v_names": v_names,
        "n_matched_ids": int(matched.sum()),
        "n_total": n,
    }
    if matched.all():
        Vmat = np.vstack([v_map[i] for i in feat_ids])
        result["auc_V24_alone"] = oof_auc(Vmat, y, groups)
        Vexec = np.hstack([Vmat, feat[EXEC_COLS].values])
        result["auc_V24_plus_EXEC"] = oof_auc(Vexec, y, groups)
    else:
        result["existing_V_bank"]["note"] = "id mismatch -- (ii)/(iii) skipped"

    # (iv) reference-only: V24 + the 3 PROXY columns inside the quoted .706/.708
    proxy_map, proxy_match_rate = build_proxy_map(feat)
    result["proxy_reconstruction"] = {
        "source": ["datasets/math/aops/approach_verdicts_joined.parquet (is_correct, has_answer)",
                   "datasets/math/aops/editorial_register_oof.parquet (p_ed)"],
        "join": "row_id recomputed as sha1(problem|body_noquote.strip())[:20], matched against population.csv.gz row_id",
        "match_rate": proxy_match_rate,
    }
    if matched.all() and proxy_map:
        proxy_cols = np.full((n, 3), np.nan)
        for i, rid in enumerate(feat_ids):
            rec = proxy_map.get(rid)
            if rec is not None:
                proxy_cols[i] = [rec["is_correct_f"], rec["has_answer_f"], rec["p_ed"]]
        Vquoted = np.hstack([Vmat, proxy_cols])
        result["auc_quoted_V_reference_24plus3PROXY"] = oof_auc(Vquoted, y, groups)
        result["quoted_V_reference_note"] = (
            "REFERENCE ONLY -- includes 2 LLM-judge PROXY flags and 1 learned-OOF PROXY score; "
            "not an EXEC/SURFACE arm. This is the closest reproduction of the published .706/.708 "
            "AoPS V number on THIS population/split; do not quote as if comparable to (i)-(iii)."
        )
        # is_correct_f vs answer_matches_key agreement, where both exist
        both = feat.copy()
        both["is_correct_f"] = [proxy_map.get(rid, {}).get("is_correct_f") for rid in feat_ids]
        both_mask = both["is_correct_f"].notna() & both["answer_matches_key"].notna()
        sub = both.loc[both_mask]
        if len(sub) > 0:
            a = sub["answer_matches_key"].astype(int).values
            b = sub["is_correct_f"].astype(int).values
            result["agreement_answer_matches_key_vs_llm_is_correct_f"] = {
                "n": int(len(sub)),
                "agree_rate": float((a == b).mean()),
                "confusion": {
                    "exec_true_llm_true": int(((a == 1) & (b == 1)).sum()),
                    "exec_true_llm_false": int(((a == 1) & (b == 0)).sum()),
                    "exec_false_llm_true": int(((a == 0) & (b == 1)).sum()),
                    "exec_false_llm_false": int(((a == 0) & (b == 0)).sum()),
                },
            }
    else:
        result["auc_quoted_V_reference_24plus3PROXY"] = None

    READOUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
