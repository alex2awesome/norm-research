#!/usr/bin/env python3
"""Builds features.parquet / manifest.json / funnel.json for the WritingPrompts
community cell (cw_community; V-exec check #31). Population: the 7,008-row
"honest" closure population (methods/taste_decomposition/closure/cw_community/
cw_honest_population.csv), which is already the exact row set the existing V
banks (outputs/rob1e_cw/*.npz, closure/cw_community/cw_ext_scores.npz) are
keyed to by `id`.

Reads only `prompt` (constraint detection) and `story` (constraint checking).
Never reads `judgement`.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # methods/vexec/fiction_humor
sys.path.insert(0, str(Path(__file__).resolve().parent))       # methods/vexec/fiction_humor/cw
from common import REPO_ROOT, out_dir, save_json  # noqa: E402
from checkers import check_constraint, extract_constraints  # noqa: E402

POPULATION_PATH = REPO_ROOT / "methods/taste_decomposition/closure/cw_community/cw_honest_population.csv"
CELL = "cw_community"


def main():
    df = pd.read_csv(POPULATION_PATH)
    assert set(["id", "prompt_id", "prompt", "story", "judgement"]).issubset(df.columns)

    detected_type_counts = Counter()
    checkable_type_counts = Counter()
    excluded_type_counts = Counter()
    n_prompts_with_any = 0
    n_prompts_with_checkable = 0
    prompts_seen = set()

    rows = []
    for _, r in df.iterrows():
        cons = extract_constraints(r["prompt"])
        if cons and r["prompt_id"] not in prompts_seen:
            n_prompts_with_any += 1
        checkable_here = [c for c in cons if c.checkable]
        if checkable_here and r["prompt_id"] not in prompts_seen:
            n_prompts_with_checkable += 1
        prompts_seen.add(r["prompt_id"])

        for c in cons:
            detected_type_counts[c.ctype] += 1
            if c.checkable:
                checkable_type_counts[c.ctype] += 1
            else:
                excluded_type_counts[c.ctype] += 1

        results = [check_constraint(c, r["story"]) for c in checkable_here]
        results = [x for x in results if x is not None]
        n_checkable = len(results)
        n_satisfied = sum(1 for x in results if x)

        rows.append({
            "id": r["id"],
            "prompt_id": r["prompt_id"],
            "group": r["prompt_id"],
            "judgement": r["judgement"],
            "dense_split": r["dense_split"],
            "n_constraints_detected": len(cons),
            "n_constraints_checkable": n_checkable,
            "has_checkable_constraint": n_checkable >= 1,
            "share_constraints_satisfied": (n_satisfied / n_checkable) if n_checkable else float("nan"),
            "any_constraint_violated": (1 if (n_checkable and n_satisfied < n_checkable) else
                                         (0 if n_checkable else float("nan"))),
            "constraint_types_detected": ",".join(sorted({c.ctype for c in cons})),
        })

    feat = pd.DataFrame(rows)
    OUT = out_dir(CELL)
    feat.to_parquet(OUT / "features.parquet")

    funnel = {
        "n_rows": int(len(df)),
        "n_unique_prompts": int(df["prompt_id"].nunique()),
        "n_unique_prompts_with_any_detected_constraint": n_prompts_with_any,
        "n_unique_prompts_with_ge1_checkable_constraint": n_prompts_with_checkable,
        "share_prompts_with_any_detected_constraint": n_prompts_with_any / df["prompt_id"].nunique(),
        "share_prompts_with_ge1_checkable_constraint": n_prompts_with_checkable / df["prompt_id"].nunique(),
        "constraint_type_counts_detected_row_level": dict(detected_type_counts),
        "constraint_type_counts_checkable_row_level": dict(checkable_type_counts),
        "constraint_type_counts_excluded_row_level": dict(excluded_type_counts),
        "excluded_types_and_reasons": {
            "compound_numeric": "multiple distinct word/sentence-count clauses in one prompt "
                                 "(e.g. a decreasing-length sentence sequence); a single limit check "
                                 "would not certify the stated property",
            "form_textmessage": "'text message' overwhelmingly describes an in-world event, not a "
                                 "formatting instruction; disambiguating needs intent, not a rule",
            "cast_count": "extracting the stated N is deterministic; verifying a story contains "
                           "exactly N distinct characters needs coreference/NER, not an identity check",
            "acrostic_unnamed": "prompt asks for an acrostic but names no target string to check against",
            "must_include_token / forbidden_word (unresolved)": "trigger phrase matched but no quoted "
                           "or listed token could be extracted deterministically",
        },
        "row_level_coverage": {
            "n_rows_with_checkable_constraint": int(feat["has_checkable_constraint"].sum()),
            "share_rows_with_checkable_constraint": float(feat["has_checkable_constraint"].mean()),
        },
    }
    save_json(OUT / "funnel.json", funnel)

    manifest = {
        "population_file": str(POPULATION_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "id", "group_column": "prompt_id", "label_column": "judgement",
        "n_rows": int(len(feat)),
        "columns": {
            "n_constraints_detected": {"class": "SURFACE", "check": 31},
            "n_constraints_checkable": {"class": "SURFACE", "check": 31},
            "has_checkable_constraint": {"class": "SURFACE (coverage flag)", "check": 31},
            "share_constraints_satisfied": {"class": "EXEC", "check": 31,
                                             "coverage": float(feat["has_checkable_constraint"].mean())},
            "any_constraint_violated": {"class": "EXEC", "check": 31,
                                         "coverage": float(feat["has_checkable_constraint"].mean())},
        },
        "checkable_constraint_types": sorted(checkable_type_counts.keys()),
        "excluded_constraint_types": sorted(excluded_type_counts.keys()),
    }
    save_json(OUT / "manifest.json", manifest)
    print(f"[{CELL}] wrote {len(feat)} rows; "
          f"{funnel['row_level_coverage']['n_rows_with_checkable_constraint']} with >=1 checkable constraint "
          f"({funnel['row_level_coverage']['share_rows_with_checkable_constraint']:.4%})")


if __name__ == "__main__":
    main()
