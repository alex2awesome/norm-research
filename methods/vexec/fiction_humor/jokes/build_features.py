#!/usr/bin/env python3
"""Builds features.parquet / manifest.json / funnel.json for the r/Jokes
community-upvotes cell (jokes_community; V-exec check #2 /
notes/2026-09-10__vexec_inventive_proposals.md "r/Jokes" section).

Per the task: internal identities are near-empty for this cell, so the only
admissible check is a plain, label-free "exact duplicate of another
submitted joke" flag -- computed from the item's own text against the
CORPUS's own text (not against any other item's judgement/label).
Classified SURFACE-ish per the task's own wording (a corpus self-identity
count, not a certificate of a stated property of the item) -- reported
through the same readout harness for comparability, not claimed as a new
true-EXEC result.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, save_json  # noqa: E402

POPULATION_PATH = REPO_ROOT / "methods/taste_decomposition/closure/jokes_community/jokes_community_population.csv"
CELL = "jokes_community"

_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Whitespace/case normalization only -- this is an EXACT-duplicate
    check, not a near-duplicate/fuzzy one; no other item's label is read."""
    return _WS_RE.sub(" ", str(text).strip().lower())


def main():
    df = pd.read_csv(POPULATION_PATH)
    assert set(["id", "text", "judgement", "group"]).issubset(df.columns)

    df["_norm"] = df["text"].map(normalize)
    counts = df["_norm"].value_counts()
    df["n_exact_duplicates_in_corpus"] = df["_norm"].map(counts).sub(1).astype(int)
    df["is_exact_duplicate"] = df["n_exact_duplicates_in_corpus"] > 0

    feat = df[["id", "group", "judgement", "dense_split",
               "n_exact_duplicates_in_corpus", "is_exact_duplicate"]].copy()

    OUT = out_dir(CELL)
    feat.to_parquet(OUT / "features.parquet")

    n_dup_texts = int((counts > 1).sum())
    n_rows_in_dup_group = int(counts[counts > 1].sum())
    funnel = {
        "n_rows": int(len(df)),
        "n_distinct_normalized_texts": int(df["_norm"].nunique()),
        "n_distinct_texts_with_ge2_occurrences": n_dup_texts,
        "n_rows_in_a_duplicate_group": n_rows_in_dup_group,
        "share_rows_that_are_exact_duplicates": n_rows_in_dup_group / len(df),
        "note": "checkable for every row by construction (the check is a corpus-wide "
                "text-identity lookup, not conditional on parseable prompt content); "
                "coverage is 100% but the finding is the near-total absence of exact "
                "duplicates, matching the audit's 'internal identities are near-empty' note",
    }
    save_json(OUT / "funnel.json", funnel)

    manifest = {
        "population_file": str(POPULATION_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "id", "group_column": "group", "label_column": "judgement",
        "n_rows": int(len(feat)),
        "columns": {
            "n_exact_duplicates_in_corpus": {"class": "SURFACE-ish (label-free corpus "
                "self-identity count; not a certificate of a stated property of the item)",
                "check": 2, "coverage": 1.0},
            "is_exact_duplicate": {"class": "SURFACE-ish", "check": 2, "coverage": 1.0},
        },
        "note": "no other checkable internal identity exists for this cell (task item 2); "
                "duplicate detection AGAINST OTHER ITEMS' LABELS is explicitly disallowed and "
                "not used here -- only the item's own text vs. the corpus's own text.",
    }
    save_json(OUT / "manifest.json", manifest)
    print(f"[{CELL}] wrote {len(feat)} rows; {n_rows_in_dup_group} in a duplicate group "
          f"({n_rows_in_dup_group/len(df):.4%}); {n_dup_texts} distinct duplicated texts")


if __name__ == "__main__":
    main()
