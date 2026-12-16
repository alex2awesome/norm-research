#!/usr/bin/env python3
"""Builds features.parquet / manifest.json / funnel.json for the caption
contest cell (caption_finalist; V-exec check #4, "Caption contests").

Task instruction: "implement only if the rules are in the data; otherwise
report 'none stated'." Verified directly against the population
(datasets/humor/caption_multiy/caption_contest_v2.jsonl, 18,838 rows, 227
contests): the only per-contest field is `contest` (an integer id); there
is no rules/prompt/word-limit text anywhere in the record (columns are
`contest, text, raw_text, judgement, role, placement, in_pool, crowd_mean,
crowd_votes, split` -- crowd_mean/crowd_votes/placement/role are all
outcome-side and never read here). The New Yorker caption contest's actual
rule ("in 25 words or less, describe...") is external convention, not
present in this dataset's records, so it cannot be checked from the data
itself per the task's own rule (EXEC must certify a STATED property of the
item; nothing in this population states the constraint per-item).

This module therefore emits n_constraints=0 for every row and documents the
"none stated" finding rather than inventing an unstated rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import REPO_ROOT, out_dir, save_json  # noqa: E402

POPULATION_PATH = REPO_ROOT / "datasets/humor/caption_multiy/caption_contest_v2.jsonl"
CELL = "caption_finalist"


def main():
    df = pd.read_json(POPULATION_PATH, lines=True)
    assert set(["contest", "text", "judgement", "role"]).issubset(df.columns)

    fields_available = sorted(df.columns.tolist())
    has_rule_field = not any(
        "rule" in c.lower() or "prompt" in c.lower() or "limit" in c.lower() or "instruction" in c.lower()
        for c in fields_available
    )

    feat = df[["contest", "judgement"]].copy()
    feat["group"] = df["contest"].astype(str)
    feat["n_constraints_detected"] = 0
    feat["n_constraints_checkable"] = 0
    feat["has_checkable_constraint"] = False
    feat["share_constraints_satisfied"] = float("nan")

    OUT = out_dir(CELL)
    feat.to_parquet(OUT / "features.parquet")

    funnel = {
        "n_rows": int(len(df)),
        "n_contests": int(df["contest"].nunique()),
        "fields_available_in_population": fields_available,
        "finding": "none stated -- no contest-rule / word-limit / prompt-instruction field exists "
                   "anywhere in this population; the only per-contest identifier is the integer "
                   "`contest` id. The New Yorker caption contest's real submission rule (a word cap) "
                   "is external convention, not a per-item stated property in this dataset, so per "
                   "the task's own EXEC definition it is not checkable from the data as given.",
        "n_rows_with_checkable_constraint": 0,
        "share_rows_with_checkable_constraint": 0.0,
    }
    save_json(OUT / "funnel.json", funnel)

    manifest = {
        "population_file": str(POPULATION_PATH.relative_to(REPO_ROOT)),
        "row_id_column": "(none stable; index within contest)", "group_column": "contest",
        "label_column": "judgement", "n_rows": int(len(feat)),
        "columns": {
            "n_constraints_detected": {"class": "SURFACE", "check": 4, "coverage": 0.0},
            "share_constraints_satisfied": {"class": "EXEC", "check": 4, "coverage": 0.0,
                                             "note": "always NaN -- see funnel.json 'finding'"},
        },
        "note": "check 4 = 'none stated' for this cell; artifacts emitted for completeness "
                "per the task's output contract, not because a check was implemented.",
    }
    save_json(OUT / "manifest.json", manifest)
    print(f"[{CELL}] wrote {len(feat)} rows; 0 checkable constraints (none stated in the data)")


if __name__ == "__main__":
    main()
