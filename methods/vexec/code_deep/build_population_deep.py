#!/usr/bin/env python3
"""Step 1 (population), DEEP pass. Runs on sk3 (the full docker-fleet bundle
lives there; only 24/1,924 repos' diffs were ever synced to the laptop -- see
notes/2026-09-10__vexec_code.md). Walks EVERY batch_runs/<repo>/manifest.jsonl
+ diffs/*.diff on sk3 (not just the local 24-repo subset), same row/label
convention as the shallow pass's build_population.py (row_id=repo/pr_number,
judgement 1=merged/accepted 0=closed-unmerged, read ONLY from manifest.jsonl's
own field), PLUS `base_sha` (needed by Check 1) and `created_at` (needed by
Check 2's version-existed-at-PR-date test).

POP_FULL_DEEP: every (repo, pr_number) with a manifest label AND an
on-disk diff file, size <= 5MB (same cap as the shallow pass).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pandas as pd

PR_TEST_EXEC = Path(
    "/lfs/skampere3/0/alexspan/norm-research/datasets/code-review/pr_test_execution"
)
OUT_DIR = Path("/lfs/skampere3/0/alexspan/norm-research/outputs/vexec/code_deep")
MAX_DIFF_BYTES = 5_000_000

LABEL_MAP = {"accepted": 1, "merged": 1, True: 1, "rejected": 0, False: 0}


def load_manifest_rows() -> pd.DataFrame:
    rows = []
    manifests = sorted(glob.glob(str(PR_TEST_EXEC / "batch_runs/*/manifest.jsonl")))
    for mf in manifests:
        repo = Path(mf).parent.name
        for line in open(mf, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            dp = d.get("diff_path")
            if not dp:
                continue
            full = PR_TEST_EXEC / dp
            if not full.exists():
                continue
            j = d.get("judgement")
            if j not in LABEL_MAP:
                continue
            pr_number = str(d.get("pr_number"))
            size = full.stat().st_size
            rows.append({
                "row_id": f"{repo}/{pr_number}",
                "repo": repo,
                "repo_full": d.get("repo", ""),
                "pr_number": pr_number,
                "judgement": LABEL_MAP[j],
                "judgement_raw": j,
                "diff_path": dp,
                "diff_abspath": str(full),
                "diff_bytes": size,
                "size_capped": size > MAX_DIFF_BYTES,
                "created_at": d.get("created_at"),
                "base_sha": d.get("base_sha"),
                "head_sha": d.get("head_sha"),
                "author_association": d.get("author_association"),
                "author_type": d.get("author_type"),
                "draft": d.get("draft"),
            })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["row_id"], keep="first").reset_index(drop=True)
    return df


def build():
    pop = load_manifest_rows()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pop.to_parquet(OUT_DIR / "population.parquet")
    return pop


if __name__ == "__main__":
    pop = build()
    print(f"POP_FULL_DEEP: n={len(pop)} repos={pop['repo'].nunique()}")
    print(f"  size_capped: {int(pop['size_capped'].sum())}")
    print(f"  base_sha present: {pop['base_sha'].notna().sum()} "
          f"({pop['base_sha'].notna().mean():.3f})")
    print(f"  judgement value counts: {pop['judgement'].value_counts().to_dict()}")
    print(f"wrote {OUT_DIR / 'population.parquet'}")
