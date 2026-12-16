#!/usr/bin/env python3
"""Step 1 (population). Walk the local pr_test_execution docker-fleet bundle
(datasets/code-review/pr_test_execution/batch_runs/<repo>/manifest.jsonl +
.../diffs/*.diff) and build the row set we can compute V-exec/code features
for: PRs with (a) a local diff/patch file that actually exists on disk and
(b) a resolvable merged/closed-unmerged label.

This is a READ-ONLY survey script; it does not touch datasets/code-review or
any other existing data file. Output is only used in-process by
extract_features.py (nothing is written here).

Two populations are distinguished (see notes/2026-09-10__vexec_code.md):
  POP_FULL    every (repo, pr_number) below -- 24 repos, whatever n that is.
  POP_ALIGNED the subset of POP_FULL whose row_id also appears in the existing
              V bank (methods/taste_decomposition/closure/code_v3/abank_rescore/
              V_matrix_v3.parquet, 11,452 rows = code_v3 eval+test splits) --
              this is the id-alignment used for readouts that must join the
              existing 17 V_exec / 19 V_text columns.

dense_standard_v3's own split/*.csv (the true train/eval/test population + the
enriched title+desc+comments+diff text) lives only on sk3
(/lfs/skampere3/.../datasets/code-review/dense_standard_v3) and was NOT synced
locally -- confirmed absent under datasets/code-review/. Per the "no ssh, no
network" constraint we do not fetch it; POP_FULL/POP_ALIGNED as defined here
are what's locally computable, and the notes file says so explicitly rather
than silently reporting a smaller number as if it were the whole corpus.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
PR_TEST_EXEC = REPO_ROOT / "datasets/code-review/pr_test_execution"
V_MATRIX_V3 = (REPO_ROOT / "methods/taste_decomposition/closure/code_v3/"
               "abank_rescore/V_matrix_v3.parquet")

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
            rows.append({
                "row_id": f"{repo}/{pr_number}",
                "repo": repo,
                "pr_number": pr_number,
                "judgement": LABEL_MAP[j],
                "judgement_raw": j,
                "diff_path": dp,
                "diff_abspath": str(full),
                "diff_bytes": full.stat().st_size,
                "created_at": d.get("created_at"),
                "author_association": d.get("author_association"),
                "author_type": d.get("author_type"),
                "draft": d.get("draft"),
            })
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["row_id"], keep="first").reset_index(drop=True)
    return df


def load_aligned_ids() -> tuple[set, pd.DataFrame]:
    vm = pd.read_parquet(V_MATRIX_V3)
    vm["row_id"] = vm["repo"].astype(str) + "/" + vm["pr_number"].astype(str)
    return set(vm["row_id"]), vm


def build():
    pop_full = load_manifest_rows()
    aligned_ids, vm = load_aligned_ids()
    pop_full["in_aligned_pop"] = pop_full["row_id"].isin(aligned_ids)
    # sanity: label agreement on the overlap (manifest-derived vs existing-bank judgement)
    ov = pop_full.merge(vm[["row_id", "judgement", "split"]], on="row_id",
                         how="left", suffixes=("", "_vbank"))
    aligned = ov[ov["in_aligned_pop"]]
    disagree = int((aligned["judgement"] != aligned["judgement_vbank"]).sum())
    return pop_full.merge(vm[["row_id", "split"]], on="row_id", how="left"), disagree


if __name__ == "__main__":
    pop, disagree = build()
    print(f"POP_FULL: n={len(pop)} repos={pop['repo'].nunique()}")
    print(f"POP_ALIGNED: n={int(pop['in_aligned_pop'].sum())} "
          f"repos={pop[pop['in_aligned_pop']]['repo'].nunique()}")
    print(f"label disagreement on aligned overlap: {disagree} (must be 0)")
    assert disagree == 0, "manifest label disagrees with existing V-bank judgement on overlap"
