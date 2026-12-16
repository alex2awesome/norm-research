#!/usr/bin/env python3
"""Competition editorial-approach task (compet_editorial): English problem statements of the AtCoder problems of the L1
population (outputs/v2_analysis/dense_ceiling/cell_ac_l1.parquet, 2,495 submissions on 1,033 problems).

competition_unified/problems.parquet has titles but no statements. The statements come from the HardTests problem set
(sigcp/hardtests_problems, snapshot 06393e565b836f072fb5b9f18cad668e641337cd in the sk3 shared HF cache), whose AtCoder pids are
"atcoder_<task id>" (task id = the part of canonical_pid after "ac:"): question_title, question_content (the English statement,
as stored), url.

Reads only. Prints one JSON object to standard output: {"source": ..., "n": ..., "missing": [...], "problems": {canonical_pid:
{title, url, statement}}}. Run on sk3 with the output redirected to the laptop:
  ssh sk3 '<env>/bin/python - --l1 <repo>/outputs/v2_analysis/dense_ceiling/cell_ac_l1.parquet' < extract_ac_statements.py > ac_statements.json
"""
import argparse, glob, json, sys

import pandas as pd

HT = "/lfs/skampere3/0/shared_hf_cache/datasets--sigcp--hardtests_problems/snapshots/06393e565b836f072fb5b9f18cad668e641337cd"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--l1", required=True); ap.add_argument("--hardtests", default=HT)
    a = ap.parse_args()
    pids = sorted(set(pd.read_parquet(a.l1, columns=["canonical_pid"]).canonical_pid.astype(str)))
    want = {"atcoder_" + p.split(":", 1)[1]: p for p in pids}
    fs = sorted(glob.glob(a.hardtests + "/data/*.parquet")); assert fs, "no HardTests parquet files under " + a.hardtests
    out = {}
    for f in fs:
        d = pd.read_parquet(f, columns=["pid", "question_title", "question_content", "url"])
        d = d[d.pid.astype(str).isin(want)]
        for r in d.itertuples():
            cp = want[str(r.pid)]
            assert cp not in out, "duplicate HardTests row for " + cp
            out[cp] = dict(title=str(r.question_title), url=str(r.url), statement=str(r.question_content))
    miss = [p for p in pids if p not in out]
    json.dump(dict(source="sigcp/hardtests_problems@" + a.hardtests.rstrip("/").split("/")[-1] + " question_content", n=len(out), n_wanted=len(pids),
                   missing=miss, problems={p: out[p] for p in pids if p in out}), sys.stdout, ensure_ascii=False, sort_keys=True)


if __name__ == "__main__":
    main()
