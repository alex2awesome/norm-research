#!/usr/bin/env python3
"""Fetch the ICLR-verdict dense-model per-row predictions and write
`peer_verdict_dense_preds.csv` (i, id, dense_split, group, judgement, p_<seed>...).

TEMPLATE ASSUMPTION THAT DOES NOT HOLD HERE, RECORDED RATHER THAN PAPERED OVER.  The
jokes_community / mathse_vote template pulls `rm_out_seed{42,1,2}/preds_{eval,test}.csv`
off sk3 -- a 3-seed dense-standard chain. This script FIRST checks sk3 for that exact
layout under `datasets/peer-review/vat_3y/dense_llama/verdict/`. It is NOT there (checked
2026-09-22, read-only): the ICLR-verdict LoRA dense model has exactly ONE trained
checkpoint (`rm_out/best_model`, no `rm_out_seed*` siblings), and even that checkpoint
has no `preds_{eval,test}.csv` sitting next to it -- only aggregate `validation_metrics.
csv` / `training_history.json` (epoch-level accuracy/AUC, not per-row probabilities).

WHERE THE PER-ROW PROBABILITIES ACTUALLY LIVE.  A EARLIER (now-superseded) campaign
already rescored this exact checkpoint over the exact same 6,030-row population with
`closure/rescore_dense_same_rows.py` (GPU inference, already run, output committed) and
left the result at the REPO-LEVEL, top-of-closure/ file `peer_verdict_dense_preds.csv`
(NOT inside any campaign subdirectory -- it predates the per-cell-directory convention).
That file is read-only input here: this script only COPIES the already-computed
`dense_prob` column into this campaign's OWN file; it runs no GPU inference (forbidden
for this task) and never writes to the old file.

ALIGNMENT.  The old file's row order was verified (2026-09-22, ad hoc check, not
committed as code) to be BYTE-IDENTICAL, row for row, to
`cells._load_peer_verdict()`'s row order (both are `verdict.jsonl` file order filtered to
bank-covered ntitle + valid judgement) -- ids, y and the jsonl's own `split` column all
match positionally, all 6,030 rows, no reordering needed. This script re-asserts that
alignment itself (id + dense_split positional equality) before writing anything, so a
future change to either file's construction cannot silently break the join.

Usage (from the campaign dir):  python3 fetch_dense.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLOSURE = HERE.parent
OLD_DENSE_PREDS = CLOSURE / "peer_verdict_dense_preds.csv"    # pre-existing, READ-ONLY
OUT = HERE / "peer_verdict_dense_preds.csv"                   # this campaign's OWN file

sys.path.insert(0, str(HERE))

PROBE_REMOTE = r'''
import os, json
BASE = "/lfs/skampere3/0/alexspan/norm-research/datasets/peer-review/vat_3y/dense_llama/verdict"
seeds = [42, 1, 2]
have = [s for s in seeds
        if os.path.exists(os.path.join(BASE, f"rm_out_seed{s}", "preds_eval.csv"))
        and os.path.exists(os.path.join(BASE, f"rm_out_seed{s}", "preds_test.csv"))]
single_preds = (os.path.exists(os.path.join(BASE, "rm_out", "preds_eval.csv"))
                or os.path.exists(os.path.join(BASE, "rm_out", "preds_test.csv")))
print(json.dumps({"multi_seed_dirs_found": have,
                   "single_checkpoint_preds_csv_found": single_preds,
                   "checkpoint_dirs": sorted(os.listdir(BASE)) if os.path.isdir(BASE) else None}))
'''


def probe_sk3():
    try:
        proc = subprocess.run(
            ["ssh", "sk3", "export HOME=/lfs/skampere3/0/alexspan; python3 -"],
            input=PROBE_REMOTE, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        return {"probe_failed": f"{type(e).__name__}: {e}"}
    return {"probe_failed": f"rc={proc.returncode} stderr={proc.stderr[-500:]}"}


def main():
    import cells as C

    probe = probe_sk3()
    print("sk3 3-seed layout probe:", json.dumps(probe))
    assert not probe.get("multi_seed_dirs_found"), (
        "sk3 now has rm_out_seed{42,1,2} dirs for peer_verdict -- re-derive per-seed "
        "predictions properly instead of falling back to the single-checkpoint path")

    assert OLD_DENSE_PREDS.exists(), (
        f"missing {OLD_DENSE_PREDS} (the pre-existing, already-GPU-scored rescore of "
        "the verdict best_model checkpoint); this script does not run new GPU inference, "
        "so if this file is gone the dense side must be rescored by hand first")
    old = pd.read_csv(OLD_DENSE_PREDS)

    d = C._load_peer_verdict()
    ids, y, dsplit = d["ids"], d["y"], d["dense_split"]
    assert len(old) == len(ids), f"{len(old)} old rows != {len(ids)} population rows"

    id_match = (old["ntitle"].astype(str).to_numpy() == np.array(ids, dtype=object)).all()
    y_match = (old["judgement"].astype(int).to_numpy() == y).all()
    split_match = (old["dense_split"].astype(str).to_numpy() == dsplit).all()
    assert id_match, "positional id (ntitle) mismatch between old dense_preds.csv and population"
    assert y_match, "positional judgement mismatch between old dense_preds.csv and population"
    assert split_match, "positional dense_split mismatch between old dense_preds.csv and population"

    out = pd.DataFrame({
        "i": np.arange(len(ids)),
        "id": ids,
        "dense_split": dsplit,
        "group": ids,               # group_column == ntitle == id for this cell
        "judgement": y,
        "p_best_model": old["dense_prob"].astype(float).to_numpy(),
    })
    out.to_csv(OUT, index=False)

    held = np.isin(dsplit, ["eval", "test"])
    from sklearn.metrics import roc_auc_score
    rep = {
        "n": int(len(ids)),
        "sk3_3seed_probe": probe,
        "source": str(OLD_DENSE_PREDS),
        "source_note": "pre-existing GPU-scored rescore of rm_out/best_model over all "
                        "6,030 population rows (rescore_dense_same_rows.py); COPIED "
                        "positionally into this campaign's own file, no new GPU work run",
        "seeds_written": ["best_model"],
        "n_seeds": 1,
        "n_seeds_note": "only one trained checkpoint exists for this cell (see module "
                        "docstring); NOT the 3-seed convention of jokes_community/"
                        "mathse_vote",
        "auc_dense_heldout": float(roc_auc_score(y[held], out["p_best_model"].to_numpy()[held])),
        "n_dense_heldout": int(held.sum()),
    }
    (HERE / "fetch_dense.report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print(f"-> {OUT} ({len(out)} rows)")


if __name__ == "__main__":
    main()
