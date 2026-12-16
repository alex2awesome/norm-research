#!/usr/bin/env python3
"""V4/code: re-emit the code_v3 corpus of record as a dense_standard-conformant
bundle for the Llama-LoRA retrain that replaces the withheld ModernBERT arm.

Runs ON sk3 (source: datasets/code-review/dense_standard_v3/). Preserves the
frozen repo-disjoint splits verbatim (same rows, same halves); only the column
layout changes to the house convention (text,judgement,group,row_id; split
files = full row copies). Label polarity check asserted: 1 = merged.
Declared deviations (recorded in manifest): trainer max_length 4096 (the old
arm's 512/2048 budgets truncated below the median enriched text) and
class_weight_auto (pos rate ~.80).
"""
import json
import hashlib
from pathlib import Path

import pandas as pd

SRC = Path("/lfs/skampere3/0/alexspan/norm-research/datasets/code-review/dense_standard_v3")
OUT = Path("/lfs/skampere3/0/alexspan/norm-research/datasets/code-review/dense_llama_v3")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "split").mkdir(exist_ok=True)

parts = {}
for leg in ("train", "eval", "test"):
    df = pd.read_csv(SRC / "split" / f"{leg}.csv")
    need = {"repo", "pr_number", "text", "judgement"}
    assert need <= set(df.columns), f"{leg}: missing {need - set(df.columns)}"
    out = pd.DataFrame({
        "text": df["text"],
        "judgement": df["judgement"].astype(int),
        "group": df["repo"],
        "row_id": df["repo"].astype(str) + "/" + df["pr_number"].astype(str),
    })
    assert out["row_id"].is_unique, f"{leg}: duplicate (repo, pr_number)"
    parts[leg] = out

all_ids = pd.concat([p["row_id"] for p in parts.values()])
assert all_ids.is_unique, "cross-leg row_id duplicates"
repos = {leg: set(p["group"]) for leg, p in parts.items()}
assert not (repos["train"] & repos["eval"]), "train/eval repo overlap"
assert not (repos["train"] & repos["test"]), "train/test repo overlap"
assert not (repos["eval"] & repos["test"]), "eval/test repo overlap"

data = pd.concat(parts.values(), ignore_index=True)
pos = float(data["judgement"].mean())
assert 0.75 < pos < 0.85, f"pos rate {pos} outside expected ~.80 (polarity check)"

data.to_csv(OUT / "data.csv", index=False)
for leg, p in parts.items():
    p.to_csv(OUT / "split" / f"{leg}.csv", index=False)

manifest = {
    "cell": "code_v3 GitHub PR merged (verdict) — Llama-LoRA dense retrain",
    "source": str(SRC) + " (frozen repo-disjoint splits reused VERBATIM)",
    "n": int(len(data)),
    "n_per_leg": {leg: int(len(p)) for leg, p in parts.items()},
    "pos_rate": pos,
    "pos_rate_per_leg": {leg: float(p["judgement"].mean()) for leg, p in parts.items()},
    "n_repos_per_leg": {leg: int(p["group"].nunique()) for leg, p in parts.items()},
    "group_column": "repo",
    "y_definition": "1 = merged, 0 = closed-unmerged (v3 polarity)",
    "text": "v3 enriched rendering (title+description+review comments+diff, 24,000-char cap) — unchanged",
    "deviation_from_original_pipeline": [
        "trainer max_length 4096 (old ModernBERT arm read 512 tokens; standard "
        "recipe's 1024/2048 still truncates below the median 6,801-token text)",
        "class_weight_auto (pos ~.80)",
    ],
    "readout": "within-repo n-weighted AUC, repos n>=20 with both classes, "
               "reported separately on eval and test halves; POOLED_DO_NOT_QUOTE",
    "built_by": "scripts/tools/build_code_v3_llama_bundle.py 2026-09-08",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
h = hashlib.sha256(pd.util.hash_pandas_object(data["row_id"]).values.tobytes()).hexdigest()[:16]
print(f"bundle OK: n={len(data)} pos={pos:.4f} ids_hash={h}")
print("BUILD_CODE_V3_LLAMA_DONE")
