#!/usr/bin/env python3
"""Build a declaration-name index from a local mathlib4 checkout (check B2).

The index is POST-HOC (the checkout's HEAD, not the mathlib commit each PR
targeted); see the note for why that makes a raw collision column
label-contaminated for merged PRs, and how the feature builder handles it.

Usage: python3 mathlib_name_index.py --clone <path-to-mathlib4> --out outputs/vexec/math_deep/mathlib/name_index_posthoc.json.gz
Output: {"head": sha, "head_date": iso, "n_files": int, "n_names": int,
         "names": {fq_name: [file, kind]}, "by_file": {file: [fq_name, ...]}}
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from methods.vexec.math_deep.lean_checks import qualified_names_in_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--out", default=str(REPO / "outputs/vexec/math_deep/mathlib/name_index_posthoc.json.gz"))
    args = ap.parse_args()
    clone = Path(args.clone)
    head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    head_date = subprocess.run(["git", "-C", str(clone), "log", "-1", "--format=%cI"], capture_output=True, text=True).stdout.strip()
    names, by_file = {}, {}
    files = sorted((clone / "Mathlib").rglob("*.lean")) + ([clone / "Mathlib.lean"] if (clone / "Mathlib.lean").exists() else [])
    n_dup = 0
    for f in files:
        rel = str(f.relative_to(clone))
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").split("\n")
        except Exception:
            continue
        decls = qualified_names_in_file(lines)
        by_file[rel] = [fq for _, fq in decls]
        for kind, fq in decls:
            if fq in names:
                n_dup += 1
                continue
            names[fq] = [rel, kind]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as fh:
        json.dump({"head": head, "head_date": head_date, "clone": str(clone), "n_files": len(files),
                   "n_names": len(names), "n_dup_fq_names_in_checkout": n_dup, "names": names, "by_file": by_file}, fh)
    print(f"head={head} date={head_date} files={len(files)} names={len(names)} dup_fq_in_checkout={n_dup} -> {out}")


if __name__ == "__main__":
    main()
