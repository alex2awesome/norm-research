#!/usr/bin/env python3
"""Stage the data-scaling and model-size sweeps of the full text model for every task (2026-12-15; extends
Extended Data Fig. 5, "Residual scaling", which covers two tasks).

Runs on the GPU box (CPU only). For each task in the registry file (task, directory holding data.csv and split/, token
budget) it writes, next to the record's own files and never over an existing directory:

  <dir>/scaling_f125, scaling_f25, scaling_f50   data scaling: the training split cut to 12.5%, 25%, 50% (100% is the model
        of record), eval and test rows unchanged. EXACTLY the recipe of scripts/tools/residual_scaling_chain.sh: fractions
        nested by sha256("scaling|<task>|<group id>"), whole groups kept together (rows are hashed by their own id when a
        split has no group column), data.csv = kept training rows + eval + test.
  <dir>/capacity_<tag>                           model size: the full split (links to the record's data.csv and split/), to be
        trained on another base model with the record's recipe.

and prints the queue lines "task|unit|directory relative to the repo|base model|max_length" for
dense_scaling_worker_20261215.sh. Nothing is trained here.

Usage: stage_dense_scaling_20261215.py --repo <NR> --registry reg.tsv [--models llama1b=meta-llama/Llama-3.2-1B,...]
                                       [--fractions 0.125,0.25,0.5] [--queue out.txt] [--dry]
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
import pandas as pd

FNAME = {0.125: "f125", 0.25: "f25", 0.5: "f50", 0.0625: "f0625", 0.75: "f75"}
RECORD_MODEL = "meta-llama/Llama-3.1-8B"


def bucket(cell, g):
    return int(hashlib.sha256(f"scaling|{cell}|{g}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--registry", required=True)
    ap.add_argument("--fractions", default="0.125,0.25,0.5"); ap.add_argument("--models", default="")
    ap.add_argument("--queue", default=None); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    NR = Path(a.repo); fr = [float(x) for x in a.fractions.split(",") if x]
    models = [m.split("=", 1) for m in a.models.split(",") if m]
    lines, report, seen = [], [], set()
    for row in open(a.registry):
        p = row.rstrip("\n").split("\t")
        if len(p) < 3 or p[1] in ("", "NONE"): continue
        task, rel, ml = p[0], p[1].rstrip("/"), p[2]
        # optional 5th column: the name used in the hash, so that a fused-LoRA copy of a task keeps the same training
        # items as the task's text model
        cell = p[4] if len(p) > 4 and p[4] else task
        if rel in seen: continue          # two registry names, one model (base-only variants)
        seen.add(rel); D = NR / rel
        miss = [f for f in ("data.csv", "split/train.csv", "split/eval.csv", "split/test.csv") if not (D / f).exists()]
        if miss:
            report.append(dict(task=task, dir=rel, skipped=f"missing {miss}")); continue
        tr = pd.read_csv(D / "split/train.csv")
        gcol = "group" if "group" in tr.columns else next((c for c in ("row_id", "id", "did", "uid") if c in tr.columns), None)
        key = tr[gcol].astype(str) if gcol else pd.Series([str(i) for i in range(len(tr))], index=tr.index)
        gb = {g: bucket(cell, g) for g in key.unique()}
        if gcol == "group" and len(gb) < 100:
            # a handful of large groups (subreddits, sites): whole-group hashing gives fractions of 0%, 59% or 100%, so
            # these tasks are cut by row instead (deviation from the chain's recipe, which had question-level groups)
            gcol = next((c for c in ("row_id", "id", "did", "uid") if c in tr.columns), None)
            key = tr[gcol].astype(str) if gcol else pd.Series([str(i) for i in range(len(tr))], index=tr.index)
            gb = {g: bucket(cell, g) for g in key.unique()}
            gcol = f"{gcol or 'row index'} (fewer than 100 groups)"
        ycol = "judgement" if "judgement" in tr.columns else None
        info = dict(task=task, hash_name=cell, dir=rel, max_length=ml, n_train=len(tr), n_groups=len(gb), hashed_by=gcol or "row index", fractions={}, capacity=[])
        for f in fr:
            name = FNAME[f]; out = D / f"scaling_{name}"
            keep = tr[key.map(gb) < f]
            ok = len(keep) >= 64 and (ycol is None or keep[ycol].nunique() == 2)
            exists = (out / "split/train.csv").exists()
            if exists:
                n_old = len(pd.read_csv(out / "split/train.csv", usecols=[0]))
                info["fractions"][name] = dict(rows=n_old, existing=True, same_rows_as_recipe=(n_old == len(keep)))
            elif not ok:
                info["fractions"][name] = dict(rows=len(keep), skipped="fewer than 64 rows or one class"); continue
            else:
                info["fractions"][name] = dict(rows=len(keep), groups=int(key[keep.index].nunique()), share=round(len(keep) / len(tr), 4))
                if not a.dry:
                    (out / "split").mkdir(parents=True, exist_ok=False)
                    keep.to_csv(out / "split/train.csv", index=False)
                    ev, te = pd.read_csv(D / "split/eval.csv"), pd.read_csv(D / "split/test.csv")
                    ev.to_csv(out / "split/eval.csv", index=False); te.to_csv(out / "split/test.csv", index=False)
                    pd.concat([keep, ev, te]).to_csv(out / "data.csv", index=False)
            lines.append((f, f"{task}|{name}|{rel}/scaling_{name}|{RECORD_MODEL}|{ml}", len(keep)))
        for tag, mname in models:
            out = D / f"capacity_{tag}"
            if not a.dry and not out.exists():
                out.mkdir(); os.symlink("../data.csv", out / "data.csv"); os.symlink("../split", out / "split")
            info["capacity"].append(tag)
            lines.append((10 + models.index([tag, mname]), f"{task}|{tag}|{rel}/capacity_{tag}|{mname}|{ml}", len(tr)))
        report.append(info)
    # queue order: stage (smallest fraction first, then each model), and within a stage the smallest training sets first
    lines.sort(key=lambda x: (x[0], x[2]))
    if a.queue and not a.dry:
        with open(a.queue, "w") as f:
            for _, l, _ in lines: f.write(l + "\n")
    for r in report: print(json.dumps(r))
    print(f"STAGED tasks {len(report)} (skipped {sum('skipped' in r for r in report)}), queue lines {len(lines)}{' (dry run)' if a.dry else ''}", file=sys.stderr)


if __name__ == "__main__":
    main()
