#!/bin/bash
# Score a file of new texts with one task's judges: three batch jobs, each exits when done (no model server is started).
# usage: bash run_judge.sh <task> <input.jsonl> <out_dir> [top|full]
#   input.jsonl            one JSON object per line: "id" plus the task's fields (python judge.py describe --task <task>)
#   out_dir/scores.jsonl   per text: v, va, t, fused, fused_rank, percentiles against held-out human rows, the criterion scores
# environment:
#   PY_JUDGE   python with vLLM (requirements-judge.txt), runs the judge of record google/gemma-4-31b-it      default: python
#   PY_DENSE   python with transformers + peft + scikit-learn 1.8.0 (requirements-dense.txt)                 default: python
#   GEMMA4_PATH, LLAMA31_8B_PATH   local copies of the two base models (optional; otherwise they come from the Hugging Face hub)
#   CUDA_VISIBLE_DEVICES           the card to use;  UTIL  share of its memory for the judge (default .45)
TASK=$1; IN=$(readlink -f "$2"); OUT=$3; MODE=${4:-top}
[ -n "$TASK" ] && [ -f "$IN" ] && [ -n "$OUT" ] || { echo "usage: run_judge.sh <task> <input.jsonl> <out_dir> [top|full]"; exit 2; }
PYG=${PY_JUDGE:-python}; PYD=${PY_DENSE:-python}
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT"); cd "$(dirname "$(readlink -f "$0")")" || exit 1
[ -f "$OUT/a.npz" ] || $PYG judge.py a --task $TASK --in "$IN" --out "$OUT/a.npz" --mode $MODE --util ${UTIL:-.45} > "$OUT/a.log" 2>&1 || { echo "judge step failed, see $OUT/a.log"; exit 1; }
[ -f "$OUT/dense.json" ] || $PYD judge.py dense --task $TASK --in "$IN" --out "$OUT/dense.json" > "$OUT/dense.log" 2>&1 || { echo "dense step failed, see $OUT/dense.log"; exit 1; }
$PYD judge.py combine --task $TASK --in "$IN" --a "$OUT/a.npz" --dense "$OUT/dense.json" --out "$OUT/scores.jsonl" 2>&1 | tail -1
