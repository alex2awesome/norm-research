#!/bin/bash
# sk3: score a file of new texts with one task's judges. Three batch jobs on one card, each exits when done.
# usage: bash run_judge.sh <card> <task> <input.jsonl> <out_dir> [top|full]        (never cards 1 or 2)
#   input.jsonl  one JSON object per line: "id" plus the task's fields (python judge.py describe --task <task>)
#   out_dir/scores.jsonl  per text: v, va, t, fused, fused_rank, percentiles against held-out human rows, the criterion scores
C=$1; TASK=$2; IN=$(readlink -f "$3"); OUT=$4; MODE=${5:-top}
case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_judge.sh <card> <task> <input.jsonl> <out_dir> [top|full]   (never cards 1 or 2)"; exit 2;; esac
[ -f "$IN" ] && [ -n "$OUT" ] || { echo "no input file or no output directory"; exit 2; }
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT"); cd $NR_REPO/methods/taste_decomposition/judges || exit 1
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges run_judge $TASK $MODE | $1" >> $NR_REPO/gpu_ledger.txt; }
led CLAIM
[ -f "$OUT/a.npz" ] || $PYG judge.py a --task $TASK --in "$IN" --out "$OUT/a.npz" --mode $MODE --util ${UTIL:-.45} > "$OUT/a.log" 2>&1 || { echo "judge step failed, see $OUT/a.log"; led RELEASE; exit 1; }
[ -f "$OUT/dense.json" ] || $PYD judge.py dense --task $TASK --in "$IN" --out "$OUT/dense.json" > "$OUT/dense.log" 2>&1 || { echo "dense step failed, see $OUT/dense.log"; led RELEASE; exit 1; }
led RELEASE
$PYD judge.py combine --task $TASK --in "$IN" --a "$OUT/a.npz" --dense "$OUT/dense.json" --out "$OUT/scores.jsonl" 2>&1 | tail -1
