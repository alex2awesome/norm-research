#!/bin/bash
# sk3, one card: (1) dense model on every task's reference rows -> refs_dense/<task>.json (skipped where present);
# (2) with CHECK_A=1, the judge of record on the first N_A reference rows of every fitted task, top-k criteria -> a_check/<task>.npz, then `check`.
# usage: setsid nohup bash run_refs_gpu.sh <card> >> logs/refs_gpu_c<card>.log 2>&1 &      (never cards 1 or 2)
C=$1; case "$C" in ""|1|2|*[!0-9]*) echo "usage: run_refs_gpu.sh <card>   (never cards 1 or 2)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache HF_HUB_OFFLINE=1
export HF_MODULES_CACHE=$HOME/.hf_modules XDG_CACHE_HOME=$HOME/.cache VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; PYG=/lfs/skampere3/0/alexspan/envs/gemma4/bin/python
cd $NR_REPO/methods/taste_decomposition/judges || exit 1; mkdir -p logs refs_dense a_check
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judges run_refs_gpu $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
led "dense on reference rows${CHECK_A:+ + judge check}" CLAIM
for f in refs/*.jsonl; do t=$(basename $f .jsonl)
  [ -f refs_dense/$t.json ] && continue
  $PYD judge.py dense --task $t --refs >> logs/dense_refs_$t.log 2>&1; tail -1 logs/dense_refs_$t.log | cut -c1-200
done
if [ -n "$CHECK_A" ]; then
  TASKS=$(for f in heads/*.metrics.json; do t=$(basename $f .metrics.json); [ -f a_check/$t.npz ] || echo $t; done | paste -sd, -)
  if [ -n "$TASKS" ]; then
    $PYG judge.py a --task $TASKS --refs ${N_A:-40} --mode top --out a_check --util ${UTIL:-.45} >> logs/a_check.log 2>&1; tail -1 logs/a_check.log | cut -c1-300
  fi
  for f in a_check/*.npz; do t=$(basename $f .npz); $PYD judge.py check --task $t --a $f --dense refs_dense/$t.json 2>&1 | grep '^CHECK' | cut -c1-600; done
fi
led "dense on reference rows${CHECK_A:+ + judge check}" RELEASE
echo REFS_GPU_DONE
