#!/bin/bash
# usage: run_bank_retry.sh <card> <util> <tag> <sources> <task> [task ...]   (sk3)  judge bank only, resumable; up to 6 start attempts per task; a task that already has its bank_scores file is skipped
# (an engine start can fail when a neighbour on the card allocates memory during the load; scored chunks are kept in bank_parts_*)
CARD=$1; UTIL=$2; TAG=$3; SRC=$4; shift 4
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext
for T in "$@"; do
  if [ -f bank_scores_${T}__${TAG}.npz ]; then echo "BANK_OK $T (already scored)"; continue; fi
  ok=0
  for k in 1 2 3 4 5 6; do
    echo "=== $(date) bank $T $TAG attempt $k"
    if /lfs/skampere3/0/alexspan/envs/gemma4/bin/python score_bank_ext.py --task $T --sources $SRC --tag $TAG --util $UTIL; then ok=1; break; fi
    sleep 75
  done
  [ $ok = 1 ] && echo "BANK_OK $T" || echo "FAILED bank $T"
done
echo "BANK_CHAIN_DONE $TAG $(date)"
