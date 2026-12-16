#!/bin/bash
# usage: run_dense_fix.sh <card> <tag> <sources> <task> [task ...]   (sk3)  dense scoring only (reruns after the 2026-11-11 battery / tokenizer fixes)
CARD=$1; TAG=$2; SRC=$3; shift 3
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext
for T in "$@"; do
  echo "=== $(date) dense $T $TAG"
  /lfs/skampere3/0/alexspan/envs/ai_usage/bin/python dense_score_ext.py --task $T --sources $SRC --tag $TAG || echo "FAILED dense $T"
done
echo "DENSE_FIX_DONE $TAG $(date)"
