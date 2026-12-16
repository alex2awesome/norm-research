#!/bin/bash
# usage: run_score_v2.sh <card> <util> <tag> <sources> <task> [task ...]   (sk3)  second wave: judge bank, then dense, per task
# <util> is this engine's OWN share of the card (vLLM needs that much FREE at start-up).
CARD=$1; UTIL=$2; TAG=$3; SRC=$4; shift 4
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext
for T in "$@"; do
  echo "=== $(date) bank $T $TAG"
  /lfs/skampere3/0/alexspan/envs/gemma4/bin/python score_bank_ext.py --task $T --sources $SRC --tag $TAG --util $UTIL && echo "BANK_OK $T" || echo "FAILED bank $T"
  echo "=== $(date) dense $T $TAG"
  /lfs/skampere3/0/alexspan/envs/ai_usage/bin/python dense_score_ext.py --task $T --sources $SRC --tag $TAG && echo "DENSE_OK $T" || echo "FAILED dense $T"
done
echo "SCORE_CHAIN_DONE $TAG $(date)"
