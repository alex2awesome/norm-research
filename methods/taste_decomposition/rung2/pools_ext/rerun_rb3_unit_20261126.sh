#!/bin/bash
# sk3, ONE card: re-score one unit of the all-tasks lane under tag rb3 (Qwen 3 reasoning budgets), the calls of lane_scaling_all_20261124.sh.
# 2026-11-26: mathse_accepted_verdict failed there at judge-engine start-up (card 7 shared by three of our lanes).
# usage: rerun_rb3_unit_20261126.sh <card> <unit tasks...>       (never card 1 or 2; stacked beside a co-tenant: judge at .45 of the card)
# Markers: UNIT_OK rb3 [tasks] | UNIT_FAILED rb3 [tasks]: ...
C=$1; shift; U="$*"
case "$C" in ""|1|2) echo "usage: rerun_rb3_unit_20261126.sh <card> <tasks>   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
TAG=rb3; BUD="128 512 2048 8192"
SRC=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC="$SRC,$m"; for b in $BUD; do SRC="$SRC,${m}__rb$b"; done; done; SRC=${SRC#,}
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=rerun_rb3 [$U] | $1" >> $NR_REPO/gpu_ledger.txt; }
led "CLAIM (STACKED-ok beside co-tenant)"
echo "=== $(date) rerun $TAG [$U] card $C"
bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}_rerun_20261126.log 2>&1
BAD=""
for T in $U; do
  [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"
  case $T in *_baseonly) continue;; esac
  [ -f dense_scores_${T}__$TAG.csv ] || HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}_rerun_20261126.log 2>&1
  [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)"
done
led "RELEASE"
[ -z "$BAD" ] && echo "UNIT_OK $TAG [$U] $(date)" || echo "UNIT_FAILED $TAG [$U]:$BAD $(date)"
