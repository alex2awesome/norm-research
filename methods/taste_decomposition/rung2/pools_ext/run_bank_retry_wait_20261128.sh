#!/bin/bash
# usage: run_bank_retry_wait_20261128.sh <card> <util> <tag> <sources> <task> [task ...]   (sk3)
# run_bank_retry.sh with a wait for memory: before every start attempt it waits (up to 4 hours) until the card has util x total + 6 GB free, and it
# tries up to 12 times. Reason (2026-11-28): two workers and a co-tenant on one card; the worker whose engine start came second failed its 6 attempts
# in about 10 minutes while the other engine was still running, and the task was left without a bank file (nc_agree and cw_community, tag rb6olmo).
# A task that already has its bank_scores file is skipped; scored chunks are kept in bank_parts_*.
CARD=$1; UTIL=$2; TAG=$3; SRC=$4; shift 4
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1 HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research GEMMA4_PATH=/lfs/skampere3/0/shared_hf_cache/models--google--gemma-4-31b-it
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARD
cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $CARD 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
need_gb() { timeout 25 nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $CARD 2>/dev/null | awk -v u=$UTIL '{print int($1*u/1024)+6}'; }
wait_room() { local n=0 f need; while true; do f=$(free_gb); need=$(need_gb)
    [ -n "$f" ] && [ -n "$need" ] && [ "$f" -ge "$need" ] && return 0
    n=$((n+1)); [ $n -ge 480 ] && { echo "no room on card $CARD for 4 hours (free ${f:-?} GB, need ${need:-?} GB)"; return 1; }; sleep 30; done; }
for T in "$@"; do
  if [ -f bank_scores_${T}__${TAG}.npz ]; then echo "BANK_OK $T (already scored)"; continue; fi
  ok=0
  for k in 1 2 3 4 5 6 7 8 9 10 11 12; do
    wait_room || break
    echo "=== $(date) bank $T $TAG attempt $k (card $CARD, $(free_gb) GB free)"
    if /lfs/skampere3/0/alexspan/envs/gemma4/bin/python score_bank_ext.py --task $T --sources $SRC --tag $TAG --util $UTIL; then ok=1; break; fi
    sleep $((60 + RANDOM % 60))
  done
  [ $ok = 1 ] && echo "BANK_OK $T" || echo "FAILED bank $T"
done
echo "BANK_CHAIN_DONE $TAG $(date)"
