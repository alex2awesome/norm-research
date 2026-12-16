#!/bin/bash
# sk3: hold the first-wave rescore queue (rescore_units_20261126.sh) over the day, so my cards stay at three from 09:00 (rule of 2026-11-26:
# any number of cards at night, at most 3 cards from 9am onwards).
# Its wrapper was paused (SIGSTOP) at about 07:15 while its judge run for rb5 cw_community (632,100 prompts, ends about 08:00) kept going.
# This script waits until that run has ended; if it is still before 09:00 it runs the unit's dense model itself on the same card (the call
# of rescore_units_20261126.sh line 37), so the wrapper finds both files when it resumes; then it resumes the wrapper (SIGCONT) at 22:00.
# usage: rescore_daypause_20261126.sh <wrapper pid> <card> <tag> <task>      Markers: DAYPAUSE_DENSE_OK | DAYPAUSE_DENSE_LEFT | DAYPAUSE_RESUMED
W=$1; C=$2; TAG=$3; T=$4
case "$C" in 1|2) echo "cards 1 and 2 are kept free"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
BUD="128 512 2048 8192"; SRC=""; for m in qwen3_14b qwen3_8b qwen3_4b; do SRC="$SRC,$m"; for b in $BUD; do SRC="$SRC,${m}__rb$b"; done; done; SRC=${SRC#,}
[ "$TAG" = rb5 ] || { echo "only the rb5 source list is defined here"; exit 2; }
trap 'kill -CONT $W 2>/dev/null' EXIT
echo "=== $(date) daypause: wrapper $W, unit $TAG $T on card $C"
while [ "$(ps -o stat= --ppid $W 2>/dev/null | grep -vc Z)" -gt 0 ]; do sleep 60; done
echo "$(date) judge run ended; bank file: $(ls bank_scores_${T}__$TAG.npz 2>/dev/null || echo missing)"
h=$((10#$(date +%H)))
if [ -f bank_scores_${T}__$TAG.npz ] && [ ! -f dense_scores_${T}__$TAG.csv ] && [ $h -lt 9 ]; then
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=rescore_daypause dense $TAG $T | CLAIM" >> $NR_REPO/gpu_ledger.txt
  CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_first5_${TAG}_rescore.log 2>&1
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=rescore_daypause dense $TAG $T | RELEASE" >> $NR_REPO/gpu_ledger.txt
fi
[ -f dense_scores_${T}__$TAG.csv ] && echo "DAYPAUSE_DENSE_OK $TAG $T $(date)" || echo "DAYPAUSE_DENSE_LEFT $TAG $T (the wrapper runs it when it resumes) $(date)"
while :; do h=$((10#$(date +%H))); [ $h -ge 22 ] || [ $h -lt 9 -a "$(date +%d)" != "26" ] && break; sleep 300; done
kill -CONT $W && echo "DAYPAUSE_RESUMED wrapper $W $(date)"
