#!/bin/bash
# sk3, 2026-11-28: the 900 Qwen 2.5 14B candidates of mathse_vote_score that lane_first5_20261125.sh left out of tag osf5 (the candidate file
# rung2/rung2_e1_candidates_mathse_qwen14b.csv was missing on sk3 until 2026-11-28, so the loader returned no rows). Scored under a NEW tag, osf5q14
# (osf5 is not rescored in place): judge bank (run_bank_retry.sh), then the dense model (dense_score_ext.py), as lane_first5_20261125.sh does.
# Starts at 22:00 (night allowance; by day my three cards are taken) on the first of cards 6, 7 with 45% of the card + 10 GB free. Never cards 1 or 2.
# usage: setsid nohup bash score_mathse_qwen14b_night_20261128.sh >> score_mathse_qwen14b_night.log 2>&1 &
# Markers: MATHSE_Q14_START | MATHSE_Q14_DONE | MATHSE_Q14_FAILED <what>
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; cd $NR_REPO/methods/taste_decomposition/rung2/pools_ext || exit 1
TAG=osf5q14; T=mathse_vote_score; SRC=qwen14b
night() { local h; h=$((10#$(date +%H))); [ $h -ge 22 ] || [ $h -lt 7 ]; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
tot_gb() { timeout 25 nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $1 2>/dev/null | awk '{print int($1/1024)}'; }
pick() { local c f t; for c in 6 7; do f=$(free_gb $c); t=$(tot_gb $c); [ -n "$f" ] && [ -n "$t" ] && [ "$f" -ge $(( t * 45 / 100 + 10 )) ] && { echo $c; return 0; }; done; return 1; }
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=score_mathse_qwen14b $TAG | $2" >> $NR_REPO/gpu_ledger.txt; }
[ -f dense_scores_${T}__$TAG.csv ] && [ -f bank_scores_${T}__$TAG.npz ] && { echo "MATHSE_Q14_DONE (already scored) $(date)"; exit 0; }
while true; do
  if night && C=$(pick); then break; fi
  sleep 300
done
echo "MATHSE_Q14_START $(date) card $C"; led $C CLAIM
bash run_bank_retry.sh $C .45 $TAG $SRC $T >> score_${TAG}.log 2>&1
if [ -f bank_scores_${T}__$TAG.npz ]; then
  echo "=== $(date) dense $T $TAG (card $C)" >> score_${TAG}.log
  CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
fi
led $C RELEASE
[ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] && echo "MATHSE_Q14_DONE $(date)" || echo "MATHSE_Q14_FAILED bank=$([ -f bank_scores_${T}__$TAG.npz ] && echo ok || echo missing) dense=$([ -f dense_scores_${T}__$TAG.csv ] && echo ok || echo missing) $(date)"
