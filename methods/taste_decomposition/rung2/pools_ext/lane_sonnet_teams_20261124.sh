#!/bin/bash
# sk3, ONE card: judge and dense-score the texts of the Sonnet agent teams (sonnet_teams_20261124.py) under tag ag3.
# usage: lane_sonnet_teams_20261124.sh <card>      (never card 1 or 2)
#  1. lane_sizes_closed_20261118.sh for the eight tasks of the first team run (Stack Overflow base block first), as on 2026-11-24 for tag ag1
#  2. peer_curation (same prompt set as peer_bestpaper): run_bank_retry.sh, then dense_score_ext.py, as in lane_scaling_all_20261124.sh
# One judge engine at 0.45 of the card. Markers: SONNET_TEAMS_LANE_DONE | SONNET_TEAMS_LANE_FAILED: <tasks>
C=$1
case "$C" in ""|1|2) echo "usage: lane_sonnet_teams_20261124.sh <card>   (cards 1 and 2 are kept free)"; exit 2;; esac
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
M=sonnet55agent; TAG=ag3
SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
FIRST8="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes hashtagwars_verdict so_accepted mathse_bounty peer_bestpaper"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_sonnet_teams $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
echo "=== $(date) lane_sonnet_teams card $C tag $TAG sources $SRC"
bash lane_sizes_closed_20261118.sh $C $TAG $SRC $FIRST8 > lane_sonnet_teams_first8.log 2>&1; tail -1 lane_sonnet_teams_first8.log
led "peer_curation $TAG" CLAIM
bash run_bank_retry.sh $C .45 $TAG $SRC peer_curation > score_${TAG}_peer_curation.log 2>&1
if [ ! -f dense_scores_peer_curation__$TAG.csv ]; then
  HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task peer_curation --sources $SRC --tag $TAG >> score_${TAG}_peer_curation.log 2>&1
fi
led "peer_curation $TAG" RELEASE
BAD=""; for T in $FIRST8 peer_curation; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
[ -z "$BAD" ] && echo "SONNET_TEAMS_LANE_DONE $(date)" || echo "SONNET_TEAMS_LANE_FAILED:$BAD $(date)"
