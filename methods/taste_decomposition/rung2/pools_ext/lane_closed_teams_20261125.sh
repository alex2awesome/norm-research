#!/bin/bash
# sk3, ONE card, queued behind the all-tasks scaling lane: judge and dense-score the agent-team texts of the closed-weight writers
# (Opus 5.5, Haiku 5.5, Sonnet 5.5's second run, GPT-6 Luna, GPT-6.1 Terra; sonnet_teams_20261124.py / codex_teams_driver_20261125.py),
# one tag per writer, so panel f of the consequences figure can be split into open-weight (Qwen 2.5 14B, tag ag2) and closed-weight teams
# (2026-11-25: to see whether the spread looks better across another split, e.g. open vs. closed models).
# The texts are written on the laptop; the laptop copies a writer's candidates_*__<writer>.csv here and then touches teams_ready_<writer>.flag.
# usage: lane_closed_teams_20261125.sh <card> [writer:tag ...]        (never card 1 or 2)
#  0. wait for SCALING_ALL_LANE_DONE in lane_scaling_all.log (the card's current lane), at most 10 hours
#  1. per writer, in order, once its flag exists (at most 12 hours after step 0):
#     lane_sizes_closed_20261118.sh on the seven first-wave team tasks (Stack Overflow base block first), as lane_sonnet_teams_20261124.sh;
#     then peer_curation, chandra_humor_v2 and cw_wigleaf_curation with run_bank_retry.sh + dense_score_ext.py, as lane_scaling_all_20261124.sh
# Markers: QUEUE_START | WRITER_OK <writer> <tag> | WRITER_FAILED <writer> <tag>: <tasks> | WRITER_NOT_READY <writer> | CLOSED_TEAMS_LANE_DONE
C=$1; shift
case "$C" in ""|1|2) echo "usage: lane_closed_teams_20261125.sh <card> [writer:tag ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
WRITERS=${*:-opus55agent:ag4o haiku55agent:ag4h sonnet55agent:ag4s gpt6lunaagent:ag4l gpt61terraagent:ag4t}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
FIRST7="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes so_accepted mathse_bounty peer_bestpaper"
EXT3="peer_curation chandra_humor_v2 cw_wigleaf_curation"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_closed_teams $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
echo "QUEUE_START $(date) card $C writers: $WRITERS"
for i in $(seq 1 120); do grep -q SCALING_ALL_LANE_DONE lane_scaling_all.log && break; sleep 300; done
grep -q SCALING_ALL_LANE_DONE lane_scaling_all.log || { echo "SCALING_ALL_LANE_DONE never appeared: stopping $(date)"; exit 1; }
echo "=== $(date) scaling lane done; card $C"
T0=$(date +%s)
for wt in $WRITERS; do
  M=${wt%%:*}; TAG=${wt##*:}
  while [ ! -f teams_ready_$M.flag ] && [ $(( $(date +%s) - T0 )) -lt 43200 ]; do sleep 600; done
  [ -f teams_ready_$M.flag ] || { echo "WRITER_NOT_READY $M $(date)"; continue; }
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
  echo "=== $(date) $M tag $TAG"
  led "$M $TAG" CLAIM
  bash lane_sizes_closed_20261118.sh $C $TAG $SRC $FIRST7 > lane_closed_teams_${TAG}_first7.log 2>&1; tail -1 lane_closed_teams_${TAG}_first7.log
  for T in $EXT3; do
    bash run_bank_retry.sh $C .45 $TAG $SRC $T > score_${TAG}_$T.log 2>&1
    if [ ! -f dense_scores_${T}__$TAG.csv ]; then
      HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}_$T.log 2>&1
    fi
  done
  led "$M $TAG" RELEASE
  BAD=""; for T in $FIRST7 $EXT3; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
  [ -z "$BAD" ] && echo "WRITER_OK $M $TAG $(date)" || echo "WRITER_FAILED $M $TAG:$BAD $(date)"
done
echo "CLOSED_TEAMS_LANE_DONE $(date)"
