#!/bin/bash
# sk3, ONE card, queued behind the all-tasks scaling lane: judge and dense-score the agent-team texts of the closed-weight writers
# (Opus 5.5, Haiku 5.5, Sonnet 5.5's second run, GPT-6 Luna, GPT-6.1 Terra; sonnet_teams_20261124.py / codex_teams_driver_20261125.py),
# one tag per writer, so panel f of the consequences figure can be split into open-weight (Qwen 2.5 14B, tag ag2) and closed-weight teams
# (2026-11-25: to see whether the spread looks better across another split, e.g. open vs. closed models).
# The texts are written on the laptop; the laptop copies a writer's candidates_*__<writer>.csv here and then touches teams_ready_<writer>.flag.
# v2 (2026-11-25 19:05): per-writer task sets (Sonnet's second run wrote the 18 newer prompt sets; the others the first six groups) and writers
# taken in the order their flags appear, so a late writer never blocks a ready one.
# usage: lane_closed_teams_v2_20261125.sh <card> [writer:tag:set ...]   set = six | new18      (never card 1 or 2)
#  0. wait for SCALING_ALL_LANE_DONE in lane_scaling_all.log (the card's current lane), at most 10 hours
#  1. per writer, in order, once its flag exists (at most 12 hours after step 0):
#     lane_sizes_closed_20261118.sh on the seven first-wave team tasks (Stack Overflow base block first), as lane_sonnet_teams_20261124.sh;
#     then peer_curation, chandra_humor_v2 and cw_wigleaf_curation with run_bank_retry.sh + dense_score_ext.py, as lane_scaling_all_20261124.sh
# Markers: QUEUE_START | WRITER_OK <writer> <tag> | WRITER_FAILED <writer> <tag>: <tasks> | WRITER_NOT_READY <writer> | CLOSED_TEAMS_LANE_DONE
C=$1; shift
case "$C" in ""|1|2) echo "usage: lane_closed_teams_v2_20261125.sh <card> [writer:tag:set ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
WRITERS=${*:-opus55agent:ag4o:six haiku55agent:ag4h:six sonnet55agent:ag4s:new18 gpt6lunaagent:ag4l:six gpt61terraagent:ag4t:six}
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
# the units of lane_scaling_all_20261124.sh (UNITS_A) for the 18 newer prompt sets; peer_curation is in Sonnet's first run (tag ag3)
NEW18=("journalism_tweets" "si_v2" "chandra_humor_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "cw_wigleaf_curation" "kindle_scout" "reedsy_contest")
ext_unit() {   # judge bank + dense model on one unit (one or more tasks of one prompt set), as lane_scaling_all_20261124.sh
  local TAG=$1 SRC=$2 U=$3 T
  bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}.log 2>&1
  for T in $U; do
    case $T in *_baseonly) continue;; esac
    [ -f dense_scores_${T}__$TAG.csv ] || HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
  done
}
T0=$(date +%s); LEFT="$WRITERS"
while [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -lt 43200 ]; do
  NEXT=""; for wt in $LEFT; do M=${wt%%:*}; [ -f teams_ready_$M.flag ] && { NEXT=$wt; break; }; done
  [ -z "$NEXT" ] && { sleep 600; continue; }
  LEFT=$(echo " $LEFT " | sed "s| $NEXT | |; s|^ *||; s| *$||")
  M=${NEXT%%:*}; R=${NEXT#*:}; TAG=${R%%:*}; SET=${R##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
  echo "=== $(date) $M tag $TAG set $SET"
  led "$M $TAG $SET" CLAIM
  BAD=""
  if [ "$SET" = six ]; then
    bash lane_sizes_closed_20261118.sh $C $TAG $SRC $FIRST7 > lane_closed_teams_${TAG}_first7.log 2>&1; tail -1 lane_closed_teams_${TAG}_first7.log
    for T in $EXT3; do ext_unit $TAG $SRC $T; done
    for T in $FIRST7 $EXT3; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
  else
    for U in "${NEW18[@]}"; do
      ext_unit $TAG $SRC "$U"
      for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"; case $T in *_baseonly) ;; *) [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)";; esac; done
      echo "unit done [$U] $(date)"
    done
  fi
  led "$M $TAG $SET" RELEASE
  [ -z "$BAD" ] && echo "WRITER_OK $M $TAG $(date)" || echo "WRITER_FAILED $M $TAG:$BAD $(date)"
done
for wt in $LEFT; do echo "WRITER_NOT_READY ${wt%%:*} $(date)"; done
echo "CLOSED_TEAMS_LANE_DONE $(date)"
