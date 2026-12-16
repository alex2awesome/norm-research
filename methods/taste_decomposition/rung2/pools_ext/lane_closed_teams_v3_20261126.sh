#!/bin/bash
# sk3, ONE card, queued behind lane_closed_teams_v2_20261125.sh: judge and dense-score the agent-team texts of the closed-weight writers on the
# prompt sets v2 does not cover, so every writer reaches all 26 prompt sets (2026-11-26: expanded to all tasks,
# with smaller samples where needed; the same for Codex).
#   Opus 5.5 (8 prompts per new set), Haiku 5.5, GPT-6 Luna and GPT-6.1 Terra: the 16 newer prompt sets (set new16), same tags as v2;
#   GPT-6.2 Sol (tag ag4p) and GPT-6.2 Astra (tag ag4a): all 26 prompt sets (set all = six + new16).
# The laptop copies a writer's candidates_*__<writer>.csv here and then touches teams_ready_<writer>__<set>.flag (a new flag name, so the v2
# flags of the first runs never start a set before its texts arrive).
# usage: lane_closed_teams_v3_20261126.sh <card> [writer:tag:set ...]   set = six | new16 | new18 | all      (never card 1 or 2)
#  0. wait for CLOSED_TEAMS_LANE_DONE in lane_closed_teams_v2.log (the card's current lane), at most 10 hours
#  1. per writer, in the order its flag appears (at most 16 hours after step 0): the units of the set, as v2
# Markers: QUEUE_START | WRITER_OK <writer> <tag> <set> | WRITER_FAILED <writer> <tag> <set>: <tasks> | WRITER_NOT_READY <writer> | CLOSED_TEAMS_V3_LANE_DONE
C=$1; shift
case "$C" in ""|1|2) echo "usage: lane_closed_teams_v3_20261126.sh <card> [writer:tag:set ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
WRITERS=${*:-opus55agent:ag4o:new16 haiku55agent:ag4h:new16 gpt6lunaagent:ag4l:new16 gpt61terraagent:ag4t:new16 gpt62solagent:ag4p:all gpt62astraagent:ag4a:all}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
FIRST7="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes so_accepted mathse_bounty peer_bestpaper"
EXT3="peer_curation chandra_humor_v2 cw_wigleaf_curation"
# the units of lane_scaling_all_20261124.sh for the newer prompt sets; NEW16 = NEW18 without chandra_humor_v2 and cw_wigleaf_curation (in EXT3)
NEW16=("journalism_tweets" "si_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "kindle_scout" "reedsy_contest")
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_closed_teams_v3 $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
ext_unit() {   # judge bank + dense model on one unit (one or more tasks of one prompt set), as lane_scaling_all_20261124.sh
  local TAG=$1 SRC=$2 U=$3 T
  bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}.log 2>&1
  for T in $U; do
    case $T in *_baseonly) continue;; esac
    [ -f dense_scores_${T}__$TAG.csv ] || HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
  done
}
check_unit() { local TAG=$1 U=$2 T; for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"; case $T in *_baseonly) ;; *) [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)";; esac; done; }
echo "QUEUE_START $(date) card $C writers: $WRITERS"
for i in $(seq 1 120); do grep -q CLOSED_TEAMS_LANE_DONE lane_closed_teams_v2.log && break; sleep 300; done
grep -q CLOSED_TEAMS_LANE_DONE lane_closed_teams_v2.log || { echo "CLOSED_TEAMS_LANE_DONE never appeared: stopping $(date)"; exit 1; }
echo "=== $(date) v2 lane done; card $C"
T0=$(date +%s); LEFT="$WRITERS"
while [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -lt 57600 ]; do
  NEXT=""; for wt in $LEFT; do M=${wt%%:*}; S=${wt##*:}; [ -f teams_ready_${M}__$S.flag ] && { NEXT=$wt; break; }; done
  [ -z "$NEXT" ] && { sleep 600; continue; }
  LEFT=$(echo " $LEFT " | sed "s| $NEXT | |; s|^ *||; s| *$||")
  M=${NEXT%%:*}; R=${NEXT#*:}; TAG=${R%%:*}; SET=${R##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
  echo "=== $(date) $M tag $TAG set $SET"
  led "$M $TAG $SET" CLAIM
  BAD=""
  if [ "$SET" = six ] || [ "$SET" = all ]; then
    bash lane_sizes_closed_20261118.sh $C $TAG $SRC $FIRST7 > lane_closed_teams_${TAG}_first7.log 2>&1; tail -1 lane_closed_teams_${TAG}_first7.log
    for T in $FIRST7; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
    for T in $EXT3; do ext_unit $TAG $SRC $T; check_unit $TAG $T; done
    echo "six done $(date)"
  fi
  if [ "$SET" = new16 ] || [ "$SET" = all ] || [ "$SET" = new18 ]; then
    [ "$SET" = new18 ] && for T in chandra_humor_v2 cw_wigleaf_curation; do ext_unit $TAG $SRC $T; check_unit $TAG $T; done
    for U in "${NEW16[@]}"; do ext_unit $TAG $SRC "$U"; check_unit $TAG "$U"; echo "unit done [$U] $(date)"; done
  fi
  led "$M $TAG $SET" RELEASE
  [ -z "$BAD" ] && echo "WRITER_OK $M $TAG $SET $(date)" || echo "WRITER_FAILED $M $TAG $SET:$BAD $(date)"
done
for wt in $LEFT; do echo "WRITER_NOT_READY ${wt%%:*} $(date)"; done
echo "CLOSED_TEAMS_V3_LANE_DONE $(date)"
