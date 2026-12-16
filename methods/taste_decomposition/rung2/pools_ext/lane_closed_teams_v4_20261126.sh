#!/bin/bash
# sk3, ONE card, queued behind lane_closed_teams_v2_20261125.sh: judge and dense-score the agent-team texts of the closed-weight writers on the
# prompt sets v2 does not cover, so every writer except Opus reaches all 28 prompt sets / 35 tasks (2026-11-26: all tasks; no more
# launches for Opus, more for every other writer). Replaces lane_closed_teams_v3_20261126.sh (stopped while still waiting), adding the
# parts first5 and hashtag.
# A queue entry is writer:tag:part; parts: six | new16 | new18 | first5 | hashtag
#   six     the ten first-run tasks (FIRST7 via lane_sizes_closed_20261118.sh, EXT3 via run_bank_retry + dense_score_ext)
#   new16   the 19 tasks of the 16 newer prompt sets (NEW18 without chandra_humor_v2 and cw_wigleaf_curation)
#   new18   new16 plus chandra_humor_v2 and cw_wigleaf_curation
#   first5  the five first-wave tasks of lane_first5_20261125.sh (prompt sets mathse, jokes, wp_stories), as that lane scores them
#   hashtag hashtagwars_verdict, via lane_sizes_closed_20261118.sh as for Sonnet's first run (lane_sonnet_teams_20261124.sh)
# The laptop copies a writer's candidates_*__<writer>.csv here (ship_team_texts_20261126.sh) and then touches teams_ready_<writer>__<part>.flag.
# usage: lane_closed_teams_v4_20261126.sh <card> [writer:tag:part ...]      (never card 1 or 2)
#  0. wait for CLOSED_TEAMS_LANE_DONE in lane_closed_teams_v2.log (the card's current lane), at most 10 hours
#  1. entries in the order their flags appear, at most 24 hours after step 0
# Markers: QUEUE_START | ENTRY_OK <writer> <tag> <part> | ENTRY_FAILED <writer> <tag> <part>: <tasks> | ENTRY_NOT_READY <entry> | CLOSED_TEAMS_V4_LANE_DONE
C=$1; shift
case "$C" in ""|1|2) echo "usage: lane_closed_teams_v4_20261126.sh <card> [writer:tag:part ...]   (cards 1 and 2 are kept free)"; exit 2;; esac
DEF=""
for w in opus55agent:ag4o:new16 haiku55agent:ag4h:new16 haiku55agent:ag4h:first5 haiku55agent:ag4h:hashtag sonnet55agent:ag4s:first5 \
         gpt6lunaagent:ag4l:new16 gpt6lunaagent:ag4l:first5 gpt6lunaagent:ag4l:hashtag gpt61terraagent:ag4t:new16 gpt61terraagent:ag4t:first5 gpt61terraagent:ag4t:hashtag \
         gpt62solagent:ag4p:six gpt62solagent:ag4p:new16 gpt62solagent:ag4p:first5 gpt62solagent:ag4p:hashtag \
         gpt62astraagent:ag4a:six gpt62astraagent:ag4a:new16 gpt62astraagent:ag4a:first5 gpt62astraagent:ag4a:hashtag; do DEF="$DEF $w"; done
WRITERS=${*:-$DEF}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
FIRST7="patent_outcome homepage_curation_storygrouped bbc_mostread so_votes so_accepted mathse_bounty peer_bestpaper"
EXT3="peer_curation chandra_humor_v2 cw_wigleaf_curation"
NEW16=("journalism_tweets" "si_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "kindle_scout" "reedsy_contest")
FIRST5="cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=lane_closed_teams_v4 $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
ext_unit() {   # judge bank + dense model on one unit (one or more tasks of one prompt set), as lane_scaling_all_20261124.sh / lane_first5_20261125.sh
  local TAG=$1 SRC=$2 U=$3 T
  bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}.log 2>&1
  for T in $U; do
    case $T in *_baseonly) continue;; esac
    [ -f dense_scores_${T}__$TAG.csv ] || HF_HUB_CACHE=/lfs/skampere3/0/shared_hf_cache AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
  done
}
check_unit() { local TAG=$1 U=$2 T; for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"; case $T in *_baseonly) ;; *) [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)";; esac; done; }
closed_unit() {   # the first-run path (lane_sizes_closed_20261118.sh) for tasks of the nine first tasks
  local TAG=$1 SRC=$2 U=$3 NAME=$4 T
  bash lane_sizes_closed_20261118.sh $C $TAG $SRC $U > lane_closed_teams_${TAG}_$NAME.log 2>&1; tail -1 lane_closed_teams_${TAG}_$NAME.log
  for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] && [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T"; done
}
echo "QUEUE_START $(date) card $C entries: $WRITERS"
for i in $(seq 1 120); do grep -q CLOSED_TEAMS_LANE_DONE lane_closed_teams_v2.log && break; sleep 300; done
grep -q CLOSED_TEAMS_LANE_DONE lane_closed_teams_v2.log || { echo "CLOSED_TEAMS_LANE_DONE never appeared: stopping $(date)"; exit 1; }
echo "=== $(date) v2 lane done; card $C"
T0=$(date +%s); LEFT="$WRITERS"
while [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -lt 86400 ]; do
  NEXT=""; for wt in $LEFT; do M=${wt%%:*}; S=${wt##*:}; [ -f teams_ready_${M}__$S.flag ] && { NEXT=$wt; break; }; done
  [ -z "$NEXT" ] && { sleep 600; continue; }
  LEFT=$(echo " $LEFT " | sed "s| $NEXT | |; s|^ *||; s| *$||")
  M=${NEXT%%:*}; R=${NEXT#*:}; TAG=${R%%:*}; PART=${R##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
  echo "=== $(date) $M tag $TAG part $PART"
  led "$M $TAG $PART" CLAIM
  BAD=""
  case $PART in
    six)     closed_unit $TAG $SRC "$FIRST7" first7; for T in $EXT3; do ext_unit $TAG $SRC $T; check_unit $TAG $T; done;;
    new16|new18)
             [ "$PART" = new18 ] && for T in chandra_humor_v2 cw_wigleaf_curation; do ext_unit $TAG $SRC $T; check_unit $TAG $T; done
             for U in "${NEW16[@]}"; do ext_unit $TAG $SRC "$U"; check_unit $TAG "$U"; echo "unit done [$U] $(date)"; done;;
    first5)  for T in $FIRST5; do ext_unit $TAG $SRC $T; check_unit $TAG $T; echo "unit done [$T] $(date)"; done;;
    hashtag) closed_unit $TAG $SRC hashtagwars_verdict hashtag;;
    *)       BAD=" unknown part $PART";;
  esac
  led "$M $TAG $PART" RELEASE
  [ -z "$BAD" ] && echo "ENTRY_OK $M $TAG $PART $(date)" || echo "ENTRY_FAILED $M $TAG $PART:$BAD $(date)"
done
for wt in $LEFT; do echo "ENTRY_NOT_READY $wt $(date)"; done
echo "CLOSED_TEAMS_V4_LANE_DONE $(date)"
