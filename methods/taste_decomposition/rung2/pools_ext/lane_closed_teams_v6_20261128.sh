#!/bin/bash
# sk3: judge and dense-score the agent-team texts of the closed-weight writers, one unit at a time, each unit on whichever allowed card has room.
# v6 (2026-11-28): v5 with one change. Its day gate counted every alexspan-account process, so other jobs on cards 1 and 2 (kept free, reserved;
# recon_train_lora.py since 11:14) blocked it at 11:15 although my use was one card. v6 leaves cards 1 and 2 out of that count.
# Default entries: the GPT-6.2 Sol and Astra teams (Astra has no first5 texts).
# Replaces lane_closed_teams_v2_20261125.sh and lane_closed_teams_v4_20261126.sh (both stopped by hand 2026-11-26 03:45): from about 02:40 a
# co-tenant held 132 GB of card 7, so every judge engine there failed at start-up ("Free memory 48.51 < 80.26 GiB"; 12 of Sonnet's units).
# v5: before each unit, wait until a card in CARDS has the judge's share (.45 of the card) + 10 GB free AND the day gate allows it; a unit that
# still fails is tried again (3 tries). Never cards 1 or 2.
# Day gate (rule of 2026-11-26: any number of cards at night, at most 3
# cards from 9am onwards): from 09:00 to 22:00 a unit starts on a card only if alexspan's processes hold at most 2 OTHER cards.
# A queue entry is writer:tag:part (parts as v4: six | new16 | new18 | first5 | hashtag), taken in the order its flag teams_ready_<writer>__<part>.flag
# appears. Finished banks and dense files are skipped, so an entry whose units partly ran before only redoes the missing ones.
# usage: lane_closed_teams_v5_20261126.sh [writer:tag:part ...]        env CARDS (default "4 7 5 6 0 3"), NEED_GB (default 92)
# Markers: QUEUE_START | ENTRY_OK <writer> <tag> <part> | ENTRY_FAILED <writer> <tag> <part>: <tasks> | ENTRY_NOT_READY <entry> | CLOSED_TEAMS_V5_LANE_DONE
CARDS=${CARDS:-7 5 6}; NEED=${NEED_GB:-92}
for c in $CARDS; do case $c in 1|2) echo "cards 1 and 2 are kept free"; exit 2;; esac; done
DEF=""
for w in sonnet55agent:ag4s:new18 gpt6lunaagent:ag4l:six gpt61terraagent:ag4t:six \
         opus55agent:ag4o:new16 haiku55agent:ag4h:new16 haiku55agent:ag4h:first5 sonnet55agent:ag4s:first5 \
         gpt6lunaagent:ag4l:new16 gpt6lunaagent:ag4l:first5 gpt61terraagent:ag4t:new16 gpt61terraagent:ag4t:first5 \
         gpt62solagent:ag4p:six gpt62solagent:ag4p:new16 gpt62solagent:ag4p:first5 gpt62astraagent:ag4a:six gpt62astraagent:ag4a:new16 gpt62astraagent:ag4a:first5; do DEF="$DEF $w"; done
DEF="gpt62solagent:ag4p:six gpt62solagent:ag4p:new16 gpt62solagent:ag4p:first5 gpt62astraagent:ag4a:six gpt62astraagent:ag4a:new16"
WRITERS=${*:-$DEF}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
NEW16=("journalism_tweets" "si_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "kindle_scout" "reedsy_contest")
FIRST7U=("so_votes so_accepted" "patent_outcome" "homepage_curation_storygrouped" "bbc_mostread" "mathse_bounty" "peer_bestpaper")   # lane_sizes_closed units
EXT3="peer_curation chandra_humor_v2 cw_wigleaf_curation"
FIRST5="cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=lane_closed_teams_v6 $2 | $3" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
RESERVED="$(bus_of 1) $(bus_of 2)"
other_cards() { local B; B=$(bus_of $1); timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && ! echo " $RESERVED " | grep -q " $bus " && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards $1)" -le 2 ]; }
pick_card() { local c F n=0; while true; do for c in $CARDS; do F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $NEED ] && daygate $c && { echo $c; return; }; done
  n=$((n+1)); [ $((n % 15)) = 1 ] && echo "$(date) waiting for a card with ${NEED} GB free (cards $CARDS)" >&2; sleep 120; done; }
unit_ok() { local TAG=$1 U=$2 T; for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] || return 1; case $T in *_baseonly) ;; *) [ -f dense_scores_${T}__$TAG.csv ] || return 1;; esac; done; }
run_unit() {   # <tag> <sources> <unit tasks> <kind: ext|closed>: up to 3 tries, each on a card picked when it starts
  local TAG=$1 SRC=$2 U=$3 K=$4 C T try
  for try in 1 2 3; do
    unit_ok $TAG "$U" && return 0
    C=$(pick_card); led $C "$TAG [$U] try $try" CLAIM; echo "$(date) $TAG [$U] try $try on card $C ($(free_gb $C) GB free)"
    if [ $K = closed ]; then
      bash lane_sizes_closed_20261118.sh $C $TAG $SRC $U >> lane_closed_teams_v6_${TAG}_closed.log 2>&1
    else
      bash run_bank_retry.sh $C .45 $TAG $SRC $U >> score_${TAG}.log 2>&1
      for T in $U; do case $T in *_baseonly) continue;; esac
        [ -f dense_scores_${T}__$TAG.csv ] || CUDA_VISIBLE_DEVICES=$C HF_HUB_CACHE=$HF_SHARED AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_${TAG}.log 2>&1
      done
    fi
    led $C "$TAG [$U] try $try" RELEASE
    unit_ok $TAG "$U" && return 0
    sleep 60
  done
  return 1
}
echo "QUEUE_START $(date) cards $CARDS (need ${NEED} GB) entries:$WRITERS"
T0=$(date +%s); LEFT="$WRITERS"
while [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -lt 172800 ]; do
  NEXT=""; for wt in $LEFT; do M=${wt%%:*}; S=${wt##*:}; [ -f teams_ready_${M}__$S.flag ] && { NEXT=$wt; break; }; done
  [ -z "$NEXT" ] && { sleep 600; continue; }
  LEFT=$(echo " $LEFT " | sed "s| $NEXT | |; s|^ *||; s| *$||")
  M=${NEXT%%:*}; R=${NEXT#*:}; TAG=${R%%:*}; PART=${R##*:}
  SRC="agdraft__$M,agind1__$M,agind2__$M,agind4__$M,agind8__$M,agref2__$M,agref4__$M,agorc2__$M,agorc4__$M,agorc8__$M"
  echo "=== $(date) $M tag $TAG part $PART"
  BAD=""; UNITS=(); KIND=()
  case $PART in
    six)     for U in "${FIRST7U[@]}"; do UNITS+=("$U"); KIND+=(closed); done; for T in $EXT3; do UNITS+=("$T"); KIND+=(ext); done;;
    new16)   for U in "${NEW16[@]}"; do UNITS+=("$U"); KIND+=(ext); done;;
    new18)   for U in chandra_humor_v2 cw_wigleaf_curation "${NEW16[@]}"; do UNITS+=("$U"); KIND+=(ext); done;;
    first5)  for T in $FIRST5; do UNITS+=("$T"); KIND+=(ext); done;;
    hashtag) UNITS+=("hashtagwars_verdict"); KIND+=(closed);;
    *)       BAD=" unknown part $PART";;
  esac
  for i in "${!UNITS[@]}"; do
    run_unit $TAG $SRC "${UNITS[$i]}" ${KIND[$i]} || BAD="$BAD [${UNITS[$i]}]"
    echo "unit done [${UNITS[$i]}] $(date)"
  done
  [ -z "$BAD" ] && echo "ENTRY_OK $M $TAG $PART $(date)" || echo "ENTRY_FAILED $M $TAG $PART:$BAD $(date)"
done
for wt in $LEFT; do echo "ENTRY_NOT_READY $wt $(date)"; done
echo "CLOSED_TEAMS_V6_LANE_DONE $(date)"
