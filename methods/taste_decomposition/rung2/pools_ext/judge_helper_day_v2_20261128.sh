#!/bin/bash
# sk3, 2026-11-28 16:00: DAY copy of judge_helper_night_v2_20261128.sh for the card that lane_closed_teams_v6 released at 15:54 (its Sol and Astra
# parts are done), so that the day's third card keeps scoring the open-model reasoning and team tags. Same claim queue, same repairs-first pass, same
# judge_one (bank step waits for memory). It differs in the gate only: a worker claims a unit between 07:00 and 22:00, and only while my processes
# hold at most 2 OTHER cards (cards 1 and 2, reserved, not counted), so with this card the day total stays at three. At 22:00 it stops claiming and
# the night copies on cards 6 and 7 take over; its units in flight end on their own.
# usage: setsid nohup bash judge_helper_day_v2_20261128.sh <card> [workers, default 2] [tag ...] >> judge_helper_open_rsn_c<card>.log 2>&1 &
# (that log name is read by the night copies' repair pass and by the watcher)
# Two day copies (cards 7 and 6): start the card-6 copy with HELPER_ASSUME_BUSY=7, so that it counts card 7 as taken even while that card is
# between units. Card 7 then has priority and the two copies cannot both claim in the same minute when only one more card is allowed (for
# example while the open lane on card 4 still runs a unit it started before 09:00).
# ---- header of the night copy v2 follows ----
# sk3, 2026-11-28 14:30: v2 of judge_helper_night_20261128.sh (v1 was started idle at 13:49 and stopped before it claimed anything). Two changes:
#   1. REPAIR FIRST. Before the queue, a worker takes the units that a helper or the lane reported failed (lines "HELPER_UNIT_FAILED <tag> [tasks]" or
#      "UNIT_FAILED <tag> [tasks]" in judge_helper_open_rsn_c*.log, judge_helper_night*_c*.log, lane_open_rsn_all_c4.log) and the units listed by hand
#      in repair_units_open_rsn_20261128.txt (lines "tag|tasks": units whose worker was stopped). One repair per unit (claim repair1__<tag>__<first task>).
#      judge_one skips every bank and dense file that exists, so a repair scores only what is missing.
#   2. NO START FAILURES FROM A FULL CARD. The bank step is run_bank_retry_wait_20261128.sh (waits for memory before each engine start, 12 attempts), and
#      the dense step waits for 40 GB free.
# ---- header of v1 follows ----
# sk3, 2026-11-28 (afternoon): NIGHT copy of judge_helper_open_rsn_20261128.sh, same claim queue and same judge_one. It differs in the gate only: a
# worker claims a unit between 22:00 and 07:00 and at no other time (rule of 2026-11-26: any number of cards at night,
# at most 3 cards from 9am onwards); the 07:00 cut-off lets units in flight (up to about 95 minutes) end before 09:00, so
# the day's three cards stay with the open lane (card 4), the day helper (card 5) and lane_closed_teams_v6. It can be started at any hour: it idles
# until 22:00. Default tag order here: OLMo 3 teams first (short units), then OLMo 3 reasoning, then Gemma 4.
# usage: setsid nohup bash judge_helper_night_v2_20261128.sh <card> [workers, default 2] [tag ...] >> judge_helper_night_v2_c<card>.log 2>&1 &
# ---- header of the day helper follows ----
# sk3, 2026-11-28: a second card for the judge + dense scoring of lane_open_rsn_teams_20261126.sh (run 20261126T030858, card 4). That lane scores one
# tag at a time (rb6oss and ag6oss took about 1.5 days) and its day gate counts every alexspan-account process, so other jobs on cards 1
# and 2 (reserved) stop it from starting new workers between 09:00 and 22:00. This helper takes units from the SAME claim queue
# (claims_open_rsn/<run>/<tag>__<first task>, made with mkdir, so the lane and the helper never take the same unit) and runs the lane's judge_one
# commands on its own card. Default tag order: OLMo 3 first (rb6olmo, ag6olmo), then Gemma 4 (ag6g4, rb6g4; the judge's family, read separately).
# Day gate per the rule of 2026-11-26 (from 09:00 to 22:00 at most 3 cards of mine): a worker starts only if my processes hold at most 2 OTHER
# cards, cards 1 and 2 (reserved) not counted. Never cards 1 or 2.
# usage: setsid nohup bash judge_helper_open_rsn_20261128.sh <card> [workers, default 2] [tag ...] >> judge_helper_open_rsn_c<card>.log 2>&1 &
# Markers: HELPER_START | HELPER_UNIT_OK <tag> [tasks] | HELPER_UNIT_FAILED <tag> [tasks]: <what> | HELPER_DONE
C=$1; shift; NWK=${1:-2}; [ $# -gt 0 ] && shift
case "$C" in ""|1|2|*[!0-9]*) echo "usage: judge_helper_day_v2_20261128.sh <card> [workers] [tag ...]   (never cards 1 or 2)"; exit 2;; esac
TAGS=${*:-ag6olmo rb6olmo ag6g4 rb6g4}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$C
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
RUN=20261126T030858; CL=claims_open_rsn/$RUN; ST=open_rsn_state/$RUN
[ -d $CL ] && [ -d $ST ] || { echo "no claim or state dir for run $RUN"; exit 1; }
UNITS=("peer_revealed|peer_revealed" "peer_verdict|peer_verdict" "nc_responded|nc_responded nc_outcome nc_agree nc_cosign" "wp_stories|cw_community wp_award"
       "jokes|jokes_community jokes_removal_v2" "kindle|kindle_scout" "wigleaf|cw_wigleaf_curation" "so|so_accepted_baseonly so_accepted so_votes"
       "so_bounty|so_bounty_baseonly so_bounty" "mathse|mathse_vote_score" "press_verdict|press_verdict" "aops_curation|aops_curation"
       "mathse_accepted|mathse_accepted_verdict" "mathse_bounty|mathse_bounty" "code_v3|code_v3" "law_se|law_se" "compet_editorial|compet_editorial"
       "reedsy|reedsy_contest" "patent_outcome|patent_outcome" "peer_curation|peer_bestpaper peer_curation" "rr_blurb|rr_community"
       "chandra_humor|chandra_humor_v2" "chandra_cw|chandra_cw_v2" "si|si_v2" "homepage|homepage_curation_storygrouped" "bbc|bbc_mostread"
       "tweets|journalism_tweets" "hashtagwars_verdict|hashtagwars_verdict")        # = lane_open_rsn_teams_20261126.sh (all 28 prompt sets ran)
for t in $TAGS; do [ -f $ST/ready_$t ] && [ ! -f $ST/empty_$t ] && [ -s $ST/src_$t ] || { echo "tag $t not ready in $ST"; exit 1; }; done
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$C | job=judge_helper_day $1 | $2" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $C 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
B=$(bus_of $C); RESERVED=" $(bus_of 1) $(bus_of 2) "
ASSUME=""; for c in ${HELPER_ASSUME_BUSY:-}; do ASSUME="$ASSUME $(bus_of $c)"; done      # cards counted as taken even when idle (another day copy's card)
other_cards() { { timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && ! echo "$RESERVED" | grep -q " $bus " && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done
  for b in $ASSUME; do [ "$b" != "$B" ] && echo "$b"; done; } | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); [ $h -ge 7 ] && [ $h -lt 22 ] && [ "$(other_cards)" -le 2 ]; }      # DAY copy: units start 07:00 to 22:00, at most 2 other cards of mine
REPAIR=repair_units_open_rsn_20261128.txt
failed_units() {  # "tag|tasks" of every unit reported failed by a helper or the lane, plus the hand list
  { cat judge_helper_open_rsn_c*.log judge_helper_night*_c*.log lane_open_rsn_all_c4.log 2>/dev/null | sed -n 's/^\(HELPER_\)\{0,1\}UNIT_FAILED \([^ ]*\) \[\([^]]*\)\].*/\2|\3/p'
    [ -f $REPAIR ] && grep -v '^#' $REPAIR; } | awk 'NF' | sort -u; }
next_unit() { local TAG u T1 line
  while IFS= read -r line; do TAG=${line%%|*}; u=${line#*|}; T1=${u%% *}
    case " $TAGS " in *" $TAG "*) ;; *) continue;; esac
    if mkdir "$CL/repair1__${TAG}__$T1" 2>/dev/null; then echo "$TAG|$u"; return 0; fi
  done < <(failed_units)
  for TAG in $TAGS; do for u in "${UNITS[@]}"; do T1=${u#*|}; T1=${T1%% *}
  if mkdir "$CL/${TAG}__$T1" 2>/dev/null; then echo "$TAG|${u#*|}"; return 0; fi; done; done; return 1; }
wait_free() { local n=0 f; while true; do f=$(free_gb); [ -n "$f" ] && [ "$f" -ge $1 ] && return 0; n=$((n+1)); [ $n -ge 240 ] && return 1; sleep 30; done; }
judge_one() {  # the lane's judge_one, on card $C
  local TAG=$1 U=$2 T BAD="" SRC; SRC=$(cat $ST/src_$TAG)
  echo "$(date) judge $TAG [$U] on card $C"
  bash run_bank_retry_wait_20261128.sh $C .45 $TAG $SRC $U >> score_open_rsn_${TAG}.log 2>&1
  for T in $U; do
    [ -f bank_scores_${T}__$TAG.npz ] || BAD="$BAD $T(bank)"
    case $T in *_baseonly) continue;; esac
    if [ ! -f dense_scores_${T}__$TAG.csv ]; then
      wait_free 40
      echo "=== $(date) dense $T $TAG (helper, card $C)" >> score_open_rsn_${TAG}.log
      HF_HUB_CACHE=$HF_SHARED AOPS_DENSE=runs/aops_same_approach_dense_llama8b/full_subset_1_0/best_model $PYD dense_score_ext.py --task $T --sources $SRC --tag $TAG >> score_open_rsn_${TAG}.log 2>&1
    fi
    [ -f dense_scores_${T}__$TAG.csv ] || BAD="$BAD $T(dense)"
  done
  [ -z "$BAD" ] && echo "HELPER_UNIT_OK $TAG [$U] $(date)" || echo "HELPER_UNIT_FAILED $TAG [$U]:$BAD $(date)"
}
worker() {  # <id>: wait for room (45% of the card + 10 GB free, day gate), claim the next unit, score it; until the queue is empty
  local id=$1 NEXT F TOT
  TOT=$(timeout 25 nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i $C | awk '{print int($1/1024)}')
  while true; do
    F=$(free_gb)
    if [ -z "$F" ] || [ "$F" -lt $(( TOT * 45 / 100 + 10 )) ] || ! daygate; then sleep 120; continue; fi
    NEXT=$(next_unit) || { echo "worker $id: queue empty $(date)"; return 0; }
    led "W$id ${NEXT%%|*} [${NEXT#*|}]" CLAIM; judge_one "${NEXT%%|*}" "${NEXT#*|}"; led "W$id ${NEXT%%|*} [${NEXT#*|}]" RELEASE
  done
}
echo "HELPER_START (day copy v2, repairs first: units start 07:00 to 22:00) $(date) card $C, $NWK workers, tags $TAGS"
PIDS=""
for ((w=1; w<=NWK; w++)); do worker $w & PIDS="$PIDS $!"; sleep 240; done
for p in $PIDS; do wait $p; done
echo "HELPER_DONE $(date)"
