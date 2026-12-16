#!/bin/bash
# sk3: judge and dense-score the Codex reasoning-effort ladders (codex_reasoning_effort_20261126.py, run by chain_codex_reasoning_v2_20261126.sh on
# the laptop), one unit at a time, each unit on whichever allowed card has room. Machinery copied from lane_closed_teams_v5_20261126.sh.
#   tag cs8  GPT-6.2 Sol,   key gpt62solrsn,   8 prompts per set, plain + veryhuman   (flag codex_rsn_ready_gpt62solrsn.flag)
#   tag ca4  GPT-6.2 Astra, key gpt62astrarsn, 4 prompts per set, plain              (flag codex_rsn_ready_gpt62astrarsn.flag)
# Sources per tag: cxlow, cxmedium, cxhigh, cxxhigh, cxmax (__<key>). The flag is touched by the laptop only after the ladder is collected, so
# the judge's item lists (bank_parts_<task>__<tag>/ids.json) never change under it.
# Units: the 35 tasks of the 28 prompt sets (the team lanes' six + ext3 + new16 + first5) plus #HashtagWars (the ladders write single drafts).
# Cards: CARDS (default "7 5 0 3"): never 1 or 2; never 4 (lane_open_rsn_teams) or 6 (lane_sizes_all), the fixed-card lanes.
# Day gate as v5 (09:00-22:00: a unit starts only if alexspan's processes hold at most 2 OTHER cards). Night gate: no unit starts from 21:15
# until night_first5_big_osf5.log shows NIGHT_RESUMED (its Llama 3 70B / Qwen 2.5 72B generations need 152 GB of one card).
# Markers: CRSN_START | ENTRY_OK <key> <tag> | ENTRY_FAILED <key> <tag>: <units> | CODEX_RSN_LANE_DONE
CARDS=${CARDS:-7 5 0 3}; NEED=${NEED_GB:-92}
for c in $CARDS; do case $c in 1|2|4|6) echo "cards 1, 2 (kept free), 4 and 6 (fixed-card lanes) are excluded"; exit 2;; esac; done
ENTRIES=${*:-gpt62solrsn:cs8 gpt62astrarsn:ca4}
export HOME=/lfs/skampere3/0/alexspan HF_HOME=/lfs/skampere3/0/shared_hf_cache HF_MODULES_CACHE=/lfs/skampere3/0/alexspan/.hf_modules XDG_CACHE_HOME=/lfs/skampere3/0/alexspan/.cache
export VLLM_CACHE_ROOT=$HOME/.cache/vllm TRITON_CACHE_DIR=$HOME/.cache/triton HF_HUB_OFFLINE=1
export NR_REPO=/lfs/skampere3/0/alexspan/norm-research HF_SHARED=/lfs/skampere3/0/shared_hf_cache CUDA_DEVICE_ORDER=PCI_BUS_ID
PYD=/lfs/skampere3/0/alexspan/envs/ai_usage/bin/python; P=$NR_REPO/methods/taste_decomposition/rung2/pools_ext; cd $P || exit 1
NEW16=("journalism_tweets" "si_v2" "chandra_cw_v2" "rr_community" "peer_verdict" "peer_revealed" "compet_editorial" "code_v3" "law_se"
       "so_bounty_baseonly so_bounty" "mathse_accepted_verdict" "aops_curation" "nc_responded nc_outcome nc_agree nc_cosign" "press_verdict" "kindle_scout" "reedsy_contest")
FIRST7U=("so_votes so_accepted" "patent_outcome" "homepage_curation_storygrouped" "bbc_mostread" "mathse_bounty" "peer_bestpaper" "hashtagwars_verdict")
EXT3="peer_curation chandra_humor_v2 cw_wigleaf_curation"
FIRST5="cw_community jokes_community mathse_vote_score jokes_removal_v2 wp_award"
led() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) | GPU=$1 | job=lane_codex_rsn_score $2 | $3" >> $NR_REPO/gpu_ledger.txt; }
free_gb() { timeout 25 nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $1 2>/dev/null | awk -F, '{print int(($1-$2)/1024)}'; }
bus_of() { timeout 25 nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $1 2>/dev/null | tr -d ' '; }
other_cards() { local B; B=$(bus_of $1); timeout 25 nvidia-smi --query-compute-apps=pid,gpu_bus_id --format=csv,noheader 2>/dev/null | tr -d ' ' \
  | while IFS=, read -r pid bus; do [ "$bus" != "$B" ] && [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = alexspan ] && echo "$bus"; done | sort -u | wc -l; }
daygate() { local h; h=$((10#$(date +%H))); { [ $h -lt 9 ] || [ $h -ge 22 ]; } && return 0; [ "$(other_cards $1)" -le 2 ]; }
nightgate() { local hm; hm=$((10#$(date +%H%M))); [ $hm -lt 2115 ] && [ $hm -ge 600 ] && return 0; grep -aq NIGHT_RESUMED night_first5_big_osf5.log 2>/dev/null; }
pick_card() { local c F n=0; while true; do if nightgate; then for c in $CARDS; do F=$(free_gb $c); [ -n "$F" ] && [ "$F" -ge $NEED ] && daygate $c && { echo $c; return; }; done; fi
  n=$((n+1)); [ $((n % 15)) = 1 ] && echo "$(date) waiting for a card with ${NEED} GB free (cards $CARDS) or for the night job" >&2; sleep 120; done; }
unit_ok() { local TAG=$1 U=$2 T; for T in $U; do [ -f bank_scores_${T}__$TAG.npz ] || return 1; case $T in *_baseonly) ;; *) [ -f dense_scores_${T}__$TAG.csv ] || return 1;; esac; done; }
run_unit() {   # <tag> <sources> <unit tasks> <kind: ext|closed>: up to 3 tries, each on a card picked when it starts
  local TAG=$1 SRC=$2 U=$3 K=$4 C T try
  for try in 1 2 3; do
    unit_ok $TAG "$U" && return 0
    C=$(pick_card); led $C "$TAG [$U] try $try" CLAIM; echo "$(date) $TAG [$U] try $try on card $C ($(free_gb $C) GB free)"
    if [ $K = closed ]; then
      bash lane_sizes_closed_20261118.sh $C $TAG $SRC $U >> lane_codex_rsn_${TAG}_closed.log 2>&1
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
echo "CRSN_START $(date) cards $CARDS (need ${NEED} GB) entries: $ENTRIES"
T0=$(date +%s); LEFT="$ENTRIES"
while [ -n "$LEFT" ] && [ $(( $(date +%s) - T0 )) -lt 172800 ]; do
  NEXT=""; for e in $LEFT; do [ -f codex_rsn_ready_${e%%:*}.flag ] && { NEXT=$e; break; }; done
  [ -z "$NEXT" ] && { sleep 600; continue; }
  LEFT=$(echo " $LEFT " | sed "s| $NEXT | |; s|^ *||; s| *$||")
  K=${NEXT%%:*}; TAG=${NEXT##*:}
  SRC="cxlow__$K,cxmedium__$K,cxhigh__$K,cxxhigh__$K,cxmax__$K"
  echo "=== $(date) $K tag $TAG"
  BAD=""; UNITS=(); KIND=()
  for U in "${FIRST7U[@]}"; do UNITS+=("$U"); KIND+=(closed); done
  for T in $EXT3; do UNITS+=("$T"); KIND+=(ext); done
  for U in "${NEW16[@]}"; do UNITS+=("$U"); KIND+=(ext); done
  for T in $FIRST5; do UNITS+=("$T"); KIND+=(ext); done
  for i in "${!UNITS[@]}"; do
    run_unit $TAG $SRC "${UNITS[$i]}" ${KIND[$i]} || BAD="$BAD [${UNITS[$i]}]"
    echo "unit done [${UNITS[$i]}] $(date)"
  done
  [ -z "$BAD" ] && echo "ENTRY_OK $K $TAG $(date)" || echo "ENTRY_FAILED $K $TAG:$BAD $(date)"
done
for e in $LEFT; do echo "ENTRY_NOT_READY $e $(date)"; done
echo "CODEX_RSN_LANE_DONE $(date)"
